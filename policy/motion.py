"""Absolute joint targets -> joint_delta actions, tracking the simulator's commanded target.

Pure numpy, no torch, so it can be tested anywhere. Rules from docs/api.md ("How actions move the arm"):

- At step 0 the commanded target is HOME_Q.
- Each applied joint_delta is clamped per joint to +-0.05 rad, then the sum (target + delta) is clamped to the
  joint target limits (+-2*pi, elbow +-160 deg). The value actually added is the clamped one.
- The target is not observed; joint_pos lags it by about 0.1 s, so we track it ourselves.
- The gripper is an absolute target in [0, 1]: 0 = closed, 1 = open (same as the dataset).

Known gap: the simulator also scales a whole step down when the TCP or elbow would exceed 1.5 m/s. We can't see
that, so after such a step our tracked command runs slightly ahead of the real one. At 0.05 rad/step this needs
long-lever motions and should be rare; the next targets are absolute, so the error doesn't accumulate in what the
model asks for, only in the deltas we derive.
"""

from __future__ import annotations

import numpy as np

HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
MAX_STEP = 0.05  # rad per 50 ms control step, every joint
JOINT_LIMIT = 6.28319  # rad, all joints except the elbow
ELBOW_LIMIT = 2.792526803190927  # rad (160 deg)
ELBOW = 2  # index in (shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3)

TARGET_MAX = np.full(6, JOINT_LIMIT)
TARGET_MAX[ELBOW] = ELBOW_LIMIT
TARGET_MIN = -TARGET_MAX


def targets_to_deltas(targets: np.ndarray, command: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert absolute joint targets (n, 6) into the deltas the simulator will actually apply.

    Each delta is what moves the tracked command toward its target as far as the clamps allow; a target that
    can't be reached in one step is approached over the following ones (each next target is measured from where
    the command really is, not where the previous target was). Returns (deltas (n, 6), command after them).
    """
    targets = np.asarray(targets, dtype=np.float64).reshape(-1, 6)
    cmd = np.asarray(command, dtype=np.float64).copy()
    deltas = np.empty_like(targets)
    for i, target in enumerate(targets):
        step = np.clip(target - cmd, -MAX_STEP, MAX_STEP)
        new = np.clip(cmd + step, TARGET_MIN, TARGET_MAX)
        deltas[i] = new - cmd
        cmd = new
    return deltas, cmd


def gripper_targets(values: np.ndarray | None, n: int, default: float) -> np.ndarray:
    """Model gripper outputs (n,) -> absolute targets in [0, 1]; `default` when the model has no gripper output."""
    if values is None:
        return np.full(n, float(np.clip(default, 0.0, 1.0)))
    return np.clip(np.asarray(values, dtype=np.float64).reshape(-1)[:n], 0.0, 1.0)


def make_chunk(deltas: np.ndarray, grippers: np.ndarray) -> dict:
    """Build the wire action: a single joint_delta for one row, else an action_chunk (1-16 rows)."""
    actions = [
        {"type": "joint_delta", "values": [float(v) for v in d], "gripper": float(g)}
        for d, g in zip(deltas, grippers)
    ]
    if not 1 <= len(actions) <= 16:
        raise ValueError(f"chunk must have 1 to 16 actions, got {len(actions)}")
    if len(actions) == 1:
        return actions[0]
    return {"type": "action_chunk", "actions": actions}


class EpisodeTracker:
    """Per-episode state: the tracked command, the step we expect next and the /act time used.

    `begin(episode_id, step, joint_pos)` is called once per (non-memoised) request and returns the command to
    convert targets against. A new episode or step 0 starts from HOME_Q. If a request arrives at a step we did
    not predict (a policy restart mid-episode, or a chunk the runner clipped), the true command is unknown; we
    re-anchor to the measured joint_pos, which lags the target by about 0.1 s but is the best estimate we have.
    """

    def __init__(self) -> None:
        self.episode_id: object = None
        self.command = HOME_Q.copy()
        self.next_step = 0
        self.act_seconds = 0.0  # estimated /act time charged to this episode so far
        self.calls = 0
        self.reanchors = 0

    def begin(self, episode_id: object, step: int, joint_pos) -> tuple[np.ndarray, str | None]:
        note = None
        if episode_id != self.episode_id or step == 0:
            self.episode_id = episode_id
            self.act_seconds = 0.0
            self.calls = 0
            self.reanchors = 0
            if step == 0:
                self.command = HOME_Q.copy()
            else:
                self.command = np.asarray(joint_pos, dtype=np.float64).copy()
                self.reanchors += 1
                note = f"joined episode {episode_id!r} at step {step}: command anchored to joint_pos"
        elif step != self.next_step:
            self.command = np.asarray(joint_pos, dtype=np.float64).copy()
            self.reanchors += 1
            note = f"expected step {self.next_step}, got {step}: command re-anchored to joint_pos"
        return self.command.copy(), note

    def commit(self, step: int, n_actions: int, command: np.ndarray, seconds: float) -> None:
        self.command = np.asarray(command, dtype=np.float64).copy()
        self.next_step = step + n_actions
        self.act_seconds += seconds
        self.calls += 1


def chunk_length(base: int, long: int, used_s: float, guard_s: float) -> int:
    """Actions per call: `base`, or `long` once the episode's estimated /act time has passed `guard_s`."""
    n = long if guard_s > 0 and used_s >= guard_s else base
    return max(1, min(16, n))
