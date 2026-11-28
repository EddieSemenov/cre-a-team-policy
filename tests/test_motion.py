"""Tests for policy/motion.py. Run: python tests/test_motion.py (or pytest). numpy only.

When the participant bundle sits at ../reality-check-contestant-pack/reality-check-practice (or RC_BUNDLE points
at it), the deltas are also replayed through the runner's own clamp (runner/rc_runner/motion.py) to check that
our tracked command matches the target the runner ends up with.
"""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from policy.motion import (  # noqa: E402
    ELBOW_LIMIT, HOME_Q, MAX_STEP, EpisodeTracker, chunk_length, gripper_targets, make_chunk, targets_to_deltas)


def _runner_motion():
    bundle = Path(os.environ.get("RC_BUNDLE") or ROOT.parent / "reality-check-contestant-pack" / "reality-check-practice")
    path = bundle / "runner" / "rc_runner" / "motion.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_rc_runner_motion", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_small_target_is_reached_exactly():
    target = HOME_Q + 0.01
    deltas, cmd = targets_to_deltas(target[None], HOME_Q)
    assert np.allclose(deltas[0], 0.01) and np.allclose(cmd, target)


def test_far_target_is_approached_at_the_step_limit():
    target = HOME_Q + np.array([1.0, -1.0, 0.0, 0.2, 0.0, 0.0])
    deltas, cmd = targets_to_deltas(np.tile(target, (5, 1)), HOME_Q)
    assert np.all(np.abs(deltas) <= MAX_STEP + 1e-12)
    assert np.allclose(deltas[:, 0], MAX_STEP) and np.allclose(deltas[:, 1], -MAX_STEP)
    assert np.allclose(deltas[:, 2], 0.0)
    assert np.allclose(cmd, HOME_Q + np.array([0.25, -0.25, 0.0, 0.2, 0.0, 0.0]))


def test_elbow_limit_clamps_the_sum():
    start = HOME_Q.copy()
    start[2] = -ELBOW_LIMIT + 0.02  # 0.02 rad from the elbow's lower limit
    target = start.copy()
    target[2] -= 1.0
    deltas, cmd = targets_to_deltas(np.tile(target, (3, 1)), start)
    assert np.isclose(deltas[0, 2], -0.02) and np.allclose(deltas[1:, 2], 0.0)
    assert np.isclose(cmd[2], -ELBOW_LIMIT)


def test_matches_runner_clamp():
    motion = _runner_motion()
    if motion is None:
        print("SKIP test_matches_runner_clamp: participant bundle not found")
        return
    rng = np.random.default_rng(0)
    cmd = HOME_Q.copy()
    for _ in range(50):
        targets = cmd + rng.normal(0.0, 0.08, size=(8, 6))
        deltas, new_cmd = targets_to_deltas(targets, cmd)
        action = make_chunk(deltas, np.ones(len(deltas)))
        hits = []
        _, position, _ = motion.clamp_action(action, list(cmd), hits=hits)
        assert np.allclose(position, new_cmd, atol=1e-12), (position, new_cmd)
        assert not any(hits), hits  # our deltas never need clamping by the runner
        cmd = new_cmd


def test_gripper_convention_and_default():
    assert np.allclose(gripper_targets(np.array([-0.2, 0.3, 1.4]), 3, 1.0), [0.0, 0.3, 1.0])
    assert np.allclose(gripper_targets(None, 4, 1.0), [1.0] * 4)  # no gripper output -> stay open


def test_make_chunk_shapes():
    one = make_chunk(np.zeros((1, 6)), np.ones(1))
    assert one == {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}
    many = make_chunk(np.zeros((8, 6)), np.ones(8))
    assert many["type"] == "action_chunk" and len(many["actions"]) == 8 and set(many) == {"type", "actions"}
    try:
        make_chunk(np.zeros((17, 6)), np.ones(17))
    except ValueError:
        pass
    else:
        raise AssertionError("17 actions must be refused")


def test_tracker_follows_chunks_and_reanchors():
    t = EpisodeTracker()
    cmd, note = t.begin("ep", 0, HOME_Q + 0.3)
    assert note is None and np.allclose(cmd, HOME_Q)  # step 0 starts from HOME_Q, not joint_pos
    t.commit(0, 8, HOME_Q + 0.1, 0.05)
    cmd, note = t.begin("ep", 8, HOME_Q)
    assert note is None and np.allclose(cmd, HOME_Q + 0.1)
    t.commit(8, 8, HOME_Q + 0.2, 0.05)
    assert np.isclose(t.act_seconds, 0.10) and t.calls == 2
    cmd, note = t.begin("ep", 20, HOME_Q + 0.15)  # unexpected step -> re-anchor to joint_pos
    assert note and np.allclose(cmd, HOME_Q + 0.15) and t.reanchors == 1
    cmd, note = t.begin("ep2", 0, HOME_Q + 0.3)  # new episode resets everything
    assert note is None and np.allclose(cmd, HOME_Q) and t.act_seconds == 0.0 and t.calls == 0
    cmd, note = t.begin("ep3", 40, HOME_Q + 0.4)  # joined mid-episode (policy restart)
    assert note and np.allclose(cmd, HOME_Q + 0.4)


def test_budget_guard():
    assert chunk_length(8, 16, 10.0, 60.0) == 8
    assert chunk_length(8, 16, 60.0, 60.0) == 16
    assert chunk_length(8, 16, 99.0, 0.0) == 8  # guard off
    assert chunk_length(40, 99, 0.0, 60.0) == 16  # never over the contract's 16


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("ALL OK")
