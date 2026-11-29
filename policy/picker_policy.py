"""Reality Check policy: scripted camera picker (look, find the part, pick it, drop it in the tray).

No learned weights. Kinematics come from arm.json in this folder (extracted from the simulator's own
UR12e + 2F-140 model), perception is OpenCV colour segmentation on the wrist camera.
"""
from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rc_sdk.policy import Policy

from .kin import Arm
from .picker import Planner, LOOK_Q
from . import cropnet

HERE = Path(__file__).resolve().parent
MAX_ATTEMPTS = 7
# Bolt-hole insert, bolt in the fingers: the planned flange speed is at most 0.28 m/s (picker.FLANGE_STEP), but
# when the bolt jams (against the block or the rim of its hole) the commanded position runs on ahead of the
# arm, and when the bolt slips free the arm snaps after it: 0.61 to 0.65 m/s at the flange in the farm's
# protective stops, with the arm 0.10 to 0.12 rad behind its command. So while the fingers are closed the
# plan is fed two steps at a time, and not at all while any joint trails its command by more than GUARD_LAG:
# the arm can then never be wound up by more than about 0.07 rad (0.4 m/s by the farm's own figures, under
# the 0.55 m/s asked for). Free motion at the insert's speeds trails by 0.02 to 0.03 rad.
GUARD_LAG = 0.05
GUARD_CHUNK = 2
HOLD = {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}


def _rgb(b64: str) -> np.ndarray:
    buf = np.frombuffer(base64.b64decode(b64), np.uint8)
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


class PickerPolicy(Policy):
    def load(self) -> None:
        self.planner = Planner(Arm(HERE / "arm.json"))
        t = time.time()
        self.planner.cropnet = cropnet.load()       # None without the model file: the rules stand alone
        print(f"[picker] crop classifier: {'loaded' if self.planner.cropnet is not None else 'none, rules only'} "
              f"{time.time() - t:.2f}s", flush=True)
        self.look = self.planner.look_chunk()
        self.look_steps = len(self.look)
        self.episode = None
        self.plan = None
        self.plan_start = None
        self.attempts = 0
        self.checks, self.pending = [], None
        self.guard, self.q_cmd, self.held = False, None, 0
        print("[picker] ready", flush=True)

    def _lag(self, obs):
        """Largest distance (rad) of a joint from where the plan has commanded it, or None if it cannot be told."""
        try:
            q = np.asarray((obs.get("proprio") or {}).get("joint_pos"), float)
            if self.q_cmd is None or q.shape != (6,) or not np.isfinite(q).all():
                return None
            d = (self.q_cmd - q + np.pi) % (2 * np.pi) - np.pi
            return float(np.abs(d).max())
        except Exception:
            return None

    def _send(self, chunk):
        if self.q_cmd is not None:
            for a in chunk:
                self.q_cmd = self.q_cmd + np.clip(np.asarray(a["values"], float), -0.05, 0.05)
        return {"type": "action_chunk", "actions": chunk}

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        ep, step = obs["episode_id"], int(obs["step"])
        if ep != self.episode or step == 0:
            self.episode, self.plan, self.plan_start, self.attempts = ep, None, None, 0
            self.checks, self.pending = [], None
            self.planner.reset()
        if self.attempts >= MAX_ATTEMPTS:
            return {"type": "action_chunk", "actions": [HOLD] * 16}
        if step < self.look_steps:
            return {"type": "action_chunk", "actions": self.look[step:min(step + 16, self.look_steps)]}
        if self.plan is None:
            t = time.time()
            try:
                self.planner.look_q = (obs.get("proprio") or {}).get("joint_pos")   # where the arm really is at this look
                plan, info = self.planner.plan(_rgb(obs["images"]["wrist"]), obs.get("instruction", ""))
            except Exception as exc:  # never crash the repetition
                plan, info = None, {"error": repr(exc)}
            print(f"[picker] ep={ep} step={step} plan={'ok' if plan else 'none'} "
                  f"len={len(plan) if plan else 0} {time.time() - t:.2f}s {info}", flush=True)
            if plan is None:
                self.attempts += 1  # nothing to pick (or no fixture): hold at the look pose and look again
                return {"type": "action_chunk", "actions": [HOLD] * (1 if self.attempts < MAX_ATTEMPTS else 16)}
            self.plan, self.plan_start = plan, step
            self.checks = list(getattr(self.planner, "checks", []))
            # every plan starts on the look pose; the insert is guarded against winding the arm up (GUARD_LAG)
            self.guard, self.q_cmd, self.held = info.get("mode") == "bolt_hole", np.array(LOOK_Q, float), 0
        k = step - self.plan_start
        if self.pending is not None and k == self.pending[0] + 1:
            # this observation was taken right after the lift: did the fingers come up with the part?
            idx, abort = self.pending
            self.pending = None
            try:
                held = self.planner.holding(_rgb(obs["images"]["wrist"]), (obs.get("proprio") or {}).get("gripper"))
            except Exception:
                held = True
            try:
                if held:       # a staged opening follows the width this grasp reads, not the nominal one
                    self.planner.trim_release(self.plan[k:], (obs.get("proprio") or {}).get("gripper"))
            except Exception:
                pass
            print(f"[picker] ep={ep} step={step} grasp check: {'held' if held else 'EMPTY, abort'}", flush=True)
            if not held:
                self.plan, self.plan_start, k = abort, step, 0
        n = 16
        if self.guard and k < len(self.plan) and self.plan[k]["gripper"] < 0.5:
            lag = self._lag(obs)
            if lag is not None and lag > GUARD_LAG:
                # the bolt is held back by something: stand still (the plan waits) until the arm has caught up
                wait = 1 if self.held < 20 else 8       # a jam that lasts is looked at less often; standing still cannot wind up
                if self.held in (0, 20):
                    print(f"[picker] ep={ep} step={step} insert held back, arm {lag:.3f} rad behind: waiting", flush=True)
                self.plan_start += wait
                self.held += wait
                return {"type": "action_chunk", "actions": [{"type": "joint_delta", "values": [0.0] * 6,
                                                             "gripper": float(self.plan[k]["gripper"])}] * wait}
            n = GUARD_CHUNK
        chunk = self.plan[k:k + n]
        for idx, abort in self.checks:
            if k <= idx < k + len(chunk):
                chunk = self.plan[k:idx + 1]       # end the chunk on the check pose so the next image shows it
                self.pending = (idx, abort)
                self.checks = [c for c in self.checks if c[0] != idx]
                break
        if chunk:
            return self._send(chunk)
        # the plan ended back at the look pose: look again and retry if a part is still out
        self.attempts += 1
        if self.attempts >= MAX_ATTEMPTS:
            return {"type": "action_chunk", "actions": [HOLD] * 16}
        self.plan = None
        return self.act(obs)
