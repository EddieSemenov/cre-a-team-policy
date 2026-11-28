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
from .picker import Planner

HERE = Path(__file__).resolve().parent
MAX_ATTEMPTS = 7
HOLD = {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}


def _rgb(b64: str) -> np.ndarray:
    buf = np.frombuffer(base64.b64decode(b64), np.uint8)
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


class PickerPolicy(Policy):
    def load(self) -> None:
        self.planner = Planner(Arm(HERE / "arm.json"))
        self.look = self.planner.look_chunk()
        self.look_steps = len(self.look)
        self.episode = None
        self.plan = None
        self.plan_start = None
        self.attempts = 0
        print("[picker] ready", flush=True)

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        ep, step = obs["episode_id"], int(obs["step"])
        if ep != self.episode or step == 0:
            self.episode, self.plan, self.plan_start, self.attempts = ep, None, None, 0
            self.planner.reset()
        if self.attempts >= MAX_ATTEMPTS:
            return {"type": "action_chunk", "actions": [HOLD] * 16}
        if step < self.look_steps:
            return {"type": "action_chunk", "actions": self.look[step:min(step + 16, self.look_steps)]}
        if self.plan is None:
            t = time.time()
            try:
                plan, info = self.planner.plan(_rgb(obs["images"]["wrist"]), obs.get("instruction", ""))
            except Exception as exc:  # never crash the repetition
                plan, info = None, {"error": repr(exc)}
            print(f"[picker] ep={ep} step={step} plan={'ok' if plan else 'none'} "
                  f"len={len(plan) if plan else 0} {time.time() - t:.2f}s {info}", flush=True)
            if plan is None:
                self.attempts += 1  # nothing to pick (or no fixture): hold at the look pose and look again
                return {"type": "action_chunk", "actions": [HOLD] * (1 if self.attempts < MAX_ATTEMPTS else 16)}
            self.plan, self.plan_start = plan, step
        k = step - self.plan_start
        chunk = self.plan[k:k + 16]
        if chunk:
            return {"type": "action_chunk", "actions": chunk}
        # the plan ended back at the look pose: look again and retry if a part is still out
        self.attempts += 1
        if self.attempts >= MAX_ATTEMPTS:
            return {"type": "action_chunk", "actions": [HOLD] * 16}
        self.plan = None
        return self.act(obs)
