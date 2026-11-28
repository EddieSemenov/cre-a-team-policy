"""Scripted camera picker: look, find the part, pick it, drop it in the tray.

Step 0 returns one chunk that moves the arm to a look pose where the wrist camera sees the work area.
The next call (step LOOK_STEPS) finds the part and the fixture in the wrist image, plans the whole
pick-and-place in joint space with IK, and every later call plays that plan back.
"""
from __future__ import annotations

import base64
import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .kin import Arm
from . import perception as P

HERE = Path(__file__).resolve().parent
HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
LOOK_Q = np.array([-2.6859, -1.4406, -1.3922, -1.8879, 1.5703, 0.5995])
MAX_D = 0.048          # rad per step, under the 0.05 clamp
SLOW_D = 0.02          # near the part and the tray
LOOK_STEPS = 20
OPEN, CLOSED = 1.0, 0.0
PAD_C = 0.081          # pad centre below the TCP along the approach axis
PAD_HALF = 0.033
HOVER = 0.20
TRAY_DROP = 0.145      # TCP height over the tray floor when releasing
TRAY_OFFSET = np.array([-0.0735, 0.0])
FIX_BIAS = np.array([-0.0133, -0.0121])  # tray centre in the fixture frame (m)

def _decode(b64: str) -> np.ndarray:
    buf = np.frombuffer(base64.b64decode(b64), np.uint8)
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

def _down(yaw: float) -> np.ndarray:
    """TCP rotation: approach (z) straight down, finger-open axis (y) at `yaw` in the table plane."""
    y = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    x = np.cross(y, z)
    return np.stack([x, y, z], 1)

def _interp(q_from, q_to, max_d):
    n = max(1, int(math.ceil(np.abs(q_to - q_from).max() / max_d)))
    return [q_from + (q_to - q_from) * (k / n) for k in range(1, n + 1)]

class Planner:
    def __init__(self, arm: Arm):
        self.arm = arm

    def look_chunk(self):
        qs = _interp(HOME_Q, LOOK_Q, MAX_D)
        qs += [LOOK_Q] * (LOOK_STEPS - len(qs))
        return self._to_actions(HOME_Q, qs[:LOOK_STEPS], [OPEN] * LOOK_STEPS)

    def _cartesian(self, q, p0, R0, p1, R1, speed):
        """Straight-line TCP path p0->p1 with rotation interpolation; joint steps <= speed,
        TCP travel <= 0.6 m/s (0.03 m per step) so the simulator never scales a step down."""
        dist = float(np.linalg.norm(p1 - p0))
        Rr = R0.T @ R1
        ang = math.acos(max(-1.0, min(1.0, (np.trace(Rr) - 1) / 2)))
        n = max(1, int(math.ceil(max(dist / 0.01, ang / 0.03))))
        out = []
        for k in range(1, n + 1):
            t = k / n
            qn, ok = self.arm.ik(q, p0 + (p1 - p0) * t, _slerp_R(R0, R1, t), iters=60)
            if not ok:
                return out, False
            qn = q + _wrap(qn - q)
            out += _interp(q, qn, speed) if np.abs(qn - q).max() > 1e-9 else []
            q = qn
        # resample so TCP moves at most 0.03 m and joints at most `speed` per step
        res, prev = [], (out[0] if out else q)
        cur = None
        dense = []
        start = out[0] if out else q
        for qq in out:
            dense.append(qq)
        if not dense:
            return [], True
        step_q = [dense[0]]
        acc_p = self.arm.tip(dense[0])[0]
        for qq in dense[1:]:
            p = self.arm.tip(qq)[0]
            if np.linalg.norm(p - acc_p) >= 0.03 * (speed / MAX_D) or np.abs(qq - step_q[-1]).max() >= speed:
                step_q.append(qq); acc_p = p
        if np.abs(step_q[-1] - dense[-1]).max() > 1e-9:
            step_q.append(dense[-1])
        return step_q, True

    def _to_actions(self, q_start, qs, grips):
        acts, prev = [], np.array(q_start, float)
        for q, g in zip(qs, grips):
            d = np.clip(q - prev, -0.05, 0.05)
            acts.append({"type": "joint_delta", "values": [float(v) for v in d], "gripper": float(g)})
            prev = prev + d
        return acts

    def plan(self, rgb: np.ndarray, instruction: str):
        arm = self.arm
        cp, cR = arm.camera(LOOK_Q)
        want = "washer" if "washer" in instruction.lower() else ("nut" if "nut" in instruction.lower() else "bolt")
        parts, cyan = P.find_parts(rgb, cp, cR, arm.cam_fovy, z_part=0.012)
        fix = P.find_fixture_pose(cyan, cp, cR, arm.cam_fovy)
        info = {"want": want, "parts": len(parts), "fixture": fix}
        if not parts or fix is None:
            return None, info
        part = parts[0]
        xy, axis = part["xy"], part["axis"]
        info["part"] = (xy.round(3).tolist(), round(part["length"], 3), round(part["width"], 3))
        # finger-open direction across the part's long axis; pick the sign nearest the current wrist
        yaw = math.atan2(axis[1], axis[0]) + math.pi / 2
        _, Rl = arm.tip(LOOK_Q)
        cur = math.atan2(Rl[1, 1], Rl[0, 1])
        yaw = cur + ((yaw - cur + math.pi / 2) % math.pi - math.pi / 2)
        if want == "washer" or part["length"] < 0.07:
            grasp_z = 0.0015 + PAD_C + PAD_HALF
        else:
            grasp_z = 0.003 + PAD_C + PAD_HALF
        fxy, fyaw = fix
        fxy = fxy - FIX_BIAS  # the block's walls and top push the projected footprint away from the camera
        c, s = math.cos(fyaw), math.sin(fyaw)
        tray = fxy + np.array([[c, -s], [s, c]]) @ TRAY_OFFSET
        info["tray"] = tray.round(3).tolist()
        Rg = _down(yaw)
        # drop yaw: lay a bolt along the tray's long side (fixture y)
        dyaw = fyaw
        dyaw = cur + ((dyaw - cur + math.pi / 2) % math.pi - math.pi / 2)
        Rd = _down(dyaw)
        wps = [  # (position, rotation, gripper, speed, hold steps)
            (np.r_[xy, HOVER], Rg, OPEN, MAX_D, 0),
            (np.r_[xy, grasp_z + 0.05], Rg, OPEN, MAX_D, 0),
            (np.r_[xy, grasp_z], Rg, OPEN, SLOW_D, 2),
            (np.r_[xy, grasp_z], Rg, CLOSED, SLOW_D, 14),
            (np.r_[xy, HOVER + 0.05], Rg, CLOSED, SLOW_D * 1.5, 0),
            (np.r_[tray, HOVER + 0.05], Rd, CLOSED, MAX_D, 0),
            (np.r_[tray, TRAY_DROP], Rd, CLOSED, SLOW_D * 1.5, 2),
            (np.r_[tray, TRAY_DROP], Rd, OPEN, SLOW_D, 14),
            (np.r_[tray, HOVER + 0.05], Rd, OPEN, MAX_D, 0),
        ]
        q, qs, grips = LOOK_Q.copy(), [], []
        g = OPEN
        pos0, R0 = arm.tip(q)
        for pos, R, grip, speed, hold in wps:
            seg, ok = self._cartesian(q, pos0, R0, pos, R, speed)
            if not ok:
                info["ik_fail"] = pos.round(3).tolist()
                return None, info
            qs += seg; grips += [g] * len(seg)
            q = seg[-1] if seg else q
            g = grip
            qs += [q] * hold; grips += [g] * hold
            pos0, R0 = pos, R
        return self._to_actions(LOOK_Q, qs, grips), info

def _wrap(d):
    return (d + math.pi) % (2 * math.pi) - math.pi

def _slerp_R(R0, R1, t):
    """Rotation interpolation via axis-angle of R0^T R1."""
    Rr = R0.T @ R1
    ang = math.acos(max(-1.0, min(1.0, (np.trace(Rr) - 1) / 2)))
    if ang < 1e-6:
        return R0
    ax = np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]]) / (2 * math.sin(ang))
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    a = ang * t
    return R0 @ (np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K)

class PickerState:
    def __init__(self):
        self.episode = None
        self.plan = None
        self.info = None
