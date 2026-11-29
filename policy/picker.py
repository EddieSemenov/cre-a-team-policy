"""Scripted camera picker: look, find the part, pick it, drop it in the tray.

Step 0 returns one chunk that moves the arm to a look pose where the wrist camera sees the work area.
The next call (step LOOK_STEPS) finds the part and the fixture in the wrist image, plans the whole
pick-and-place in joint space with IK, and every later call plays that plan back.
"""
from __future__ import annotations

import base64
import math
import time
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .kin import Arm
from . import perception as P
from .parse import parse_instruction, clause_skill, normalise as _normalise_text

HERE = Path(__file__).resolve().parent
HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
LOOK_Q = np.array([-2.6859, -1.4406, -1.3922, -1.8879, 1.5703, 0.5995])
MAX_D = 0.048          # rad per step, under the 0.05 clamp
SLOW_D = 0.02          # near the part and the tray
FLANGE_STEP = 0.014    # m per 50 ms step = 0.32 m/s at the flange; the protective stop is at 0.6 m/s
LOOK_SETTLE = 4
OPEN, CLOSED = 1.0, 0.0
GRIP_HELD_MIN = 0.108  # measured gripper opening above which something is held
HELD_MIN = 34           # finger gap (px) above which something is held: empty 25, held 46+ (calibrated)
PAD_C = 0.081          # pad centre below the TCP along the approach axis
PAD_HALF = 0.033
HOVER = 0.20
TRAY_DROP = 0.145      # TCP height over the tray floor when releasing
TRAY_OFFSET = np.array([-0.0735, 0.0])
FIX_BIAS = np.array([-0.0133, -0.0121])
# fixture-frame seat positions (m), from assets/fixture/fixture_v3.json
POCKETS = {"m24": (np.array([0.07735, -0.0825]), 0.041), "m30": (np.array([0.07735, 0.0775]), 0.051),
           "m36": (np.array([0.07735, -0.005]), 0.060)}
BLOCK_TOP = 0.115
# bolt kit: (length, head height, shank diameter) and its bore centre in the fixture frame
BOLTS = {"m16": (0.050, 0.010, 0.016, np.array([0.0072, 0.0035])),
         "m24": (0.070, 0.015, 0.024, np.array([0.0072, 0.0860])),
         "m30": (0.100, 0.0187, 0.030, np.array([0.0072, -0.0825]))}
FOOT_HALF = np.array([0.125, 0.115])   # fixture footprint half-size (m)  # tray centre in the fixture frame (m)

FLAT_BIAS = np.array([0.0038, 0.0017])   # measured bias of the blob centre of a flat part at the look pose


# Where the seats are. The fixture pose comes from a rectangle fitted to the cyan outline on the table plane;
# the block is 115 mm high, so its outline is pushed away from the camera by an amount that depends on where
# the fixture stands and how it is turned: the centre is off by 5.6 mm median, 7.8 at p90 (760 looks with
# truth). perception.fit_fixture slides the fixture's known shape over the outline instead. Only the seat
# targets (pockets, bolt holes, a washer over a hole) use that pose: everything tuned in the rectangle's
# frame (the tray, leaning bolts, a washer onto a standing bolt) keeps the old one.
SEAT_FIT_MISMATCH = 0.25   # share of the outline the model leaves unexplained, above which the fit is not used
SEAT_FIT_SHIFT = 0.015     # a fit further than this from the rectangle estimate is not used either (m)
SEAT_BIAS = np.array([0.0002, 0.0007])   # what is left of the fit's error on 757 look scenes (median 0.9 mm before, 0.5 after)
# A flat part's blob is its top face. Projected on that face's plane its centre is off by the same
# 1.9, 3.3 mm for every size and place (347 nuts, 0.5 mm median left); on the fixed 12 mm plane the M36 nut
# is 8.8 mm off.
NUT_TOP = {"m24": 0.0215, "m30": 0.0256, "m36": 0.031}
NUT_TOP_BIAS = np.array([0.0019, 0.0033])
WASHER_T = {"m12": 0.0025, "m16": 0.003, "m20": 0.003, "m33": 0.005}    # washer thickness: where its top face is


# Where the camera is when it looks. The arm is still coming to rest when the picture is taken: the joints are
# 0.003 to 0.004 rad short of the look pose, by a different amount after a pick-and-place than after the first
# look move, so what the look pose says a pixel shows is 1 to 2.5 mm off, and the second part of a task is
# placed that much worse than the first (nuts picked after another move: 2.1 to 2.7 mm off their pocket in the
# hand, 1.0 on a first look). The seat frame and the flat-part centres use the camera pose of the joints as
# measured at the look (proprio), with the offsets left with that camera (937 look scenes with truth: fixture
# 0.54 mm median, nut centres 0.45, washer centres 0.31).
SEAT_CAM_JOINTS = True       # False: the look pose as planned, with the offsets measured for it
LOOK_Q_MAX_OFF = 0.02        # measured joints further than this from the look pose are not used (rad)
SEAT_BIAS_Q = np.array([-0.0001, -0.0006])
NUT_TOP_BIAS_Q = np.array([0.0009, 0.0022])
WASHER_TOP_BIAS_Q = np.array([0.0014, 0.0023])


def _top_centre(self, part, z, kind="nut"):
    """Centre of a flat part from its outline on the plane of its top face, at height z."""
    cam = getattr(self, "seat_cam", None)
    if cam is not None:
        return P.to_plane(cam[0], cam[1], self.arm.cam_fovy, part["uv"], z)[:, :2].mean(0) \
            - (NUT_TOP_BIAS_Q if kind == "nut" else WASHER_TOP_BIAS_Q)
    cp, cR = self.arm.camera(LOOK_Q)
    return P.to_plane(cp, cR, self.arm.cam_fovy, part["uv"], z)[:, :2].mean(0) - NUT_TOP_BIAS


def _nut_centre(self, nut, size):
    """Centre of a flat pocket nut, from its outline on the plane of its top face (see NUT_TOP)."""
    if size not in NUT_TOP or len(nut.get("uv", ())) < 12:
        return _centre(nut)
    return _top_centre(self, nut, NUT_TOP[size])


def _centre(p):
    """Centre of a flat part on the table: the blob centre less the measured bias, or the exact position
    when whoever built the part list knows it (`xy_true`: the farm's oracle mode, never the camera)."""
    return np.asarray(p["xy_true"], float).copy() if p.get("xy_true") is not None else p["xy"] - FLAT_BIAS


def _xy(p):
    """Where a part is, as seen (or exactly, when the part list knows: see _centre)."""
    return np.asarray(p["xy_true"], float).copy() if p.get("xy_true") is not None else p["xy"]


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
        self.nut_tries = 0

    def reset(self):
        self.nut_tries = 0
        self.hole_tries = 0
        self.hole_knocks = 0
        self.washer_tries = 0
        self.stand_tries = 0
        self.lean_tries = 0
        self.lay_tries = 0
        self.lay_last = None     # where a bolt was when laying it down was last tried
        self.laid = None         # (where, size) a standing bolt was laid on its side
        self.clauses = None      # the instruction as ordered clauses, each with its own state (see plan)
        self.clause_text = None
        self.pending = None      # the pick-and-place now running: which clause, what it took, was it held
        self.stood_at = None     # where this policy stood a bolt on its head on the table (for the tray)
        self.stand_dead = False  # the stand-up search found no safe route in this episode
        self.stand_last = None   # where the bolt was when the upright carry was last tried

    def look_chunk(self):
        qs = _interp(HOME_Q, LOOK_Q, 0.01)
        qs += [LOOK_Q] * LOOK_SETTLE
        return self._to_actions(HOME_Q, qs, [OPEN] * len(qs))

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

    def _slow(self, q_start, qs, grips, marks=()):
        """Re-time a joint path so the flange moves at most FLANGE_STEP and every joint at most MAX_D per step."""
        out_q, out_g, out_m = [], [], []
        prev = np.array(q_start, float)
        fprev = self.arm.flange(prev)
        marks = set(marks)
        for i, (q, g) in enumerate(zip(qs, grips)):
            q = np.array(q, float)
            f = self.arm.flange(q)
            n = max(1, int(math.ceil(max(np.linalg.norm(f - fprev) / FLANGE_STEP,
                                         np.abs(q - prev).max() / MAX_D))))
            for k in range(1, n + 1):
                out_q.append(prev + (q - prev) * (k / n)); out_g.append(g)
            if i in marks:
                out_m.append(len(out_q) - 1)
            prev, fprev = q, f
        self.marks_out = out_m
        return out_q, out_g

    def _to_actions(self, q_start, qs, grips, marks=()):
        qs, grips = self._slow(q_start, qs, grips, marks)
        # ease in and out of every move: no step more than ~1.6x the previous one at the ends
        acts, prev = [], np.array(q_start, float)
        for q, g in zip(qs, grips):
            d = np.clip(q - prev, -0.05, 0.05)
            acts.append({"type": "joint_delta", "values": [float(v) for v in d], "gripper": float(g)})
            prev = prev + d
        return acts

    def holding(self, rgb, grip=None):
        """Right after a lift: is a part between the fingers? The measured gripper opening (proprio,
        0 closed .. 1 open) says so directly: closed on nothing it reads ~0, on the thinnest kit part
        (a 16 mm shank) ~0.2. Without it, fall back on the finger gap in the wrist view, which shadows
        can fool."""
        self.last_check = {"grip": grip}
        if grip is not None and 0.0 <= float(grip) <= 1.0:
            held = float(grip) > GRIP_HELD_MIN
        else:
            g = P.finger_gap(rgb)
            self.last_check["gap"] = g
            held = g < 0 or g > HELD_MIN
        if getattr(self, "pending", None) is not None:
            self.pending["held"] = bool(held)       # plan() reads this at the next look
        return held

    def plan(self, rgb: np.ndarray, instruction: str):
        """One look, one plan. When the look ends with no plan because the only bolt in sight is not the one
        asked for (the refusal that leaves an episode at zero), the same picture is read again with two gates
        open, one after the other: first the crop classifier may call an outline a bolt that the rules call
        something else (where it is sure), then the search for a bolt leaning on the block also runs. Looks
        that give a plan, and looks that refuse nothing, are untouched."""
        lq = getattr(self, "look_q", None)
        self._relax = 0
        plan, info = self._plan_once(rgb, instruction)
        if plan is not None or not RELAX_REFUSAL or getattr(self, "cropnet", None) is None:
            return plan, info
        said = [str(x) for x in ((info or {}).get("skips") or [])] + [str((info or {}).get("skip"))]
        if not any("which the instruction does not ask for" in x for x in said):
            return plan, info
        for level in (1, 2):
            self.look_q, self._relax = lq, level
            try:
                plan2, info2 = self._plan_once(rgb, instruction)
            except Exception:
                plan2, info2 = None, None
            finally:
                self._relax = 0
            if plan2 is not None:
                info2["relaxed"] = level
                return plan2, info2
        return plan, info

    def _plan_once(self, rgb: np.ndarray, instruction: str):
        arm = self.arm
        if not isinstance(instruction, str):   # be liberal: a phrasing object instead of plain text
            instruction = (instruction.get("text", "") if isinstance(instruction, dict) else str(instruction or ""))
        cp, cR = arm.camera(LOOK_Q)
        want = "washer" if "washer" in instruction.lower() else ("nut" if "nut" in instruction.lower() else "bolt")
        parts, cyan = P.find_parts(rgb, cp, cR, arm.cam_fovy, z_part=0.012)
        fix = P.find_fixture_pose(cyan, cp, cR, arm.cam_fovy)
        info = {"want": want, "parts": len(parts), "fixture": fix}
        if fix is None:
            return None, info
        fxy, fyaw = fix
        fxy = fxy - FIX_BIAS  # the block's walls and top push the projected footprint away from the camera
        c, s = math.cos(fyaw), math.sin(fyaw)
        Rf = np.array([[c, -s], [s, c]])
        tray = fxy + Rf @ TRAY_OFFSET
        self.seat_pose, self.seat_cam = None, None
        try:        # the camera where the measured joints put it (see SEAT_CAM_JOINTS)
            lq = np.asarray(getattr(self, "look_q", None), float) if getattr(self, "look_q", None) is not None else None
            if SEAT_CAM_JOINTS and lq is not None and lq.shape == (6,) and np.isfinite(lq).all() \
                    and np.abs(_wrap(lq - LOOK_Q)).max() < LOOK_Q_MAX_OFF:
                self.seat_cam = arm.camera(LOOK_Q + _wrap(lq - LOOK_Q))
                info["look_off"] = round(float(np.abs(_wrap(lq - LOOK_Q)).max()), 4)
        except Exception:
            self.seat_cam = None
        self.look_q = None       # one look, one reading
        try:        # the fixture's known shape fitted to its outline: the frame the seat targets are measured in
            scp, scR = self.seat_cam if self.seat_cam is not None else (cp, cR)
            sxy, syaw, miss = P.fit_fixture(cyan, scp, scR, arm.cam_fovy, fxy, fyaw)
            if miss < SEAT_FIT_MISMATCH and np.linalg.norm(sxy - fxy) < SEAT_FIT_SHIFT and abs(_wrap(syaw - fyaw)) < 0.06:
                self.seat_pose = (np.asarray(sxy, float) - (SEAT_BIAS_Q if self.seat_cam is not None else SEAT_BIAS),
                                  np.array([[math.cos(syaw), -math.sin(syaw)], [math.sin(syaw), math.cos(syaw)]]))
            info["seat_fit"] = (round(float(miss), 3), (np.asarray(sxy) - fxy).round(4).tolist())
        except Exception:
            pass
        # ignore anything already lying in the tray
        parts = [p for p in parts if not (abs((Rf.T @ (p["xy"] - tray))[0]) < 0.07 and abs((Rf.T @ (p["xy"] - tray))[1]) < 0.13)]
        on_fixture = lambda p: bool(np.all(np.abs(Rf.T @ (p["xy"] - fxy)) < FOOT_HALF + 0.012))
        info["parts"] = len(parts)
        low = _normalise(instruction)
        if not parts and "bolt" not in low:
            return None, info
        info["instruction"] = low
        free = [p for p in parts if not on_fixture(p)]
        for p in free:                       # an M24 or M30 on its head against the block: a bolt, not a nut
            _mark_big_leaner(p, fxy, Rf, cp, cR, arm.cam_fovy)
        # Every goal of the instruction is a bolt standing in the tray: there a sure "bolt, standing" is followed
        # even on an outline the rules call no bolt (see CN_STAND_CROSS). With any other goal nothing changes.
        cl0 = self._clauses(instruction, low)
        stand_goal = bool(cl0) and all(c["skill"] == "standing_tray" for c in cl0)
        info["cn"] = self._second_opinion(rgb, free, stand_goal=stand_goal)
        for p in free:                       # a bolt on its head in the open: sized by its tip face, not its smear
            if (size := _stand_size(p, arm)) is not None:
                p["stands"] = size
        # a small bolt leaning on the block is invisible to find_parts: add it as a part of its own when
        # the instruction names more bolts than the camera found, and let the bolt skills pull it off
        clauses = self._clauses(instruction, low)
        lean_used = max([c["count"].get("lean_tries", 0) for c in clauses if c["kind"] in ("bolt", None)] or [0])
        if "bolt" in low and lean_used < LEAN_TRIES:
            seen_bolts = sum(1 for p in free if _is_bolt(p))
            # ... or names a bolt size that no bolt in sight has ("the M16 bolt" beside a lying M24)
            sized = {c["size"] for c in clauses if c["kind"] in ("bolt", None) and c.get("size") in BOLTS}
            unseen = any(not any(_is_bolt(p) and _bolt_size(p) == sz for p in free) for sz in sized)
            if seen_bolts < _bolts_named(low) or unseen or getattr(self, "_relax", 0) >= 2:
                for ln in P.find_leaners(rgb, cyan, cp, cR, arm.cam_fovy, fxy, Rf)[:1]:
                    lp = {"lean": True, "xy": fxy + Rf @ np.array([LEAN_FACE_X + LEAN_AXIS_OUT, ln["y"]]),
                          "lean_y": ln["y"], "axis": Rf[:, 0].copy(), "length": 0.050, "width": 0.016, "hexness": 0.0,
                          "mean_r": 0.0, "af_hex": 0.0, "hex_corner": None, "px": ln["px"],
                          "uv": np.zeros((0, 2), int), "fix": (fxy, Rf)}
                    free.append(lp); parts.append(lp)
        if not parts:        # an empty table and no bolt leaning on the block either
            return None, info
        # The instruction as ordered clauses (parse.py): which part goes to which seat. Each clause keeps its
        # own tries and a "placed" flag; a clause that is placed is never run again, on any part.
        todo = [c for c in clauses if c["skill"]]
        if not todo:
            info["skip"] = "no known goal in the instruction"
            return None, info
        # what the camera saw (length, width, hexness in mm) and why each skill passed: for the run log
        seen = [(round(p["length"] * 1000), round(p["width"] * 1000), round(p.get("hexness", 0) * 1000),
                 int(on_fixture(p))) for p in parts]
        ctx = {"parts": parts, "free": free, "tray": tray, "single": len(todo) == 1, "low": low,
               "kinds": {c["kind"] for c in clauses}}
        self._settle_pending(clauses, ctx)
        last, skips = info, []
        for c in todo:
            if c["placed"]:
                continue
            target, why = self._choose(c, clauses, ctx)
            if target is None:
                skips.append(why)
                last = dict(info, skip=why)
                continue
            base = dict(info, clause=clauses.index(c))
            # nothing is placed after this part: what is done to it cannot disturb a later step
            base["last"] = bool(not c["all"] and not c.get("n_parts") and all(x["placed"] or x is c for x in todo))
            if c.get("seat_size"):
                base["seat_size"] = c["seat_size"]
                if c["skill"] == "bolt_hole" and c["seat_size"] in BOLTS and not target.get("kind") and not target.get("lean"):
                    target["size"] = c["seat_size"]     # the instruction names the hole: the bolt is of that size
            if c["kind"] == "bolt" and ("washer" in (c.get("ref") or []) or any(
                    d is not c and d["kind"] == "washer" and d["seat"] == "hole" for d in clauses)):
                base["through_washer"] = True
                if c.get("seat_bolt"):                  # "the hole for the biggest bolt": of the bolts on the table
                    bolts = sorted((p for p in free if _is_bolt(p) and not p.get("lean")), key=_bolt_size)
                    if len(bolts) >= (3 if c["seat_bolt"] == "mid" else 2):
                        pick = bolts[{"min": 0, "max": -1, "mid": len(bolts) // 2}[c["seat_bolt"]]]
                        base["seat_size"] = _size_class(pick, "bolt")
            for k in COUNTERS:                          # the skills count their tries on the planner: per clause
                setattr(self, k, c["count"].get(k, 0))
            if c["skill"] == "tray":
                c["count"]["tray_tries"] = c["count"].get("tray_tries", 0) + 1
                if c["count"]["tray_tries"] > TRAY_TRIES and not ctx["single"]:
                    plan, out = None, dict(base, skip="tray: out of tries")
                else:
                    plan, out = self._plan_tray(parts, low, tray, Rf, base, target=target,
                                                want=c["kind"] or _guess_kind(target) or "bolt")
            elif c["skill"] == "standing_tray":
                plan, out = self._plan_bolt_standing_tray(free, fxy, fyaw, Rf, tray, base, target=target)
            elif c["skill"] == "nut_pocket":
                plan, out = self._plan_nut_pocket(free, fxy, fyaw, Rf, base, target=target)
            elif c["skill"] == "washer_hole":
                plan, out = self._plan_washer_hole(free, fxy, fyaw, Rf, base, target=target)
            elif c["skill"] == "washer_on_bolt":
                plan, out = self._plan_washer_on_bolt(free, base, target)
            else:
                plan, out = self._plan_bolt_hole(free, fxy, fyaw, Rf, base, target=target)
            for k in COUNTERS:
                c["count"][k] = getattr(self, k, 0)
            if plan is not None:
                out.setdefault("mode", "tray")
                out["seen"], out["skips"] = seen, skips
                if out["mode"] in PLACE_MODES:          # a pick-and-place: remember what was taken (see _settle_pending)
                    self.pending = {"clause": clauses.index(c), "held": None,
                                    "key": _size_key(target, c),
                                    "size": target.get("size") if target.get("kind") else None,
                                    "count": len(self._cands(c, ctx, wide=True)),
                                    "others": [np.array(p["xy"], float) for p in parts if p is not target],
                                    "xy": np.array(target["xy"], float), "mode": out["mode"],
                                    "sz": _size_class(target, "bolt") if _is_bolt(target) else None}
                return plan, out
            skips.append(out.get("skip") or ("unsafe" if out.get("unsafe") else ("ik_fail" if "ik_fail" in out else "?")))
            last = out
        if all(c["placed"] for c in todo):
            last = dict(info, skip="all placed")        # done: hold still, never touch what is left on the table
        last["seen"], last["skips"] = seen, skips
        return None, last

    def _second_opinion(self, rgb, free, stand_goal=False):
        """Ask the crop classifier about every outline off the fixture and keep its label on the part where
        it is sure (see CN_SURE). Returns what it changed, for the run log: (rules' label, its label, how
        sure) for each outline where the two differ. Without a model nothing is asked and nothing changes."""
        net = getattr(self, "cropnet", None)
        if net is None:
            return None
        sure = {}
        for p in free:
            if p.get("kind") or p.get("lean") or len(p.get("uv", ())) < 12:
                continue
            try:
                r = net.read(rgb, p["uv"])
            except Exception:
                continue
            if r["kind"] is None or r["kind"] not in CN_KINDS or r["p"] < CN_SURE:
                continue
            cross = CN_STAND_CROSS and stand_goal and r["kind"] == "bolt" and r["pose"] == "standing" \
                and r["p_pose"] >= CN_SURE_POSE
            if CN_BOLT_AGREE and (r["kind"] == "bolt") != _is_bolt(p) and not cross \
                    and not (getattr(self, "_relax", 0) and r["kind"] == "bolt"):
                continue                 # it may not make a bolt of what the rules call no bolt, nor the reverse
                                         # (after a refusal it may make one: see plan)
            # The kit holds one of each part, and a part can show as two outlines (a standing bolt's head and
            # its smeared shank): only the largest outline called a given part carries the label. The others
            # stay with the rules, which is how they were handled before.
            if r["part"] not in sure or len(p["uv"]) > len(sure[r["part"]][0]["uv"]):
                sure[r["part"]] = (p, r)
        changed = []
        for p, r in sure.values():
            k0 = _guess_kind(p)
            before = (k0, _size_class(p, k0) if k0 else None)
            p["cn"] = {"kind": r["kind"], "size": r["size"], "p": round(r["p"], 3),
                       "pose": r["pose"] if r["p_pose"] >= CN_SURE_POSE else None}
            if before != (r["kind"], r["size"]):
                changed.append((before[0], before[1], r["kind"], r["size"], p["cn"]["pose"], round(r["p"], 2)))
        return changed

    def trim_release(self, actions, grip):
        """Called with the gripper reading at the grasp check: a staged opening is planned for the reading the
        part's nominal width gives (release_ref); shift its steps by what this grasp reads instead."""
        ref = getattr(self, "release_ref", None)
        if ref is None or grip is None or not (0.05 < float(grip) < 0.95) or abs(float(grip) - ref) > GRIP_TRIM_MAX:
            return
        for a in actions:
            if 0.0 < a["gripper"] < 1.0:
                a["gripper"] = float(a["gripper"] + float(grip) - ref)

    def _seat(self, fxy, Rf):
        """Origin and axes to measure seat positions from: the fitted fixture pose when this look has one."""
        sp = getattr(self, "seat_pose", None)
        return sp if sp is not None else (fxy, Rf)

    # ------------------------------------------------------------------ clauses: which part, and is it done

    def _clauses(self, instruction, low):
        if getattr(self, "clauses", None) is None or getattr(self, "clause_text", None) != instruction:
            cl = parse_instruction(instruction) or _keyword_clauses(low)
            if any(c.get("fallback") for c in cl):      # a part named without a seat: its kind's own seat was assumed
                print(f"[picker] parser fallback: {[(c['kind'], c['seat']) for c in cl if c.get('fallback')]} for {instruction!r}", flush=True)
            for c in cl:
                c.update(skill=clause_skill(c), placed=False, count={}, mem=None, n_seen=0)
            self.clauses, self.clause_text, self.pending = cl, instruction, None
        return self.clauses

    def _cands(self, c, ctx, wide=False):
        """The parts a clause may mean, before its size or position words are applied. wide: everything
        that could be of the kind, for counting what is left on the table."""
        free, kind = ctx["free"], c["kind"]
        if kind is None and c["skill"] in ("tray", "standing_tray"):
            # The instruction names no kind ("the two parts", "both parts", "it"). A decoy or a piece of
            # clutter in a seat scores 0, so such a clause moves something only when there is nothing to
            # confuse it with: exactly as many parts on the table as it names, judged once, at first sight.
            if c.get("none_ok") is None:
                want_n = c.get("n_parts") or (None if c["all"] else 1)
                c["none_ok"] = want_n is not None and len(ctx["parts"]) == want_n
            return list(free) if c["none_ok"] else []
        if c["skill"] == "tray":
            kind = kind or "bolt"
            pool = ctx["parts"] if ctx["single"] else free
            out = [p for p in pool if _guess_kind(p) == kind]
            other = {"nut": "washer", "washer": "nut"}.get(kind)
            if other and other not in ctx.get("kinds", ()):
                # Small nuts and washers cannot be told apart from above (an M12 washer reads as a nut in a
                # third of its looks, and every washer has a nut of nearly its outline). When the instruction
                # names only this kind, any flat part that is not surely the other kind may be meant, as soon
                # as the guessed ones are fewer than the wording implies or none of them has the named size.
                need = 3 if c["rank"] == "mid" else (2 if c["rank"] or c["other"] else 1)
                sized = not c["size"] or any(_size_class(p, kind) == c["size"] for p in out)
                if wide or len(out) < need or not sized:      # (the count of what is left must not flicker)
                    out = [p for p in pool if not _is_bolt(p) and not p.get("lean") and not _surely(p, other)
                           and p["length"] * max(p["width"], 0.005) > SPECK]
            if not out:
                out = [p for p in pool if _guess_kind(p) is None]    # a leaning or standing bolt looks short and fat
            if not out and ctx["single"]:
                out = list(pool)
            return out
        if c["skill"] == "standing_tray":
            out = [p for p in free if _is_bolt(p) or (not p.get("kind") and p["length"] > 0.05)]
            if not out and ctx["single"]:
                # a short bolt on its head is a stub from above (20-55 mm): with one goal in the task, the
                # largest thing that is no flat nut or washer is the bolt
                stubs = [p for p in free if not p.get("kind") and not p.get("lean") and not _is_flat_nut(p)
                         and not _task_washer(p) and _guess_kind(p) != "washer" and len(p.get("uv", ())) >= 12
                         and p["length"] * max(p["width"], 0.005) > SPECK]
                out = sorted(stubs, key=lambda p: -p["length"] * max(p["width"], 0.005))[:1]
            return out
        if c["skill"] == "washer_on_bolt":
            return [p for p in free if _task_washer(p)]
        if c["skill"] == "nut_pocket":
            nuts = [p for p in free if _is_flat_nut(p) or _is_edge_nut(p)]
            sure = [p for p in nuts if not _is_dim_nut(p)]
            need = 3 if c["rank"] == "mid" else (2 if c["rank"] or c["other"] else 1)   # nuts the wording implies
            return nuts if wide or len(sure) < need else sure
        if c["skill"] == "washer_hole":
            flat = [p for p in free if not _is_bolt(p) and p["length"] < 1.45 * max(p["width"], 1e-3)]
            flat = [p for p in flat if p.get("hexness", 0.0) < 0.022] or flat     # rings, not hexagons
            if any(p.get("kind") for p in free):
                flat = [p for p in free if p.get("kind") == "washer"]
            return flat
        return [p for p in free if _is_bolt(p)]

    def _settle_pending(self, clauses, ctx):
        """The last plan was a pick-and-place for one clause. If the part came up in the fingers and there is
        now one part fewer of its kind on the table, the clause is placed. If it came up but is still on the
        table somewhere (dropped), only that same part may be taken again: never its neighbour."""
        pend, self.pending = getattr(self, "pending", None), None
        if pend is None or pend["held"] is False or pend["clause"] >= len(clauses):
            return
        c = clauses[pend["clause"]]
        if c["skill"] == "washer_on_bolt":             # one shot: the washer on the bolt still looks like a washer
            c["placed"] = True
            return
        left = len(self._cands(c, ctx, wide=True))
        c["took"] = pend.get("sz")                     # the size of the bolt this clause took (see _choose_words)
        if not c["all"]:
            c["mem"] = (pend["key"], pend["size"])
            c["others"] = pend.get("others", [])
            if left < pend["count"]:
                c["placed"] = True
        elif left == 0:
            c["placed"] = True

    def _choose(self, c, clauses, ctx):
        """The part a clause means (_choose_words). A single tray clause for a nut or a washer never ends in
        a refusal: when its words cannot be matched to what is seen (a size that reads one class off, a rank
        word with one part out of sight) it falls back on the plain rule of the versions before the clause
        logic, the smallest, nearest or largest flat part. Bolts keep the refusal: with one bolt out of sight
        the visible one is the decoy as often as not (farm, c_bolt24_tray_d30)."""
        pick, why = self._choose_words(c, clauses, ctx)
        if pick is None and ctx["single"] and c["skill"] == "tray" and c["mem"] is None and not c["placed"] \
                and c["kind"] in ("nut", "washer"):
            pool = self._cands(c, ctx) or [p for p in ctx["parts"] if not _is_bolt(p)]
            if pool:
                return _select(pool, c["kind"], ctx.get("low", ""), ctx["tray"]), ""
        return pick, why

    def _choose_words(self, c, clauses, ctx):
        """The part a clause means among those on the table now, or (None, why)."""
        cands = self._cands(c, ctx)
        kind = c["kind"] or {"nut_pocket": "nut", "washer_hole": "washer"}.get(c["skill"], "bolt")
        noun = kind
        if not any(d is not c and d["placed"] and d["kind"] == c["kind"] for d in clauses):
            c["n_seen"] = max(c["n_seen"], len(cands))
        if not cands:
            return None, f"no {noun}"
        key = lambda p: _size_key(p, c)
        if c["mem"] is not None:                      # it was lifted once: only that same part again
            # a part that still lies where another lay at that pick is that other part, whatever its size
            # looks like; the dropped one can look different where it landed (half in shadow, on its side)
            moved = [p for p in cands if all(np.linalg.norm(p["xy"] - o) > STAYED for o in c.get("others", []))]
            cands = [p for p in moved if _same_part(key(p), p, c["mem"], c)] or moved
            if not cands:
                return None, f"{noun}: the part taken before is not on the table"
            # which part the clause means was settled at the first pick: no size or rank test again
            return min(cands, key=lambda p: abs(math.log(max(key(p), 1e-9) / max(c["mem"][0], 1e-9)))), ""
        if not c["size"] and kind == "bolt" and c["skill"] == "bolt_hole" and c.get("seat_size") in BOLTS and len(cands) > 1:
            # "the bolt into the M24 hole" with two bolts in sight: the one that measures M24; if none does (a
            # bolt on its head or half seen measures short), not one that plainly lies there whole as another size
            whole = {"m16": 0.052, "m24": 0.078, "m30": 0.108}
            fit = [p for p in cands if _size_class(p, "bolt") == c["seat_size"]] or \
                [p for p in cands if p.get("lean") or p["length"] < whole[_size_class(p, "bolt")]]
            cands = fit or cands
        if c["size"]:
            sizes = KIT_SIZES[kind]
            # a nut on its edge is only sized roughly: one kit size either way passes, it is toppled first
            # and measured again lying flat
            near = lambda p: kind == "nut" and not _is_flat_nut(p) and c["size"] in sizes \
                and abs(sizes.index(_size_class(p, kind)) - sizes.index(c["size"])) <= 1
            cands = [p for p in cands if _size_class(p, kind) == c["size"] or near(p)]
            if not cands:
                return None, f"no {c['size']} {noun}"
        if c["other"]:                                # "the other bolt": not one an earlier clause took
            taken = [d["mem"] for d in clauses if d is not c and d["kind"] == c["kind"] and d["mem"] is not None]
            cands = [p for p in cands if not any(_same_part(key(p), p, m, c) for m in taken)]
            if not cands:
                return None, f"no other {noun}"
        if c["near"]:
            ref = ctx["tray"] if c["near"][0] == "tray" else np.zeros(2)
            dist = lambda p: float(np.linalg.norm(p["xy"] - ref))
            return (min if c["near"][1] == "min" else max)(cands, key=dist), ""
        order = sorted(cands, key=key)
        if c["rank"] == "min" and c["skill"] != "nut_pocket":       # the smallest: but not a speck of glare
            order = [p for p in order if p.get("kind") or p.get("lean") or key(p) > SPECK] or order
        if c["rank"] is None:
            return order[-1], ""                      # the only one of its kind, or the largest
        # Bolts come in three sizes. Rank clauses that go together and include a middle one ("the two smaller
        # bolts", "the two larger") name sizes: smallest M16, middle M24, largest M30. Each clause takes a bolt
        # of a size the group still wants, whatever an earlier clause happened to take first (the M24, when the
        # M16 leant out of sight): never the size the group leaves out.
        group = [d for d in clauses if d["kind"] == "bolt" and d["skill"] == "bolt_hole" and d["rank"] and not d["all"]]
        if kind == "bolt" and c["skill"] == "bolt_hole" and any(d["rank"] == "mid" for d in group):
            named = {"min": "m16", "mid": "m24", "max": "m30"}
            wanted = {named[d["rank"]] for d in group} - {d.get("took") for d in group if d["placed"]}
            fit = [p for p in order if _size_class(p, "bolt") in wanted]
            if fit:
                own = [p for p in fit if _size_class(p, "bolt") == named[c["rank"]]]
                return (own or fit)[0], ""
        # rank among the parts of this kind that were on the table at the start
        implied = 3 if c["rank"] == "mid" else 2
        n = max(implied, c["n_seen"])
        done = [d for d in clauses if d is not c and d["placed"] and d["kind"] == c["kind"] and not d["all"]]
        idx = {"min": 0, "max": n - 1, "mid": n // 2}
        gone = [idx[d["rank"]] for d in done if d["rank"]]
        left = [i for i in range(n) if i not in gone]
        want = idx[c["rank"]]
        if len(gone) == len(done) and want in left and len(order) >= len(left) - 0:
            pos = left.index(want)
            pick = order[pos] if c["rank"] != "max" else order[len(order) - (len(left) - pos)]
            return pick, ""
        # some parts of this kind are out of sight (or an earlier clause took an unknown one): the extreme of
        # what is visible, but only if its absolute size does not contradict the word
        pick = order[0] if c["rank"] == "min" else (order[-1] if c["rank"] == "max" else order[len(order) // 2])
        cls = _size_class(pick, kind)
        sizes = KIT_SIZES[kind]
        bad = (c["rank"] == "min" and cls == sizes[-1]) or (c["rank"] == "max" and cls == sizes[0]) \
            or (c["rank"] == "mid" and cls in (sizes[0], sizes[-1])) \
            or (kind == "bolt" and c["rank"] == "min" and cls != "m16")   # the hidden one is usually a leaning M16
        if bad:
            return None, f"selected {noun} looks {cls}, which the instruction does not ask for"   # never seat a decoy
        return pick, ""

    def _plan_tray(self, parts, low, tray, Rf, info, target=None, want=None):
        arm = self.arm
        fyaw = math.atan2(Rf[1, 0], Rf[0, 0])
        cp, cR = arm.camera(LOOK_Q)
        if target is not None:       # plan() chose the part its clause names
            want, part = want or "bolt", target
        else:
            want = "washer" if "washer" in low else ("nut" if "nut" in low else "bolt")
            kinds = [k for k in ("bolt", "nut", "washer") if k in low] or [want]
            # several named kinds ("the bolt and the washer"): take whichever is still out
            cands = []
            for k in kinds:
                sub = [p for p in parts if _is_kind(p, k)]
                if not sub and len(kinds) == 1:
                    sub = parts          # a leaning or standing bolt can look short and fat from above
                if sub:
                    cands.append((k, _select(sub, k, low, tray)))
            if not cands:
                info["skip"] = "nothing to put in the tray"
                return None, info
            want, part = cands[0]
        if part.get("lean"):
            return self._plan_unlean(part, parts, info)

        xy, axis = part["xy"], part["axis"]
        L = part["length"]
        pose = "flat"
        if want == "bolt":
            pose = "lying" if L >= 0.108 else ("standing" if L >= 0.083 else "leaning")
            if pose == "standing" and _lies_flat(part, cp, cR, arm.cam_fovy):
                pose = "lying"                    # an M24 on its side, not an M30 on its head
            if part.get("pose") in ("lying", "standing", "leaning"):
                pose = part["pose"]
        if pose in ("standing", "leaning"):
            # the visible pixels sit well above the table: re-project them at mid height
            zmid = 0.06 if pose == "standing" else 0.045
            xy = P.to_plane(cp, cR, arm.cam_fovy, part["uv"], zmid)[:, :2].mean(0)
        if part.get("xy_true") is not None:
            xy = np.asarray(part["xy_true"], float).copy()
        info["pose"] = pose
        info["part"] = (xy.round(3).tolist(), round(part["length"], 3), round(part["width"], 3))
        # finger-open direction across the part's long axis; pick the sign nearest the current wrist
        yaw = math.atan2(axis[1], axis[0]) + math.pi / 2
        _, Rl = arm.tip(LOOK_Q)
        cur = math.atan2(Rl[1, 1], Rl[0, 1])
        yaw = cur + ((yaw - cur + math.pi / 2) % math.pi - math.pi / 2)
        if pose == "standing":
            grasp_z = 0.045 + PAD_C + PAD_HALF   # pads around the upper shank
        elif pose == "leaning":
            grasp_z = 0.137                       # pad tips just above the table as they close
        elif want == "washer" or part["length"] < 0.07:
            grasp_z = 0.130                       # washer / small flat part: pads close at the rim
        else:
            grasp_z = 0.135                       # lying bolt: pads meet the shank, not the table
        info["tray"] = tray.round(3).tolist()
        Rg = _down(yaw)
        # drop yaw: lay a bolt along the tray's long side (fixture y). The tray is only 95 mm wide between
        # its front wall and the 115 mm block, so fully open fingers hit the block: a bolt is let go with
        # the fingers opened just past its shank, and a round part with the fingers along the long side.
        if want == "bolt":
            dyaw = fyaw
            d_held = BOLTS[_bolt_size(part)][2] if part.get("size") else (0.016 if L < 0.073 else (0.024 if L < 0.102 else 0.030))
            release = float(np.clip((d_held + 0.022 + 0.018) / 0.153, 0.3, 0.5))
        else:
            dyaw = fyaw + math.pi / 2
            release = OPEN
        dyaw = cur + ((dyaw - cur + math.pi / 2) % math.pi - math.pi / 2)
        Rd = _down(dyaw)
        carry = 0.42 if pose == "standing" else 0.32   # held part clears the 115 mm block on the way to the tray
        drop = 0.20 if pose == "standing" else TRAY_DROP
        look_p, look_R = arm.tip(LOOK_Q)
        wps = [  # (position, rotation, gripper, speed, hold steps)
            (np.r_[xy, HOVER], Rg, OPEN, MAX_D, 0),
            (np.r_[xy, grasp_z + 0.05], Rg, OPEN, MAX_D, 0),
            (np.r_[xy, grasp_z], Rg, OPEN, SLOW_D, 2),
            (np.r_[xy, grasp_z], Rg, CLOSED, SLOW_D, 14),
            (np.r_[xy, carry], Rg, CLOSED, SLOW_D * 1.5, 0),
            (np.r_[tray, carry], Rd, CLOSED, MAX_D, 0),
            (np.r_[tray, drop], Rd, CLOSED, SLOW_D * 1.5, 2),
            (np.r_[tray, drop], Rd, release, SLOW_D, 14),
            (np.r_[tray, max(drop + 0.11, 0.26)], Rd, OPEN, MAX_D, 0),   # fingers clear of the block before opening wide
            (np.r_[tray, carry], Rd, OPEN, MAX_D, 0),
            (look_p, look_R, OPEN, MAX_D, 0),
        ]
        return self._execute(wps, info)

    def _execute(self, wps, info):
        arm = self.arm
        q, qs, grips = LOOK_Q.copy(), [], []
        g = OPEN
        pos0, R0 = arm.tip(q)
        closed_at, check = None, None
        self.checks = []
        self.release_ref = info.get("release_ref")     # the gripper reading the staged opening was planned for
        for pos, R, grip, speed, hold in wps:
            seg, ok = self._cartesian(q, pos0, R0, pos, R, speed)
            if not ok:
                info["ik_fail"] = pos.round(3).tolist()
                return None, info
            qs += seg; grips += [g] * len(seg)
            q = seg[-1] if seg else q
            if g == CLOSED and closed_at is not None and check is None and pos[2] > closed_at + 0.03 \
                    and info.get("mode") != "knock":
                # just lifted the part: stop here, look at the fingers, and abort if they came up empty
                qs += [q] * 3; grips += [CLOSED] * 3
                check = (len(qs) - 1, q.copy(), pos.copy())
            if isinstance(grip, (tuple, list)):       # a staged opening: one step per value, standing at this waypoint
                qs += [q] * len(grip); grips += [float(v) for v in grip]
                grip = float(grip[-1])
            if grip == CLOSED and g != CLOSED:
                closed_at = pos[2]
            g = grip
            qs += [q] * hold; grips += [g] * hold
            pos0, R0 = pos, R
        # finish exactly on the look pose and let the arm settle, ready to look again
        tail = _interp(q, LOOK_Q, MAX_D) if np.abs(q - LOOK_Q).max() > 1e-9 else []
        qs += tail + [LOOK_Q] * 4; grips += [OPEN] * (len(tail) + 4)
        worst = min(arm.safety_margin(qq) for qq in qs[::2] + [qs[-1]])
        info["margin"] = round(float(worst), 3)
        if worst < 0.025:
            info["unsafe"] = True   # would leave the real arm's safety box or joint ranges: don't run it
            return None, info
        acts = self._to_actions(LOOK_Q, qs, grips, [check[0]] if check else [])
        if check:
            idx = self.marks_out[0]
            qc, pc = check[1], check[2]
            look_p, look_R = arm.tip(LOOK_Q)
            up = np.r_[pc[:2], max(pc[2], HOVER)]
            seg1, ok1 = self._cartesian(qc, pc, arm.tip(qc)[1], up, look_R, MAX_D)
            qa = seg1[-1] if (ok1 and seg1) else qc
            seg2, ok2 = self._cartesian(qa, up, look_R, look_p, look_R, MAX_D)
            if ok1 and ok2:
                qab = [qc] * 4 + seg1 + seg2
                qe = qab[-1]
                qab += (_interp(qe, LOOK_Q, MAX_D) if np.abs(qe - LOOK_Q).max() > 1e-9 else []) + [LOOK_Q] * 4
                if min(arm.safety_margin(qq) for qq in qab[::2]) >= 0.025:
                    self.checks = [(idx, self._to_actions(qc, qab, [OPEN] * len(qab)))]
            info["check"] = idx if self.checks else "none"
        return acts, info


SYNONYMS = [("compartment", "tray"), ("bin", "tray"), ("container", "tray"), ("box", "tray"),
            ("recess", "pocket"), ("socket", "pocket"), ("hexagonal", "hex"), ("bore", "hole"), ("opening", "hole"),
            ("screw", "bolt"), ("ring", "washer")]


def _normalise(text):
    return _normalise_text(text)       # the synonyms now live with the parser (parse.py)


PAD_X_HALF = 0.014       # half width of a finger pad across the opening direction
STAND_TILTS = (math.radians(45.0), math.radians(30.0))
LEAN_TRIES = 2
LEAN_FACE_X = 0.125      # the block face bolts lean on, fixture frame
LEAN_GRIP_OUT = 0.031    # TCP this far out from the face: the finger links (24 mm half width) clear the block
# A leaning M16x50 as the engine spawns it (tabletop.lean_pose, measured after it settles): 31-35 deg from
# vertical, its centre 23 mm out from the face and 31.5 mm up. The fixture pose estimate puts the face
# about 5 mm too far out on these scenes, so in the estimated frame the centre is 18 mm out.
LEAN_THETA = math.radians(33.5)
LEAN_AXIS_OUT = 0.018
LEAN_CENTRE_Z = 0.0315
LEAN_PULL = 0.085        # how far from the face the bolt is laid down
# A leaning M24 / M30 (60 look scenes with truth): 30-36 deg from vertical, tip on the face just under the
# block top, head centre on the table 56 / 73 mm out from the face (true frame; the estimated frame reads
# 4 mm less). From above it is a blob 28-44 x 13-38 mm (M24) or 49-72 x 29-54 mm (M30) whose extent out
# from the face starts at 32-61 mm and ends at 62-73 mm (M24) or 75-98 mm (M30), centred on the head along
# the face within 5 mm (M24) and 4 mm to one side (M30).
LEAN_HEAD_OUT = {"m16": LEAN_GRIP_OUT, "m24": 0.052, "m30": 0.069}
LEAN_LYING_KEY = {"m16": 0.060 * 0.018, "m24": 0.083 * 0.033, "m30": 0.118 * 0.033}   # size keys once lying
LEAN_BIG_TRIES = 3
LEAN_SOLID = 0.90        # what shows of a leaning bolt is the underside of its head: a solid, convex blob
LEAN_TILT = math.radians(25.0)
COMPARE_WORDS = ("smaller", "smallest", "shorter", "shortest", "thinner", "little", "larger", "largest", "longer",
                 "longest", "bigger", "biggest", "nearer", "nearest", "closer", "closest", "farther", "further",
                 "farthest", "furthest", "two bolts", "both bolts", "other bolt")


def _mark_big_leaner(p, fxy, Rf, cp, cR, fovy):
    """Mark a blob as an M24 or M30 bolt leaning on the block's lean face (see LEAN_HEAD_OUT), from where
    its outline lies in the fixture frame. A flat nut or washer in the same strip shows its hole, or a
    crescent when the block hides half of it."""
    if p.get("kind") or p.get("lean") or len(p.get("uv", ())) < 12:
        return False
    if p["length"] >= 2.1 * max(p["width"], 1e-3) or not 0.026 <= p["length"] <= 0.078:
        return False                                     # a slender blob is a lying bolt
    L = (P.to_plane(cp, cR, fovy, p["uv"], 0.012)[:, :2] - fxy) @ Rf
    x0, x1, y0, y1 = L[:, 0].min(), L[:, 0].max(), L[:, 1].min(), L[:, 1].max()
    out0, out1 = x0 - LEAN_FACE_X, x1 - LEAN_FACE_X
    if not (0.024 <= out0 <= 0.062 and 0.056 <= out1 <= 0.102 and y1 - y0 <= 0.072
            and abs(0.5 * (y0 + y1)) <= FOOT_HALF[1] - 0.010):
        return False
    uv = np.asarray(p["uv"], int)
    u0, v0 = uv.min(0) - 1
    blob = np.zeros((uv[:, 1].max() - v0 + 2, uv[:, 0].max() - u0 + 2), np.uint8)
    blob[uv[:, 1] - v0, uv[:, 0] - u0] = 1
    cnts, hier = cv2.findContours(blob, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is not None and any(h[3] >= 0 for h in hier[0]):
        return False                                     # a ring: a nut or washer lying there
    hull = cv2.contourArea(cv2.convexHull(max(cnts, key=len)))
    if hull <= 0 or len(uv) < LEAN_SOLID * hull:
        return False                                     # a crescent: a ring half hidden by the block
    size = "m30" if (out1 >= 0.074 or p["length"] >= 0.047) else "m24"
    p.update(lean=True, lean_size=size, lean_y=float(0.5 * (y0 + y1)) + (0.004 if size == "m30" else 0.0),
             fix=(fxy, Rf))
    return True


def _bolts_named(low):
    """How many bolts the instruction implies are on the table: a comparison needs two."""
    return 2 if any(w in low for w in COMPARE_WORDS) else 1


# A part may arrive already labelled: kind ("bolt" | "nut" | "washer"), size ("m16" .. "m36", washers "m12" ..
# "m33") and pose ("lying" | "standing" | "leaning" for a bolt, "flat" | "on_edge" otherwise). The farm's
# oracle mode labels every part with the truth; the camera labels nothing yet, and the rules of thumb below
# decide from the outline.
NUT_AF = {"m12": 0.018, "m16": 0.024, "m20": 0.030, "m24": 0.036, "m30": 0.046, "m36": 0.055}

# The crop classifier (cropnet.py) is a second opinion on what an outline is. plan() asks it about every
# outline off the fixture and keeps its answer on the part ("cn") only where it is at least CN_SURE of the
# part; its pose is kept only where it is CN_SURE_POSE of that too. A kept answer replaces the rules of
# thumb below (kind, size, standing or lying); everywhere else, and whenever the model file is missing or
# does not load, the rules decide as before. CN_KINDS: the kinds it may name. Bolts only: on the farm
# (57 cells, seeds 0-7 and fresh seeds 30-37) bolt labels alone give the whole gain (674 -> 689 and 647 -> 662
# of 912) and leave both public tasks without a lost episode; with nut and washer labels as well the totals
# are the same (690, 660) and a public episode is lost on the fresh seeds, where a rightly read flat nut skips
# the knock the rules' misreading gave it and the leaning bolt is then not found.
CN_SURE = 0.90
CN_SURE_POSE = 0.90
CN_KINDS = ("bolt",)
# The skills choose their target among "the bolts" and "the rest" as the rules split them, and are tuned to
# that split: a standing bolt's head piece reads as a nut and is passed over, a half-hidden decoy bolt reads
# as no bolt and the search for a leaning one goes on. So the classifier refines inside the rules' split
# (which bolt, standing or lying; nut or washer and its size) and does not move an outline across it.
CN_BOLT_AGREE = True
# 416 stand-in-tray episodes with truth (classifier session, 29 Nov 12:02): of 40 exact zeros, 16 are a goal
# bolt in plain sight that the rules call no bolt while the classifier names it rightly at 0.92 to 0.96, and 15
# are a goal bolt leaning on the block that is never searched for because the decoy bolt is in sight. All 31
# end every look with the size refusal. Only then are these two gates opened (see Planner.plan).
RELAX_REFUSAL = True
# One crossing of that split: when every goal of the instruction is a bolt standing in the tray, an outline the
# rules call no bolt is taken as a bolt where the classifier says "bolt, standing" with CN_SURE for the part and
# CN_SURE_POSE for the pose. A bolt on its head is a short stub from above and the rules read it as a nut or as
# nothing: on 416 fresh stand-in-tray episodes that was 16 of the 40 that scored nothing (12 a standing M16
# beside an M24 decoy, refused at every look as "looks m24"), with the classifier right at 0.92 to 0.96 in all.
CN_STAND_CROSS = True


def _cn(p):
    """The crop classifier's label for this outline where it is sure, else None. A part labelled by the
    part list itself (oracle) or marked as leaning on the block keeps that."""
    c = p.get("cn")
    return c if c and not p.get("kind") and not p.get("lean") else None


def _cn_pose(p):
    """"lying" or "standing" where the classifier is sure this is a bolt in that pose, else None."""
    c = _cn(p)
    return c["pose"] if c is not None and c["kind"] == "bolt" and c.get("pose") in ("lying", "standing") else None


def _is_bolt(p):
    if p.get("lean"):
        return True
    if p.get("kind"):
        return p["kind"] == "bolt"
    if (c := _cn(p)) is not None:
        return c["kind"] == "bolt"
    return p["length"] >= 2.1 * max(p["width"], 1e-3) or p["length"] >= 0.075


def _is_kind(p, kind):
    """Is this part of the named kind? Without a label only bolt / not-bolt can be told apart."""
    if p.get("kind") and not p.get("lean"):
        return p["kind"] == kind
    if (c := _cn(p)) is not None:
        return c["kind"] == kind
    return _is_bolt(p) if kind == "bolt" else not _is_bolt(p)


def _bolt_size(p):
    if p.get("lean"):
        return p.get("lean_size", "m16")
    if p.get("size") in BOLTS:
        return p["size"]
    if (c := _cn(p)) is not None and c["kind"] == "bolt":
        return c["size"]
    if p.get("stands"):
        return p["stands"]
    L = p["length"]
    return "m16" if L < 0.073 else ("m24" if L < 0.102 else "m30")


def _nut_af(p):
    """Across-flats estimate from the outline's mean radius (calibrated on flat M30 nuts)."""
    if p.get("kind") == "nut" and p.get("size") in NUT_AF:
        return NUT_AF[p["size"]]
    return 1.99 * p.get("mean_r", 0.0) if p.get("mean_r") else min(p["length"], p["width"])


def _is_flat_nut(p):
    """A nut lying flat: square-ish outline with clear hexagon corners and a pocket-nut size.
    Hexness >= 0.024 rejects washers (<0.01) and edge-standing nuts seen in dim light (0.017-0.022),
    which look almost square from above and used to be sized as small flat nuts."""
    if p.get("kind"):
        return p["kind"] == "nut" and p.get("pose", "flat") == "flat" and p.get("size") in POCKETS
    if (c := _cn(p)) is not None:
        if c["kind"] != "nut":
            return False
        if c.get("pose") in ("flat", "on_edge"):
            return c["pose"] == "flat" and c["size"] in POCKETS
    if _is_bolt(p) or p["length"] > 1.25 * max(p["width"], 1e-3):
        return False
    af = _nut_af(p)
    h = p.get("hexness", 0.0)
    if _is_big_edge_nut(p):
        return False
    # Measured on 640 look images (tools/partstats.py). Hexness under 0.024: M24 nut 21%, M30 9%, M36 10% of
    # looks. The washers that share their size: M33 (AF 56-57) never over 0.012; M20 (AF 33.0-34.5) over
    # 0.0165 in 1%, and the M24 nut starts at AF 33.9 (5% under 34.7). Nothing round lives at AF 43.5-50
    # but the M30 nut.
    weak = (af >= 0.0435 and h >= 0.0155) or (0.0344 <= af < 0.0435 and h >= 0.017)
    return 0.0325 <= af <= 0.060 and (h >= 0.024 or weak)


def _is_edge_nut(p):
    """A nut standing on one flat: a short, fat rectangle from above, or in dim light a small
    square-ish blob with weak hexagon corners (not a washer ring, which has almost none)."""
    if p.get("kind"):
        return p["kind"] == "nut" and p.get("pose") == "on_edge"
    if (c := _cn(p)) is not None:
        if c["kind"] != "nut":
            return False
        if c.get("pose") in ("flat", "on_edge"):
            return c["pose"] == "on_edge"
    if _is_bolt(p):
        return False
    rect = 0.036 < p["length"] < 0.062 and 0.018 < p["width"] < 0.036 and p["length"] > 1.3 * p["width"]
    return rect or _is_big_edge_nut(p) or _is_dim_nut(p)


def _is_big_edge_nut(p):
    """The M36 nut on one flat: 50-70 by 33-46 mm from above with strong corners (15 of its 24 looks in the
    data; 4 of 34 M30 edge nuts, no washer, no flat nut). Under 50 mm long it cannot be told from a flat
    M24 nut seen from a low angle (43-48 by 36-39 mm at the far side of the table)."""
    if p.get("kind") or _is_bolt(p):
        return False
    return 0.050 <= p["length"] <= 0.070 and 0.033 <= p["width"] <= 0.046 \
        and p["length"] >= 1.15 * p["width"] and p.get("hexness", 0.0) >= 0.030


def _is_dim_nut(p):
    """A small square-ish blob with weak corners. In the look data this is a washer or a small flat nut far
    more often than a nut on its edge (80 against 5), so it counts as a nut only when no other nut is seen."""
    if p.get("kind") or _cn(p) is not None or _is_bolt(p) or _is_flat_nut(p):
        return False
    return 0.024 < p["length"] < 0.045 and 0.012 <= p.get("hexness", 0.0) < 0.024 \
        and p["length"] <= 1.3 * p["width"]


def _edge_af(p):
    """Across-flats guess for a nut on its edge: it shows corner to corner along, and its thickness (about
    0.55 AF, plus the side face the camera sees) across."""
    return max(p["length"] / 1.08, 1.4 * p["width"])


COUNTERS = ("nut_tries", "hole_tries", "hole_knocks", "washer_tries", "stand_tries", "lean_tries", "stand_flip", "lay_tries")
TRAY_TRIES = 4           # per tray clause, when another clause is still waiting
STAYED = 0.020           # a part within this of where it lay at the last pick has not been moved (m)
SPECK = 0.00015          # outline area (m2) under which an unlabelled blob is not a part (an M12 nut is 0.0003)
PLACE_MODES = ("tray", "nut_pocket", "bolt_hole", "lean_hole", "washer_hole", "bolt_standing_tray", "washer_on_bolt")
KIT_SIZES = {"bolt": ("m16", "m24", "m30"), "nut": ("m12", "m16", "m20", "m24", "m30", "m36"),
             "washer": ("m12", "m16", "m20", "m33")}
WASHER_OD = {"m12": 0.024, "m16": 0.030, "m20": 0.037, "m33": 0.060}


def _keyword_clauses(low):
    """Fallback when no part-seat pair can be read: one clause per seat word, as the first versions did."""
    out = []
    kinds = [k for k in ("bolt", "nut", "washer") if k in low]
    for seat in sorted((s for s in ("tray", "pocket", "hole") if s in low), key=low.find):
        kind = {"pocket": "nut", "hole": "bolt"}.get(seat) or (kinds[0] if kinds else None)
        out.append({"kind": kind, "seat": seat, "rank": None, "size": None, "near": None, "all": False, "other": False,
                    "standing": False, "over": False, "ref": []})
    return out


def _guess_kind(p):
    """bolt, nut or washer from the label if the part has one, else from the outline; None when unsure."""
    if p.get("lean"):
        return "bolt"
    if p.get("kind"):
        return p["kind"]
    if (c := _cn(p)) is not None:
        return c["kind"]
    if _is_bolt(p):
        return "bolt"
    if _is_flat_nut(p) or (_is_edge_nut(p) and not _is_dim_nut(p)):
        return "nut"
    if p["length"] <= 1.25 * max(p["width"], 1e-3):      # round from above: hexagon corners tell nut from washer
        h = p.get("hexness", 0.0)
        return "nut" if h >= 0.019 else ("washer" if h <= 0.016 else None)
    return None


def _size_key(p, c):
    """A number that orders parts of one kind by size (only compared within a kind and a skill)."""
    if p.get("kind") and p.get("size") and not p.get("lean"):
        return float(p["size"][1:])
    if p.get("lean"):                      # a leaning bolt: what it will measure once it lies on the table
        return LEAN_LYING_KEY[p.get("lean_size", "m16")]
    if (cn := _cn(p)) is not None and cn["kind"] == "bolt":
        # a bolt the crop classifier is sure of: ranked by its true size whatever its pose and however much
        # of it shows ("the shorter bolt" of a standing M24 and a lying M16), on the same scale as the rest
        return LEAN_LYING_KEY[cn["size"]]
    if p.get("stands"):                    # a bolt on its head: likewise (from above it looks short)
        return LEAN_LYING_KEY[p["stands"]]
    if c.get("skill") == "nut_pocket":
        return _nut_af(p) if _is_flat_nut(p) else _edge_af(p)
    return p["length"] * max(p["width"], 0.005)


def _same_part(key, p, mem, c):
    """Could this be the part an earlier pick took (mem = its size key and label)? Kit sizes are far enough
    apart that a neighbour of the same kind never passes."""
    key0, size0 = mem
    if size0 is not None and p.get("kind") and p.get("size") and not p.get("lean"):
        return p["size"] == size0
    lo, hi = (0.87, 1.15) if c.get("skill") == "nut_pocket" else ((0.6, 1.5) if _is_bolt(p) else (0.72, 1.4))
    return lo <= key / max(key0, 1e-9) <= hi


# What _nut_af reads for a flat nut of each size (median over the look data): calibrated on the M30, it reads
# the small ones 2 to 3 mm low, enough to call half the M16 nuts M12.
NUT_AF_READ = {"m12": 0.0159, "m16": 0.0211, "m20": 0.0284, "m24": 0.0351, "m30": 0.0457, "m36": 0.0556}


def _surely(p, kind):
    """Is this flat part surely a washer / surely a nut? Only parts of 26 mm and more can be told: washers
    from M16 up have no hexagon corners (hexness under 0.010 in 74%, never over 0.024), nuts from M20 up
    always have (over 0.0155). Smaller ones read alike."""
    if p.get("kind"):
        return p["kind"] == kind
    if (c := _cn(p)) is not None:
        return c["kind"] == kind
    if _is_bolt(p) or max(p["length"], p["width"]) < 0.026:
        return False
    h = p.get("hexness", 0.0)
    return h < 0.010 if kind == "washer" else h >= 0.024


def _size_class(p, kind):
    """The kit size a part looks like: its label, else from the outline."""
    if p.get("kind") == kind and p.get("size") and not p.get("lean"):
        return p["size"]
    if (c := _cn(p)) is not None and c["kind"] == kind:
        return c["size"]
    if kind == "bolt":
        return _bolt_size(p)
    if kind == "nut":
        if _is_edge_nut(p) and not _is_flat_nut(p):
            af = _edge_af(p)
            return min(NUT_AF, key=lambda s: abs(NUT_AF[s] - af))
        af = _nut_af(p)
        return min(NUT_AF_READ, key=lambda s: abs(NUT_AF_READ[s] - af))
    od = max(p["length"], p["width"])
    return min(WASHER_OD, key=lambda s: abs(WASHER_OD[s] - od))


def _select(parts, want, low, tray):
    """Pick the part the instruction names: its kind, then size or position words."""
    cands = [p for p in parts if _is_kind(p, want)] or parts
    size = lambda p: p["length"] * max(p["width"], 0.005)
    # only size/position words attached to this part's noun count ("the smaller bolt", "the nut nearer the tray")
    m = re.search(r"((?:\w+\s+){0,4})" + want + r"s?\b((?:\s+\w+){0,4})", low)
    low = (m.group(1) + " " + want + " " + m.group(2)) if m else ""
    if any(w in low for w in ("nearer the tray", "closer to the tray", "nearest the tray", "closest to the tray")):
        return min(cands, key=lambda p: np.linalg.norm(p["xy"] - tray))
    if any(w in low for w in ("farther from the tray", "further from the tray", "farthest", "furthest")):
        return max(cands, key=lambda p: np.linalg.norm(p["xy"] - tray))
    if any(w in low for w in ("smaller", "smallest", "shorter", "shortest", "thinner", "little")):
        big = [p for p in cands if size(p) > 0.0004] or cands   # ignore specks
        return min(big, key=size)
    return max(cands, key=size)


def _near_yaw(target, cur, period):
    return cur + ((target - cur + period / 2) % period - period / 2)


# Letting go over a seat. The scorer starts its 6-step hold as soon as the part is free of the fingers, at rest
# and inside the pass tolerance, and Q is the lowest sample of that hold. A part let go a few millimetres up is
# measured while it is still coming down (a washer sinks about 1.4 mm per step: 30 of 32 washers over a hole
# were limited by height, mean Q 0.39), and fingers thrown open push it sideways. So the part is brought to
# rest on its seat and the fingers are opened in stages: it stays between the pads until it lies there.
# Gripper reading (= command, 0 shut .. 1 open) with a part of this width (m) between the pads, measured; with
# no part the pads open 1 mm per 0.0066 of command (command steps held 12 control steps each).
GRIP_READ = ((0.016, 0.144), (0.030, 0.240), (0.036, 0.289), (0.046, 0.357), (0.055, 0.418), (0.060, 0.444))
GRIP_PER_M = 6.6
# The fingers give: the pads stay on a held part until the command is this far past the held reading (a washer
# resting on the block let go between readings 0.513 and 0.519, held at 0.444).
GRIP_SLACK = 0.072
GRIP_TRIM_MAX = 0.03     # a grasp reading further than this from the planned one is not used to shift the opening
STAGED_FIRST, STAGED_LAST = 0.001, 0.006     # opening past the part's width: first, and at the end of the ramp (m)
STAGED_WAIT, STAGED_RAMP = 3, 4              # steps at the first opening (one to get there, two waiting), steps of the ramp


def _grip_read(width):
    """The gripper reading with a part of this width held."""
    w, r = zip(*GRIP_READ)
    return float(np.interp(width, w, r) + GRIP_PER_M * (max(width - w[-1], 0.0) + min(width - w[0], 0.0)))


def _staged_open(width, settle=0):
    """(gripper commands, one per step, that let a part of this width go gently; the held reading they assume):
    shut while the arm settles, the pads 1 mm off the part for 2 steps, a ramp to 6 mm over 4 steps, 2 more
    steps there. The grip loosens before the pads leave, so a part held a little high slides down onto its seat."""
    r = _grip_read(width)
    first, last = r + GRIP_SLACK + GRIP_PER_M * STAGED_FIRST, r + GRIP_SLACK + GRIP_PER_M * STAGED_LAST
    return ([CLOSED] * settle + [first] * STAGED_WAIT + [first + (last - first) * i / STAGED_RAMP for i in range(1, STAGED_RAMP + 1)]
            + [last] * 2), r


def _staged_close(width, ramp=None):
    """Gripper commands, one per step, to close on a flat part without knocking it: quickly to CLOSE_PRE past
    its width, then about 3 mm per step until the pads press, then shut. Fingers thrown shut from fully open
    hit a washer hard enough to lift it 5 mm and leave it tilted 5 to 10 degrees in the hand."""
    r = _grip_read(width)
    a, b = r + GRIP_PER_M * CLOSE_PRE, r - GRIP_PER_M * 0.002
    ramp = ramp or CLOSE_RAMP
    return [a] * CLOSE_WAIT + [a + (b - a) * i / ramp for i in range(1, ramp + 1)] + [CLOSED]


CLOSE_PRE, CLOSE_WAIT, CLOSE_RAMP = 0.027, 4, 10
# How far below the TCP the pad tips are, by the gap between the pads (m; measured, no part): they swing lower
# as the fingers close. A held part's gap is its width less 2.5 mm of give.
PAD_TIPS = ((0.0019, 0.1381), (0.0108, 0.1379), (0.0172, 0.1376), (0.0249, 0.1372), (0.0356, 0.1363), (0.0450, 0.1353),
            (0.0490, 0.1348), (0.0575, 0.1336), (0.0726, 0.1309), (0.1013, 0.1238), (0.1273, 0.1144))


# A part closed on sits between the pads, and that point is not the TCP: 0.7 mm along the finger axis (the same
# in every grasp, sd 0.01 mm) and about 0.4 mm back along the other (48 nuts and washers with truth: a part is
# (-0.4, +0.7) mm from the TCP in the tool's x, y, and lands (-0.5, +0.6) mm off its seat). The placement aims
# that point at the seat, not the TCP. Only for the last part of a task: on every part it cost 6 completions in
# 960 two-goal episodes, all in the step after it (a bolt put in next to a nut seated 0.6 mm elsewhere).
PAD_CENTRE = np.array([-0.0005, 0.0006])
PAD_CENTRE_ALWAYS = False


def _held_at(R, xy):
    """Where the TCP goes (xy) so that a part held with tool rotation R is centred on xy."""
    return np.asarray(xy, float) - R[:2, :2] @ PAD_CENTRE


def _pad_tip(width):
    """Pad tips below the TCP with a part of this width between the pads."""
    g, t = zip(*PAD_TIPS)
    return float(np.interp(width - 0.0025, g, t))


# A nut into its pocket. Held by its lower half and let go above the pocket mouth it falls 10 to 15 mm and comes
# to rest where the fall leaves it (24 nuts with truth: 1.17 mm off the pocket centre in the hand, 1.55 mm at
# rest; Q 0.71), and the pads, which reach as low as the nut's underside, press on the block top to get there
# (150 to 209 N at the TCP with an M24 nut). Held by its upper half, the nut goes down into the pocket until it
# is just off the floor and is let go in stages: it rests where the arm put it and the pads stay off the block.
NUT_STAGED = True        # False: the old release (pads at the nut's underside, dropped from the pocket mouth)
POCKET_DEPTH = {"m24": 0.010, "m30": 0.013, "m36": 0.015}
NUT_GRIP_CLEAR = 0.0015  # pad tips this far above the block top when the nut stands on the pocket floor (m)
NUT_REST = 0.0005        # the nut's lower face above the pocket floor when it is let go (m)
NUT_SETTLE = 8           # steps the arm stands in the pocket before the fingers start to open


def _plan_nut_pocket(self, parts, fxy, fyaw, Rf, info, target=None):
    """Pick the nut (the biggest roundish part) and drop it into the hex pocket that matches its size."""
    arm = self.arm
    self.nut_tries = getattr(self, "nut_tries", 0) + 1
    if self.nut_tries > 3:
        info["skip"] = "nut: out of tries"
        return None, info
    if target is not None:           # plan() chose the nut its clause names: tip it over first if it stands
        if not _is_flat_nut(target):
            info["skip"] = "nut on its edge"
            return _plan_topple(self, target, fxy, info)
        nut = target
    else:
        round_parts = [p for p in parts if _is_flat_nut(p)]
        if not round_parts:
            edge = [p for p in parts if _is_edge_nut(p)]
            if edge:
                info["skip"] = "nut on its edge"
                return _plan_topple(self, max(edge, key=lambda p: p["length"]), fxy, info)
            info["skip"] = "no nut"
            return None, info
        low = info.get("instruction", "")
        nut = _select(round_parts, "nut", low, fxy)
    af = _nut_af(nut)
    size = "m24" if af < 0.041 else ("m30" if af < 0.0505 else "m36")
    exact = nut.get("xy_true") is not None                   # the farm's oracle: positions are true already
    sxy, sR = (fxy, Rf) if exact else self._seat(fxy, Rf)
    pocket = sxy + sR @ POCKETS[size][0]
    info.update(mode="nut_pocket", nut=(nut["xy"].round(3).tolist(), round(af, 3)), size=size,
                pocket=pocket.round(3).tolist())
    _, Rl = arm.tip(LOOK_Q)
    cur = math.atan2(Rl[1, 1], Rl[0, 1])
    # close the pads on two opposite flats: finger-open axis along a flat normal (corner + 30 deg)
    if nut.get("hex_corner") is not None:
        gyaw = _near_yaw(nut["hex_corner"] + math.pi / 6, cur, math.pi / 3)
    else:
        ax = nut["axis"]
        gyaw = _near_yaw(math.atan2(ax[1], ax[0]) + math.pi / 2, cur, math.pi)
    # pocket flats face the fixture's +-y: finger-open axis along fixture y, nearest of the 60 deg options
    syaw = fyaw if exact or NUT_STAGED is False else math.atan2(sR[1, 0], sR[0, 0])
    pyaw = _near_yaw(syaw + math.pi / 2, gyaw, math.pi / 3)
    grasp_z = 0.134   # pads close just above the table instead of pressing into it
    release_z = BLOCK_TOP + 0.0075 + (0.0015 + PAD_C + PAD_HALF)  # nut just above the pocket mouth, finger links off the block
    xy = _centre(nut) if exact else _nut_centre(self, nut, size)
    Rg, Rp = _down(gyaw), _down(pyaw)
    look_p, look_R = arm.tip(LOOK_Q)
    if NUT_STAGED:
        width = NUT_AF[size]
        grasp_z = _pad_tip(width) + POCKET_DEPTH[size] + NUT_GRIP_CLEAR      # the pads take the nut's upper half
        rest_z = BLOCK_TOP - POCKET_DEPTH[size] + NUT_REST + grasp_z
        stages, info["release_ref"] = _staged_open(width, settle=NUT_SETTLE)
        if not exact and (info.get("last") or PAD_CENTRE_ALWAYS):
            pocket = _held_at(Rp, pocket)
        wps = [
            (np.r_[xy, HOVER], Rg, OPEN, MAX_D, 0),
            (np.r_[xy, grasp_z + 0.05], Rg, OPEN, MAX_D, 0),
            (np.r_[xy, grasp_z], Rg, OPEN, SLOW_D, 4),
            (np.r_[xy, grasp_z], Rg, _staged_close(width), SLOW_D, 6),
            (np.r_[xy, release_z + 0.08], Rg, CLOSED, SLOW_D * 1.5, 0),
            (np.r_[pocket, release_z + 0.08], Rp, CLOSED, MAX_D, 0),
            (np.r_[pocket, rest_z + 0.022], Rp, CLOSED, SLOW_D, 0),
            (np.r_[pocket, rest_z], Rp, stages, SLOW_D * 0.25, 0),               # down into the pocket
            (np.r_[pocket, rest_z + 0.01], Rp, stages[-1], SLOW_D * 0.2, 0),     # straight up, slowly at first
            (np.r_[pocket, release_z + 0.08], Rp, OPEN, MAX_D, 0),
            (look_p, look_R, OPEN, MAX_D, 0),
        ]
        return self._execute(wps, info)
    wps = [
        (np.r_[xy, HOVER], Rg, OPEN, MAX_D, 0),
        (np.r_[xy, grasp_z + 0.05], Rg, OPEN, MAX_D, 0),
        (np.r_[xy, grasp_z], Rg, OPEN, SLOW_D, 2),
        (np.r_[xy, grasp_z], Rg, CLOSED, SLOW_D, 16),
        (np.r_[xy, release_z + 0.08], Rg, CLOSED, SLOW_D * 1.5, 0),
        (np.r_[pocket, release_z + 0.08], Rp, CLOSED, MAX_D, 0),
        (np.r_[pocket, release_z], Rp, CLOSED, SLOW_D, 6),
        (np.r_[pocket, release_z], Rp, OPEN, SLOW_D, 14),
        (np.r_[pocket, release_z + 0.08], Rp, OPEN, MAX_D, 0),
        (look_p, look_R, OPEN, MAX_D, 0),
    ]
    return self._execute(wps, info)


Planner._plan_nut_pocket = _plan_nut_pocket


def _head_end(arm, part, z):
    """Head and tip ends of a lying bolt blob (the head end is the wider quarter), less the blob bias."""
    if part.get("head_true") is not None:
        return np.asarray(part["head_true"], float).copy(), np.asarray(part["tip_true"], float).copy()
    cp, cR = arm.camera(LOOK_Q)
    Pw = P.to_plane(cp, cR, arm.cam_fovy, part["uv"], z)[:, :2]
    c = Pw.mean(0)
    w, V = np.linalg.eigh(np.cov((Pw - c).T))
    ax, perp = V[:, 1], V[:, 0]
    pr, pe = (Pw - c) @ ax, (Pw - c) @ perp
    lo, hi = pr.min(), pr.max()
    L = hi - lo
    def width(mask):
        q = pe[mask]
        return np.percentile(q, 95) - np.percentile(q, 5) if mask.sum() > 3 else 0.0
    wl, wh = width(pr < lo + 0.25 * L), width(pr > hi - 0.25 * L)
    head, tip = (c + ax * hi, c + ax * lo) if wh > wl else (c + ax * lo, c + ax * hi)
    return head - FLAT_BIAS, tip - FLAT_BIAS


LAY_TRIES = 2
LAY_TILTS = (60.0, 45.0)            # degrees the upright bolt is tipped before it is let go


def _over_block(xy, fxy, Rf, pad):
    """Is a table point inside the fixture's footprint grown by `pad`?"""
    loc = Rf.T @ (np.asarray(xy, float)[:2] - fxy)
    return bool(abs(loc[0]) < FOOT_HALF[0] + pad and abs(loc[1]) < FOOT_HALF[1] + pad)


def _pre_open(c, yv, d, fxy, Rf):
    """Gripper opening for a straight-down approach at c with the fingers along yv: fully open, unless an
    open finger (85 mm out) would come down on the block; then just wider than the shank. None when even
    that does not fit. (A finger that lands on the block stops the arm short, and the jammed pads read as
    a part in the hand.)"""
    yv = np.asarray(yv, float)[:2]
    if not any(_over_block(c + sg * 0.085 * yv, fxy, Rf, 0.025) for sg in (1.0, -1.0)):
        return OPEN
    if any(_over_block(c + sg * (d / 2 + 0.030) * yv, fxy, Rf, 0.008) for sg in (1.0, -1.0)):
        return None
    return float(np.clip((d + 0.030) / 0.153, 0.3, 1.0))


def _plan_laydown(self, part, parts, fxy, Rf, info):
    """Lay a bolt that stands on its head on its side: grip the shank straight down just above the head,
    lift 5 cm, carry it upright 9 cm away from the fixture (6 or 12 cm, or up to 90 degrees off that line,
    when another part or the edge of the work area is in the way), tip it there so the head stays low and
    the tip goes on in the carry direction, let go with its lowest point 12 mm over the table, rise and look.
    The fingers close across the carry direction, and beside the block they come down only just wider than
    the shank."""
    arm = self.arm
    self.lay_tries = getattr(self, "lay_tries", 0) + 1
    near = [p for p in parts if p is not part and not p.get("kind") and not p.get("lean") and len(p.get("uv", ())) >= 12
            and max(p["length"], p["width"]) < 0.07 and np.linalg.norm(p["xy"] - part["xy"]) < 0.13]
    size, foot, gap = min((_standing_axis(arm, g, sizes=("m24", "m30")) for g in [[part]] + [[part, p] for p in near]),
                          key=lambda r: r[2])
    length, head_h, d, _ = BOLTS[size]
    depth = 0.138 - (0.024 / 0.067) * (d / 2)        # TCP to the pad tips when closed on this shank
    gz = head_h + 0.006 + depth                      # pad tips 6 mm above the head
    n = foot - fxy
    n = n / max(float(np.linalg.norm(n)), 1e-9)
    others = [p for p in parts if p is not part and not p.get("lean") and np.linalg.norm(p["xy"] - foot) > 0.05]
    room = lambda c: min([float(np.linalg.norm(p["xy"] - c)) - 0.5 * p["length"] for p in others] or [1.0])
    inside = lambda c: 0.35 <= c[0] <= 0.85 and -0.48 <= c[1] <= 0.35 and float(np.linalg.norm(c - fxy)) > 0.22
    # The tool leans the way the tip falls, so the wrist ends about 20 cm further on in the carry direction:
    # that point must stay well inside the arm's safety box, and the bolt must not fall onto the block.
    # Directions: straight away from the fixture first, then round to either side.
    wrist_in = lambda w: 0.30 <= w[0] <= 0.88 and -0.52 <= w[1] <= 0.38
    spots = []
    for dd in (0.09, 0.06, 0.12):
        for deg in (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 120.0, -120.0, 150.0, -150.0, 180.0):
            c, s2 = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            go = np.array([c * n[0] - s2 * n[1], s2 * n[0] + c * n[1]])
            put = foot + dd * go
            if inside(put) and room(put) > 0.07 and wrist_in(put + 0.20 * go) \
                    and not any(_over_block(put + k * (length + head_h) * go, fxy, Rf, 0.04) for k in (0.5, 1.0)):
                spots.append(put)
    good = spots
    if not good:
        to = np.array([0.62, -0.28]) - foot
        good = [foot + 0.09 * to / max(float(np.linalg.norm(to)), 1e-9)]
    _, Rl = arm.tip(LOOK_Q)
    cur = math.atan2(Rl[1, 1], Rl[0, 1])
    look_p, look_R = arm.tip(LOOK_Q)
    r_head = HEAD_AF[size] / math.sqrt(3.0)
    info.update(mode="laydown", bolt=(foot.round(3).tolist(), round(part["length"], 3)), size=size, head_tip_gap=round(float(gap), 4))
    out = info
    tried = 0
    for put in good:
        go = put - foot
        go = go / max(float(np.linalg.norm(go)), 1e-9)
        t = np.array([-go[1], go[0]])
        pre = _pre_open(foot, t, d, fxy, Rf)
        if pre is None:
            continue
        tried += 1
        if tried > 3:
            break
        Rg = _down(_near_yaw(math.atan2(t[1], t[0]), cur, math.pi))
        yf = Rg[:, 1]
        K = np.array([[0, -yf[2], yf[1]], [yf[2], 0, -yf[0]], [-yf[1], yf[0], 0]])
        for deg in LAY_TILTS:
            a = math.radians(deg)
            Rt = (np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K) @ Rg
            if Rt[:2, 2] @ go > 0:                   # the pads (and the head) must swing back, the tip on
                Rt = (np.eye(3) - math.sin(a) * K + (1 - math.cos(a)) * K @ K) @ Rg
            appr = Rt[:, 2]
            low = (head_h + 0.006) * math.cos(a) + r_head * math.sin(a)      # pad tips down to the head's lowest corner
            tcp = np.r_[put - depth * appr[:2], 0.012 + low - depth * appr[2]]
            wps = ([(np.r_[foot, 0.32], Rg, pre, MAX_D, 12)] if pre != OPEN else []) + [   # narrow above the block top
                (np.r_[foot, HOVER], Rg, pre, MAX_D, 0),
                (np.r_[foot, gz + 0.05], Rg, pre, MAX_D, 0),
                (np.r_[foot, gz], Rg, pre, SLOW_D, 2),
                (np.r_[foot, gz], Rg, CLOSED, SLOW_D, 14),
                (np.r_[foot, gz + 0.05], Rg, CLOSED, SLOW_D, 0),
                (np.r_[put, gz + 0.05], Rg, CLOSED, SLOW_D * 1.5, 0),
                (tcp, Rt, CLOSED, SLOW_D, 2),
                (tcp, Rt, OPEN, SLOW_D, 10),
                (np.r_[tcp[:2], 0.25], Rg, OPEN, MAX_D, 8),
                (look_p, look_R, OPEN, MAX_D, 0),
            ]
            more = dict(info, put=put.round(3).tolist(), tilt=deg)
            if pre != OPEN:
                more["narrow"] = True
            plan, out = self._execute(wps, more)
            if plan is not None:
                self.laid = (np.array(put, float), size)
                return plan, out
    out["skip"] = "no safe way to lay the standing bolt down"
    return None, out


def _plan_bolt_hole(self, parts, fxy, fyaw, Rf, info, target=None):
    """Pick the named bolt by its shank near the head, turn it tip-down and drop it into its bore."""
    arm = self.arm
    low = info.get("instruction", "")
    if target is not None:           # plan() chose the bolt its clause names (and checked its size word)
        bolt = target
    else:
        bolts = [p for p in parts if _is_bolt(p)]
        if not bolts:
            info["skip"] = "no bolt"
            return None, info
        bolt = _select(bolts, "bolt", low, fxy + Rf @ TRAY_OFFSET)
    if bolt.get("lean") and bolt.get("lean_size", "m16") != "m16":
        return self._plan_unlean(bolt, parts, info)      # laid down first, then taken as a lying bolt
    if bolt.get("lean"):
        return self._plan_lean_hole(bolt, parts, fxy, Rf, info)
    # A big bolt on its head (M24, M30: an outline too wide for an M16) reads from above like a short lying
    # bolt of the next size down. It is laid on its side first and taken lying at the next look. One try per
    # place: an outline that is still there afterwards was no standing bolt.
    last = getattr(self, "lay_last", None)
    if not bolt.get("pose") and bolt["width"] >= 0.021 and getattr(self, "lay_tries", 0) < LAY_TRIES \
            and not (last is not None and np.linalg.norm(bolt["xy"] - last) < 0.03) and _reads_standing(bolt, arm):
        self.lay_last = np.array(bolt["xy"], float)
        plan, out = _plan_laydown(self, bolt, parts, fxy, Rf, dict(info))
        if plan is not None:
            return plan, out
    laid = getattr(self, "laid", None)
    if laid is not None and np.linalg.norm(bolt["xy"] - laid[0]) < 0.13 and _bolt_size(bolt) == "m16" \
            and not bolt.get("pose"):
        bolt["size"] = laid[1]       # just laid down here as an M24 or M30: a short outline is that bolt half seen
    L = bolt["length"]
    size = _bolt_size(bolt)
    length, head_h, d, bore_local = BOLTS[size]
    small_words = ("smaller", "smallest", "shorter", "shortest", "little")
    big_words = ("larger", "largest", "longer", "longest", "bigger", "biggest")
    ctx = re.search(r"((?:\w+\s+){0,4})bolts?\b((?:\s+\w+){0,4})", low)
    ctx = ctx.group(0) if ctx else low
    if target is None and ((any(w in ctx for w in small_words) and size != "m16")
                           or (any(w in ctx for w in big_words) and size == "m16")):
        info["skip"] = f"selected bolt looks {size}, which the instruction does not ask for"  # never seat a decoy
        return None, info
    if getattr(self, "hole_tries", 0) >= 2:
        info["skip"] = "bolt: out of tries"
        return None, info
    # A lying bolt in shadow can read up to ~30% short, so only a clearly short outline means it is
    # leaning or standing. Knock that over once (not counted as a placement try), then pick it lying.
    not_lying = (bolt["pose"] != "lying") if bolt.get("pose") else \
        ((_cn_pose(bolt) != "lying") if _cn_pose(bolt) else L < 0.62 * (length + head_h))
    if not_lying and getattr(self, "hole_knocks", 0) < 1:
        self.hole_knocks = getattr(self, "hole_knocks", 0) + 1
        info["skip"] = "bolt not lying flat"
        return self._plan_knock(bolt, info)
    self.hole_tries = getattr(self, "hole_tries", 0) + 1
    head, tip = _head_end(arm, bolt, d / 2)
    u = (tip - head) / max(np.linalg.norm(tip - head), 1e-6)       # head -> tip, on the table
    s_grip = head_h + 0.0135 + 0.004                                 # just below the head, clear of it
    grip = head + u * s_grip
    # The fitted seat frame is used for the M16 only: on the farm it raised the M16's quality in its hole
    # (0.59 -> 0.77) and lowered the M24's (0.77 -> 0.60) and the M30's (0.59 -> 0.33), whose insertion was
    # tuned on the old frame and is set by how the bolt drops, not by where the hole is taken to be.
    # A bolt that goes through a washer uses the frame the washer was laid in, whatever its size: the two
    # must meet on one axis.
    old_frame = bolt.get("head_true") is not None or (size != "m16" and not info.get("through_washer"))
    sxy, sR = (fxy, Rf) if old_frame else self._seat(fxy, Rf)
    bore = sxy + sR @ bore_local
    info.update(mode="bolt_hole", bolt=(grip.round(3).tolist(), round(L, 3)), size=size, bore=bore.round(3).tolist())
    # lying grasp: approach down, finger-open axis across the bolt, TCP x along the bolt
    _, Rl = arm.tip(LOOK_Q)
    cur = math.atan2(Rl[1, 1], Rl[0, 1])
    gyaw = _near_yaw(math.atan2(u[1], u[0]) + math.pi / 2, cur, math.pi)
    Rg = _down(gyaw)
    lat = d / 2
    depth = 0.138 - (0.024 / 0.067) * lat      # pad tips swing lower as the fingers close
    grasp_z = depth + 0.002
    a = grasp_z - d / 2                         # TCP -> bolt axis, along the approach
    head_in_x = float(Rg[:2, 0] @ (-u))         # >0: the head lies along TCP +x
    tip_below = (length + head_h) - s_grip                   # tip below the grip point once vertical
    place_z = BLOCK_TOP + 0.0135 + 0.004                      # pad lower edge just clear of the block top
    look_p, look_R = arm.tip(LOOK_Q)
    # try approach directions until one keeps the whole arm inside the safety box
    # The wrist camera sits 11 cm out on the tool's -x side. With the bolt's head along tool +x the tool is
    # turned for the insertion so that the camera hangs below it and strikes the block (farm: the M24 misses
    # with a fixture hit all had the head on that side). For the M24 the same grasp turned half a turn puts
    # the camera on top: tried first with every heading, the nearer turn only if none of those is safe.
    # (Not the M16: the turn costs about 54 steps per try and lost a public repetition in run #244. Not the
    # M30: its quality fell with the turn.)
    grasps = [(Rg, head_in_x)]
    if head_in_x > 0 and size == "m24":
        Rg2 = _down(gyaw + math.pi)
        grasps.insert(0, (Rg2, float(Rg2[:2, 0] @ (-u))))
    for Rg_k, head_k in grasps:
        for ang in (0.0, math.pi / 2, -math.pi / 2, math.pi / 4, -math.pi / 4):
            c2, s2 = math.cos(ang), math.sin(ang)
            zn = np.r_[Rf @ np.array([c2, s2]), 0.0]
            plan, out = self._bolt_hole_wps(zn, head_k, grip, Rg_k, grasp_z, a, bore, tip_below, place_z,
                                            look_p, look_R, dict(info, camera_up=bool(head_k < 0)))
            if plan is not None:
                return plan, out
    info["skip"] = "no safe approach for the bolt"
    return None, info


def _bolt_hole_wps(self, zn, head_in_x, grip, Rg, grasp_z, a, bore, tip_below, place_z, look_p, look_R, info,
                   pick=None, phi=0.0):
    """Waypoints for a bolt held across the fingers: pick (lying grasp from above unless `pick` gives the
    waypoints up to the lift), turn it tip-down and lower it into the bore. `phi` is the bolt's angle in
    the hand about the finger axis (0: along TCP x, the lying grasp)."""
    xn = np.array([0.0, 0.0, 1.0 if head_in_x > 0 else -1.0])
    yn = np.cross(zn, xn)
    Rp = np.stack([xn, yn, zn], 1)
    off = a * zn                                    # TCP -> the point of the bolt axis between the pads
    if phi:
        c, s = math.cos(phi), math.sin(phi)
        Rp = Rp @ np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        off = a * Rp[:, 2]
    tcp_xy = bore - off[:2]
    dz = -float(off[2])
    if pick is None:
        pick = [
            (np.r_[grip, HOVER], Rg, OPEN, MAX_D, 0),
            (np.r_[grip, grasp_z + 0.05], Rg, OPEN, MAX_D, 0),
            (np.r_[grip, grasp_z], Rg, OPEN, SLOW_D, 2),
            (np.r_[grip, grasp_z], Rg, CLOSED, SLOW_D, 16),
            (np.r_[grip, 0.30], Rg, CLOSED, SLOW_D * 1.5, 0),
        ]
    wps = list(pick) + [
        (np.r_[tcp_xy - 0.06 * zn[:2], place_z + tip_below + 0.06 + dz], Rp, CLOSED, SLOW_D * 1.5, 4),
        (np.r_[tcp_xy, place_z + tip_below + 0.03 + dz], Rp, CLOSED, SLOW_D, 4),
        (np.r_[tcp_xy, place_z + dz], Rp, CLOSED, SLOW_D * 0.6, 6),
        (np.r_[tcp_xy, place_z + dz], Rp, OPEN, SLOW_D, 14),
        (np.r_[tcp_xy - 0.06 * zn[:2], place_z + 0.02 + dz], Rp, OPEN, SLOW_D, 0),
        (np.r_[tcp_xy - 0.06 * zn[:2], 0.30], Rp, OPEN, MAX_D, 0),
        (look_p, look_R, OPEN, MAX_D, 0),
    ]
    return self._execute(wps, info)


def _plan_lean_hole(self, part, parts, fxy, Rf, info):
    """A small bolt leaning on the block, head on the table: take it straight from there. The tool tilts
    away from the block until its approach is square to the bolt (or 45 deg), the fingers open along the
    face and close on the shank just above the head, exactly the grasp a lying bolt gets, so the usual
    turn-and-lower into the bore follows. Second try: pull it off the block and lay it down."""
    arm = self.arm
    if getattr(self, "lean_tries", 0) >= 1:
        return self._plan_unlean(part, parts, info)
    self.lean_tries = getattr(self, "lean_tries", 0) + 1
    length, head_h, d, bore_local = BOLTS["m16"]
    n3, t3, up = np.r_[Rf[:, 0], 0.0], np.r_[Rf[:, 1], 0.0], np.array([0.0, 0.0, 1.0])
    th = LEAN_THETA
    u3 = math.cos(th) * up - math.sin(th) * n3                       # head -> tip
    centre = np.r_[part["xy"], LEAN_CENTRE_Z]
    s_grip = head_h + 0.0135 + 0.004
    pg = centre + (s_grip - 0.5 * (length + head_h)) * u3            # point of the axis between the pads
    depth = 0.138 - (0.024 / 0.067) * (d / 2)
    a = depth + 0.002 - d / 2
    bore = fxy + Rf @ bore_local
    tip_below = (length + head_h) - s_grip
    place_z = BLOCK_TOP + 0.0135 + 0.004
    look_p, look_R = arm.tip(LOOK_Q)
    _, Rl = arm.tip(LOOK_Q)
    cur = math.atan2(Rl[1, 1], Rl[0, 1])
    ysign = 1.0 if abs(_wrap(math.atan2(t3[1], t3[0]) - cur)) <= math.pi / 2 else -1.0
    info.update(mode="lean_hole", bolt=(pg.round(3).tolist(), 0.0), size="m16", bore=bore.round(3).tolist())
    for tilt in (math.pi / 2 - th, math.radians(45.0)):
        av = -math.cos(tilt) * up - math.sin(tilt) * n3              # approach: down and towards the block
        for ys in (ysign, -ysign):
            y = ys * t3
            Rg = np.stack([np.cross(y, av), y, av], 1)
            tcp = pg - a * av
            bt = Rg.T @ u3                                            # the bolt in the hand
            head_in_x = -float(bt[0])
            sg = -1.0 if head_in_x > 0 else 1.0                      # sign of the tip along TCP x
            phi = math.atan2(sg * bt[2], sg * bt[0])
            back = tcp - 0.05 * av
            pick = [
                (tcp - 0.10 * av, Rg, OPEN, MAX_D, 0),
                (tcp - 0.04 * av, Rg, OPEN, MAX_D, 0),
                (tcp, Rg, OPEN, SLOW_D, 2),
                (tcp, Rg, CLOSED, SLOW_D, 16),
                (back, Rg, CLOSED, SLOW_D, 0),
                (np.r_[back[:2], 0.30], Rg, CLOSED, SLOW_D * 1.5, 0),
            ]
            for ang in (0.0, math.pi / 2, -math.pi / 2, math.pi / 4, -math.pi / 4):
                zn = np.r_[Rf @ np.array([math.cos(ang), math.sin(ang)]), 0.0]
                out = dict(info); out["tilt"] = round(math.degrees(tilt))
                plan, out = self._bolt_hole_wps(zn, head_in_x, None, Rg, None, a, bore, tip_below, place_z,
                                                look_p, look_R, out, pick=pick, phi=phi)
                if plan is not None:
                    return plan, out
    return self._plan_unlean(part, parts, info)


Planner._plan_lean_hole = _plan_lean_hole


def _plan_topple(self, part, fxy, info):
    """Tip over a nut standing on one flat: sweep the closed fingers through it along its bore axis
    (the short side of its outline), a few cm above the table, pushing away from the fixture."""
    arm = self.arm
    xy = _xy(part)
    ax = np.asarray(part["axis"], float)
    ax = ax / max(np.linalg.norm(ax), 1e-9)
    push = np.array([-ax[1], ax[0]])
    if push @ (xy - fxy) < 0:
        push = -push
    _, Rl = arm.tip(LOOK_Q)
    cur = math.atan2(Rl[1, 1], Rl[0, 1])
    Rg = _down(_near_yaw(math.atan2(ax[1], ax[0]), cur, math.pi))   # closed fingers broadside to the push
    z = 0.138 + 0.034          # closed pad tips ~34 mm above the table: above the nut's centre, clear of the table
    a, b = xy - 0.065 * push, xy + 0.045 * push
    look_p, look_R = arm.tip(LOOK_Q)
    wps = [
        (np.r_[a, HOVER], Rg, OPEN, MAX_D, 0),
        (np.r_[a, HOVER], Rg, CLOSED, SLOW_D, 10),
        (np.r_[a, z], Rg, CLOSED, SLOW_D, 0),
        (np.r_[b, z], Rg, CLOSED, SLOW_D, 2),
        (np.r_[b, HOVER], Rg, CLOSED, MAX_D, 0),
        (look_p, look_R, OPEN, MAX_D, 0),
    ]
    info["mode"] = "knock"
    plan, info = self._execute(wps, info)
    if plan is None:
        info.pop("unsafe", None); info.pop("ik_fail", None)
        return self._plan_knock(part, info)
    return plan, info


# A flat part's outline is its top face: projected on that face's plane its centre is off by the same
# (1.9, 3.3) mm for every nut and washer (1230 parts on 760 look scenes, 0.4-0.8 mm left after it).
ON_BOLT_DOWN = 0.015     # how far below the bolt's tip the washer is carried before it is let go (m)


def _lies_flat(p, cp, cR, fovy):
    """A bolt outline 83 to 108 mm long is an M30 standing on its head or an M24 lying on its side; the
    length cannot tell them apart and the grip differs by 6 cm in height. A standing bolt is smeared straight
    away from the camera and ends in its tip face, 30 mm wide, with the head at the near end. So the outline
    is a lying bolt when it points more than 20 degrees off that line, or its far end is the wider one, or
    its far end is narrower than 26 mm (a 24 mm shank). 172 such outlines with truth: 120 of 120 lying M24
    and 4 of 4 lying M30 called lying, 2 of 48 standing M30 called lying."""
    P2 = P.to_plane(cp, cR, fovy, p["uv"], 0.012)[:, :2]
    c = P2.mean(0)
    u = c - cp[:2]
    u = u / max(float(np.linalg.norm(u)), 1e-9)
    ax = p["axis"] / max(float(np.linalg.norm(p["axis"])), 1e-9)
    ang = math.degrees(math.acos(min(1.0, abs(float(ax @ u)))))
    pr, pe = (P2 - c) @ u, (P2 - c) @ np.array([-u[1], u[0]])
    lo, hi = float(pr.min()), float(pr.max())
    third = (hi - lo) / 3
    near, far = pe[pr < lo + third], pe[pr > hi - third]
    wn = float(np.ptp(near)) if len(near) > 3 else 0.0
    wf = float(np.ptp(far)) if len(far) > 3 else 0.0
    return ang > 20.0 or wf > 1.15 * wn or wf < 0.026


def _reads_standing(p, arm, far_width=False):
    """A bolt on its head is smeared straight away from the camera. An outline that points within 25
    degrees of that line and fits no lying bolt is read as standing: not a lying M16 (52 to 68 mm long,
    a 16 mm stick), and, from 80 mm up, not one whose far end is the wider one or narrower than 26 mm (the
    tray skill's test for a lying M24). Truth set, 624 bolt outlines, together with the length rule:
    standing M16 13 of 24, M24 15 of 18, M30 75 of 88 read standing (length rule alone 9, 8, 12); lying
    bolts read lying 146 of 169, 194 of 210, 109 of 115 (147, 198, 113). A wrong reading costs one try.
    (A test on the end widths that took the lying misreads out was dropped on 29 Nov: on 32 fresh seeds it
    lost 3 episodes where a standing M24 must be told from a lying M16.)"""
    if len(p.get("uv", ())) < 12:
        return False
    if not far_width and (pose := _cn_pose(p)) is not None:
        return pose == "standing"                    # the crop classifier is sure of the pose
    cp, cR = arm.camera(LOOK_Q)
    P2 = P.to_plane(cp, cR, arm.cam_fovy, p["uv"], 0.012)[:, :2]
    c = P2.mean(0)
    u = c - cp[:2]
    u = u / max(float(np.linalg.norm(u)), 1e-9)
    ax = p["axis"] / max(float(np.linalg.norm(p["axis"])), 1e-9)
    if math.degrees(math.acos(min(1.0, abs(float(ax @ u))))) >= 25.0:
        return False
    pr, pe = (P2 - c) @ u, (P2 - c) @ np.array([-u[1], u[0]])
    lo, hi = float(pr.min()), float(pr.max())
    third = (hi - lo) / 3
    near, far = pe[pr < lo + third], pe[pr > hi - third]
    wn = float(np.ptp(near)) if len(near) > 3 else 0.0
    wf = float(np.ptp(far)) if len(far) > 3 else 0.0
    L = p["length"]
    if 0.052 <= L <= 0.068 and min(wn, wf) < 0.022:
        return False
    if L >= 0.080 and (wf > 1.15 * wn or wf < 0.026):
        return False
    return wf if far_width else True


def _stand_size(p, arm):
    """Kit size of a bolt-like outline that reads as standing on its head, from the width of its far end
    (the tip face: 15 / 23 / 30 mm at the median), else None. Truth set: 80 of 90 standing bolts sized
    right; the misses read small (a bolt seen in pieces)."""
    if p.get("kind") or p.get("lean") or not _is_bolt(p):
        return None
    if (pose := _cn_pose(p)) is not None:            # the crop classifier is sure of bolt, size and pose
        return _cn(p)["size"] if pose == "standing" else None
    wf = _reads_standing(p, arm, far_width=True)
    if wf is False:
        return None
    return "m16" if wf < 0.019 else ("m24" if wf < 0.0275 else "m30")


def _task_washer(p):
    """The M33 washer (60 mm ring): the only washer a task moves to the tray."""
    if p.get("kind"):
        return p["kind"] == "washer"
    if (c := _cn(p)) is not None:
        return c["kind"] == "washer" and c["size"] == "m33"
    od = max(p["length"], p["width"])
    return (not _is_bolt(p)) and 0.052 <= od <= 0.066 and p["length"] <= 1.2 * max(p["width"], 1e-3) \
        and p.get("hexness", 0.0) < 0.0155



HEAD_AF = {"m16": 0.024, "m24": 0.036, "m30": 0.046}
# What is left of the tip-face estimate of a standing bolt's axis after the flat-part offset, by size (58 look
# scenes with truth; 0.9-1.0 mm median left after it, 2.2 mm at worst for the M30)
TIP_BIAS = {"m16": np.array([0.0009, 0.0023]), "m24": np.array([0.0015, 0.0034]), "m30": np.array([0.0026, 0.0042])}


def _standing_axis(arm, blobs, sizes=("m16", "m24", "m30")):
    """(size, axis xy, how well head and tip agree) of a bolt standing on its head, from its outline: the head
    at the near end, the shank smeared away from the camera and ending in the tip face at the bolt's full
    height. For each kit size the axis is placed once from the near edge (head) and once from the far edge
    (tip face on the plane of that size's height); the size for which the two agree is the bolt's."""
    cp, cR = arm.camera(LOOK_Q)
    uv = np.concatenate([b["uv"] for b in blobs])
    c = P.to_plane(cp, cR, arm.cam_fovy, uv, 0.012)[:, :2].mean(0)
    u = c - cp[:2]
    u = u / max(np.linalg.norm(u), 1e-9)
    v = np.array([-u[1], u[0]])
    best = None
    for size in sizes:
        length, hh, d = BOLTS[size][:3]
        H = length + hh
        Pn = P.to_plane(cp, cR, arm.cam_fovy, uv, hh)[:, :2] - cp[:2]
        Pf = P.to_plane(cp, cR, arm.cam_fovy, uv, H)[:, :2] - cp[:2]
        near = float(np.percentile(Pn @ u, 2)) + 0.5 * HEAD_AF[size]
        prf = Pf @ u
        far = float(np.percentile(prf, 98)) - 0.5 * d
        lat = float(np.median((Pf @ v)[prf > np.percentile(prf, 98) - d]))
        xy = cp[:2] + u * far + v * lat - NUT_TOP_BIAS - TIP_BIAS[size]
        if best is None or abs(far - near) < best[2]:
            best = (size, xy, abs(far - near))
    return best


def _plan_washer_on_bolt(self, parts, info, target):
    """Thread the washer over a bolt that stands on its head: pick it by its rim, carry it level over the
    bolt's tip, lower it until it is round the shank and let go; it slides down onto the head. The bolt must
    not be touched: the fingers stay 30 mm either side of its axis."""
    arm = self.arm
    self.washer_tries = getattr(self, "washer_tries", 0) + 1
    if self.washer_tries > 2:
        info["skip"] = "washer: out of tries"
        return None, info
    cp, cR = arm.camera(LOOK_Q)
    u = target["xy"] - cp[:2]
    # the standing bolt: the largest thing that is not a flat ring or nut, with whatever lies in line behind it
    others = [p for p in parts if p is not target and not p.get("kind") and len(p.get("uv", ())) >= 12
              and not _task_washer(p) and not _is_flat_nut(p) and _guess_kind(p) != "washer"
              and p["length"] * max(p["width"], 0.005) > SPECK]
    if not others:
        info["skip"] = "no standing bolt"
        return None, info
    main = max(others, key=lambda p: p["length"] * max(p["width"], 0.005))
    r = main["xy"] - cp[:2]
    r = r / max(np.linalg.norm(r), 1e-9)
    grp = [p for p in others if abs((p["xy"] - main["xy"]) @ np.array([-r[1], r[0]])) < 0.02
           and -0.06 < (p["xy"] - main["xy"]) @ r < 0.11]
    # The 60 mm washer only stays on an M24 or M30 (it falls over an M16's head): never read the bolt as M16.
    # A standing bolt far from the camera can break into a head piece and a shank piece that do not line up
    # with the rule above; of the ways to put the pieces together, the one whose head and tip agree best is
    # the bolt (one farm miss: the M30 read from its shank piece alone, 28 mm off, and was knocked over).
    close = [p for p in others if np.linalg.norm(p["xy"] - main["xy"]) < 0.13]
    # the bright tip face, cut off from the shank, is a small round blob that reads as a washer or a nut
    tips = [p for p in parts if p is not target and not any(p is q for q in others) and not p.get("kind")
            and len(p.get("uv", ())) >= 12 and max(p["length"], p["width"]) < 0.045
            and np.linalg.norm(p["xy"] - main["xy"]) < 0.13]
    groups = [grp] + [[main, p] for p in close + tips if p is not main] + ([close] if len(close) > 2 else [])
    size, axis, gap = min((_standing_axis(arm, g, sizes=("m24", "m30")) for g in groups), key=lambda r: r[2])
    H = BOLTS[size][0] + BOLTS[size][1]
    od = max(target["length"], target["width"])
    wsize = min(WASHERS, key=lambda t: abs(t[0] - od))[1]
    xy = P.to_plane(cp, cR, arm.cam_fovy, target["uv"], WASHER_T.get(wsize, 0.004))[:, :2].mean(0) - NUT_TOP_BIAS
    _, Rl = arm.tip(LOOK_Q)
    cur = math.atan2(Rl[1, 1], Rl[0, 1])
    ax = target["axis"]
    Rg = _down(_near_yaw(math.atan2(ax[1], ax[0]) + math.pi / 2, cur, math.pi))
    grasp_z = 0.130
    z_hi, z_tip, z_rel = grasp_z + H + 0.045, grasp_z + H + 0.004, grasp_z + H - ON_BOLT_DOWN
    look_p, look_R = arm.tip(LOOK_Q)
    info.update(mode="washer_on_bolt", washer=(xy.round(3).tolist(), round(od, 3)), size=wsize, bolt=size,
                axis=axis.round(4).tolist(), head_tip_gap=round(float(gap), 4))
    wps = [
        (np.r_[xy, HOVER], Rg, OPEN, MAX_D, 0),
        (np.r_[xy, grasp_z + 0.05], Rg, OPEN, MAX_D, 0),
        (np.r_[xy, grasp_z], Rg, OPEN, SLOW_D, 2),
        (np.r_[xy, grasp_z], Rg, CLOSED, SLOW_D, 14),
        (np.r_[xy, z_hi], Rg, CLOSED, SLOW_D * 1.5, 0),
        (np.r_[axis, z_hi], Rg, CLOSED, MAX_D, 4),
        (np.r_[axis, z_tip], Rg, CLOSED, SLOW_D, 6),
        (np.r_[axis, z_rel], Rg, CLOSED, SLOW_D * 0.5, 4),
        (np.r_[axis, z_rel], Rg, OPEN, SLOW_D, 16),
        (np.r_[axis, z_hi], Rg, OPEN, SLOW_D, 0),
        (look_p, look_R, OPEN, MAX_D, 0),
    ]
    return self._execute(wps, info)


def _plan_knock(self, part, info):
    """Nudge a standing or leaning part over: close on it, lift a little, let go."""
    arm = self.arm
    xy = _xy(part)
    _, Rl = arm.tip(LOOK_Q)
    cur = math.atan2(Rl[1, 1], Rl[0, 1])
    ax = part["axis"]
    gyaw = _near_yaw(math.atan2(ax[1], ax[0]) + math.pi / 2, cur, math.pi)
    Rg = _down(gyaw)
    look_p, look_R = arm.tip(LOOK_Q)
    wps = [
        (np.r_[xy, HOVER], Rg, OPEN, MAX_D, 0),
        (np.r_[xy, 0.16], Rg, OPEN, SLOW_D, 2),
        (np.r_[xy, 0.16], Rg, CLOSED, SLOW_D, 14),
        (np.r_[xy, 0.20], Rg, CLOSED, SLOW_D, 0),
        (np.r_[xy, 0.20], Rg, OPEN, SLOW_D, 10),
        (look_p, look_R, OPEN, MAX_D, 0),
    ]
    info["mode"] = "knock"
    return self._execute(wps, info)


def _plan_unlean(self, part, parts, info):
    """Take a bolt that leans on the block (on its head, tip on the face) and lay it on open table:
    fingers straddle it along the face, close on its head, pull it straight out, tilt it past its
    tipping point and let go. The next look finds it lying."""
    arm = self.arm
    self.lean_tries = getattr(self, "lean_tries", 0) + 1
    size = part.get("lean_size", "m16")
    if size != "m16" and self.lean_tries > LEAN_BIG_TRIES:
        info["skip"] = "leaning bolt: out of tries"
        return None, info
    fxy, Rf = part["fix"]
    n, t = Rf[:, 0], Rf[:, 1]                    # out of the face, along the face
    xy = fxy + Rf @ np.array([LEAN_FACE_X + LEAN_HEAD_OUT[size], part["lean_y"]])
    others = [p for p in parts if not p.get("lean")]
    def room(c):                                  # clearance of a put-down point from everything seen
        return min([np.linalg.norm(p["xy"] - c) - 0.5 * p["length"] for p in others] or [1.0])
    spots = [xy + n * d + t * s for d in (LEAN_PULL, LEAN_PULL + 0.03) for s in (0.0, -0.04, 0.04, -0.08, 0.08)]
    good = [c for c in spots if room(c) > 0.075]
    put = good[0] if good else max(spots, key=room)
    _, Rl = arm.tip(LOOK_Q)
    cur = math.atan2(Rl[1, 1], Rl[0, 1])
    yaw = _near_yaw(math.atan2(t[1], t[0]), cur, math.pi)
    Rg = _down(yaw)
    # tilt about the finger axis so the bolt, already leaning towards the block, goes further over
    yf = Rg[:, 1]
    sgn = 1.0 if np.cross(yf, np.array([0.0, 0.0, 1.0]))[:2] @ n < 0 else -1.0
    a = sgn * LEAN_TILT
    K = np.array([[0, -yf[2], yf[1]], [yf[2], 0, -yf[0]], [-yf[1], yf[0], 0]])
    Rt = (np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K) @ Rg
    gz = 0.136
    look_p, look_R = arm.tip(LOOK_Q)
    info.update(mode="unlean", lean=(xy.round(3).tolist(), put.round(3).tolist()), lean_size=size)
    for tilt in (Rt, Rg):
        wps = [
            (np.r_[xy, HOVER], Rg, OPEN, MAX_D, 0),
            (np.r_[xy, gz + 0.05], Rg, OPEN, MAX_D, 0),
            (np.r_[xy, gz], Rg, OPEN, SLOW_D, 2),
            (np.r_[xy, gz], Rg, CLOSED, SLOW_D, 14),
            (np.r_[xy, gz + 0.02], Rg, CLOSED, SLOW_D, 0),
            (np.r_[put, gz + 0.02], Rg, CLOSED, SLOW_D * 1.5, 0),
            (np.r_[put, gz + 0.02], tilt, CLOSED, SLOW_D, 2),
            (np.r_[put, gz + 0.02], tilt, OPEN, SLOW_D, 10),
            (np.r_[put, HOVER], Rg, OPEN, MAX_D, 0),
            (look_p, look_R, OPEN, MAX_D, 0),
        ]
        plan, out = self._execute(wps, dict(info))
        if plan is not None:
            return plan, out
    out["skip"] = "no safe way to pull the leaning bolt off"
    return None, out


Planner._plan_unlean = _plan_unlean


WASHER_SOFT_CLOSE = True # False: the old grasp (pads pressed on the table, fingers thrown shut)
# Pad tips 0.4 mm above the table once closed on a 60 mm washer (they are 133.6 mm below the TCP), and the pads
# brought in at 1.2 mm per step: the washer stays flat on the table (16 washers with truth: tilt in the hand 0.3
# degrees mean, 1.1 at most; with the tips 2 mm up and 3 mm per step 1.2 and 3.4, and one washer in 120 that
# tilted 8 degrees, caught the block on the way down and was squeezed out of the pads).
WASHER_TIP_CLEAR = 0.0004
WASHER_CLOSE_RAMP = 24
WASHER_GRASP_SETTLE = 6
WASHER_STAGED = True     # False: the old release (4 mm up, fingers thrown open)
WASHER_SETTLE = 4        # steps the arm stands over the hole before the fingers start to open
WASHER_REST = 0.0005     # how far above the block top the washer's lower face is when it is let go (m)
WASHERS = [(0.024, "m12"), (0.030, "m16"), (0.037, "m20"), (0.060, "m33")]   # outer diameter -> size
WASHER_PLACE_FIX = np.array([-0.0015, 0.0065])   # measured washer landing bias over 6 seeds
WASHER_BORE = {"m12": "m16", "m16": "m16", "m20": "m16", "m33": "m30"}       # the hole each one lies over


def _plan_washer_hole(self, parts, fxy, fyaw, Rf, info, target=None):
    """Lay the named washer flat over the mouth of the hole that matches it."""
    arm = self.arm
    low = info.get("instruction", "")
    flat = [p for p in parts if not _is_bolt(p) and p["length"] < 1.45 * max(p["width"], 1e-3)]
    flat = [p for p in flat if p.get("hexness", 0.0) < 0.022] or flat     # rings, not hexagons
    if any(p.get("kind") for p in parts):
        flat = [p for p in parts if p.get("kind") == "washer"]
    if target is not None:           # plan() chose the washer its clause names
        flat = [target]
    if not flat:
        info["skip"] = "no washer"
        return None, info
    self.washer_tries = getattr(self, "washer_tries", 0) + 1
    if self.washer_tries > 3:
        info["skip"] = "washer: out of tries"
        return None, info
    w = target if target is not None else _select(flat, "washer", low, fxy + Rf @ TRAY_OFFSET)
    od = max(w["length"], w["width"])
    size = min(WASHERS, key=lambda t: abs(t[0] - od))[1]
    if w.get("kind") == "washer" and w.get("size") in WASHER_BORE:
        size = w["size"]
    hole = info.get("seat_size") if info.get("seat_size") in BOLTS else WASHER_BORE[size]   # the hole the instruction names
    bore = fxy + Rf @ BOLTS[hole][3] + WASHER_PLACE_FIX
    xy = _centre(w)
    if getattr(self, "seat_pose", None) is not None and not w.get("kind") and len(w.get("uv", ())) >= 12:
        # With the fitted fixture pose and the washer picked at the centre of its top face, both ends of the
        # move are within a millimetre; WASHER_PLACE_FIX only made up for the 6 mm the old pick point was off.
        sxy, sR = self.seat_pose
        bore = sxy + sR @ BOLTS[hole][3]
        xy = _top_centre(self, w, WASHER_T.get(size, 0.004), "washer")
        info["seat_fit_used"] = True
    _, Rl = arm.tip(LOOK_Q)
    cur = math.atan2(Rl[1, 1], Rl[0, 1])
    ax = w["axis"]
    gyaw = _near_yaw(math.atan2(ax[1], ax[0]) + math.pi / 2, cur, math.pi)
    Rg = _down(gyaw)
    grasp_z = 0.130
    release_z = BLOCK_TOP + 0.004 + grasp_z      # washer bottom just above the block top
    look_p, look_R = arm.tip(LOOK_Q)
    info.update(mode="washer_hole", washer=(xy.round(3).tolist(), round(od, 3)), size=size, bore=bore.round(3).tolist())
    if WASHER_SOFT_CLOSE:
        grasp_z = _pad_tip(WASHER_OD.get(size, od)) + WASHER_TIP_CLEAR
        release_z = BLOCK_TOP + 0.004 + grasp_z
        wps = [
            (np.r_[xy, HOVER], Rg, OPEN, MAX_D, 0),
            (np.r_[xy, grasp_z + 0.05], Rg, OPEN, MAX_D, 0),
            (np.r_[xy, grasp_z], Rg, OPEN, SLOW_D, WASHER_GRASP_SETTLE),
            (np.r_[xy, grasp_z], Rg, _staged_close(WASHER_OD.get(size, od), WASHER_CLOSE_RAMP), SLOW_D, 8),
        ]
    else:
        wps = [
            (np.r_[xy, HOVER], Rg, OPEN, MAX_D, 0),
            (np.r_[xy, grasp_z + 0.05], Rg, OPEN, MAX_D, 0),
            (np.r_[xy, grasp_z], Rg, OPEN, SLOW_D, 2),
            (np.r_[xy, grasp_z], Rg, CLOSED, SLOW_D, 14),
        ]
    wps += [
        (np.r_[xy, release_z + 0.08], Rg, CLOSED, SLOW_D * 1.5, 0),
        (np.r_[bore, release_z + 0.08], Rg, CLOSED, MAX_D, 0),
    ]
    if WASHER_STAGED:
        rest_z = BLOCK_TOP + WASHER_REST + grasp_z
        stages, info["release_ref"] = _staged_open(WASHER_OD.get(size, od), settle=WASHER_SETTLE)
        if info.get("seat_fit_used") and (info.get("last") or PAD_CENTRE_ALWAYS):
            bore = _held_at(Rg, bore)
        wps += [
            (np.r_[bore, rest_z + 0.012], Rg, CLOSED, SLOW_D, 0),
            (np.r_[bore, rest_z], Rg, stages, SLOW_D * 0.25, 0),
            (np.r_[bore, rest_z + 0.01], Rg, stages[-1], SLOW_D * 0.2, 0),       # straight up, slowly at first
            (np.r_[bore, release_z + 0.08], Rg, OPEN, MAX_D, 0),
        ]
    else:
        wps += [
            (np.r_[bore, release_z], Rg, CLOSED, SLOW_D, 6),
            (np.r_[bore, release_z], Rg, OPEN, SLOW_D, 14),
            (np.r_[bore, release_z + 0.08], Rg, OPEN, MAX_D, 0),
        ]
    wps.append((look_p, look_R, OPEN, MAX_D, 0))
    return self._execute(wps, info)


CAM_IN_TOOL = np.array([-0.11, 0.014, -0.067])     # wrist camera centre in the tool frame (z = approach)


def _stand_flat(self, parts, fxy, Rf, tray, info, bolt, grip, Rg, grasp_z, a, head_in_x, s_grip, d):
    """A lying bolt gripped from straight above near its tip, turned so that it hangs head-down from a
    level tool, and set on its head: in the tray when a heading over the tray's front or end walls keeps
    the arm inside its safety box (never from over the block: the tool is lower than the block top), else
    on open table where the arm has room; the upright carry takes it from there at the next look."""
    arm = self.arm
    look_p, look_R = arm.tip(LOOK_Q)
    if head_in_x < 0:
        # the camera sits 11 cm out on the tool's -x side: with the head on that side it would end up under
        # the level tool, in the table. Take the bolt the other way round: camera on the tip side, on top later.
        Rg = Rg @ np.diag([-1.0, -1.0, 1.0])
    xn = np.array([0.0, 0.0, -1.0])                                  # head down, camera on top
    pre = _pre_open(grip, Rg[:, 1], d, fxy, Rf)
    if pre is None:
        return None, info
    if pre != OPEN:
        info = dict(info, narrow=True)
    pick = ([(np.r_[grip, 0.32], Rg, pre, MAX_D, 12)] if pre != OPEN else []) + [   # narrow above the block top
        (np.r_[grip, HOVER], Rg, pre, MAX_D, 0),
        (np.r_[grip, grasp_z + 0.05], Rg, pre, MAX_D, 0),
        (np.r_[grip, grasp_z], Rg, pre, SLOW_D, 2),
        (np.r_[grip, grasp_z], Rg, CLOSED, SLOW_D, 16),
        (np.r_[grip, 0.32], Rg, CLOSED, SLOW_D * 1.5, 0),
    ]
    def route(spot, zn, floor):
        Rp = np.stack([xn, np.cross(zn, xn), zn], 1)
        tcp_xy = spot - a * zn[:2]
        rel = floor + 0.008 + s_grip                                 # head face 8 mm above the floor it lands on
        return pick + [
            (np.r_[tcp_xy, 0.32], Rp, CLOSED, SLOW_D * 1.5, 4),
            (np.r_[tcp_xy, rel + 0.04], Rp, CLOSED, SLOW_D, 4),
            (np.r_[tcp_xy, rel], Rp, CLOSED, SLOW_D * 0.6, 8),
            (np.r_[tcp_xy, rel], Rp, OPEN, SLOW_D * 0.5, 16),
            (np.r_[tcp_xy - 0.06 * zn[:2], rel + 0.01], Rp, OPEN, SLOW_D * 0.6, 0),
            (np.r_[tcp_xy - 0.06 * zn[:2], 0.32], Rp, OPEN, MAX_D, 0),
            (look_p, look_R, OPEN, MAX_D, 0),
        ]
    # (each try costs a full path check; the lists are kept short so that the search stays within a few seconds)
    for ang in (0.0, math.pi / 4, -math.pi / 4, math.pi / 3, -math.pi / 3, math.pi / 2, -math.pi / 2):
        zn = np.r_[Rf @ np.array([math.cos(ang), math.sin(ang)]), 0.0]
        plan, out = self._execute(route(tray, zn, 0.004), dict(info))
        if plan is not None:
            return plan, out
    # The table: a spot clear of the fixture and of every other part, the tool pointing away from the robot
    # or up to 90 degrees either side of that.
    others = [p for p in parts if p is not bolt and not p.get("lean")]
    room = lambda c: min([float(np.linalg.norm(p["xy"] - c)) - 0.5 * p["length"] for p in others] or [1.0])
    # where it lies if that is far enough from the block, else the nearest of a few fixed places in the
    # middle of the arm's reach (the block can sit on any of them: the list covers both sides)
    fixed = [np.array(c) for c in ((0.60, -0.26), (0.60, -0.36), (0.48, -0.30), (0.72, -0.30), (0.52, -0.16),
                                   (0.68, -0.16), (0.50, 0.14), (0.66, 0.14))]
    spots = [grip] + sorted(fixed, key=lambda c: float(np.linalg.norm(c - grip)))
    spots = [c for c in spots if float(np.linalg.norm(c - fxy)) > 0.22 and float(np.linalg.norm(c - tray)) > 0.20
             and room(c) > 0.07 and 0.40 <= c[0] <= 0.80 and -0.46 <= c[1] <= 0.30][:3]
    for spot in spots:
        out_dir = math.atan2(spot[1], spot[0])
        for off in (0.0, 45.0, -45.0):
            h = out_dir + math.radians(off)
            zn = np.array([math.cos(h), math.sin(h), 0.0])
            plan, out = self._execute(route(spot, zn, 0.0), dict(info, mode="stand_up", spot=spot.round(3).tolist()))
            if plan is not None:
                self.stood_at = np.array(spot, float)
                return plan, out
    return None, info


def _plan_stand_carry(self, bolt, parts, tray, fxy, Rf, info):
    """A bolt that stands on its head, for a place standing in the tray: gripped straight down on the shank
    just above the head, lifted, carried upright and set down on its head with the head 8 mm above the tray
    floor; the fingers open just past the shank and rise straight up."""
    arm = self.arm
    near = [p for p in parts if p is not bolt and not p.get("kind") and not p.get("lean") and len(p.get("uv", ())) >= 12
            and max(p["length"], p["width"]) < 0.07 and np.linalg.norm(p["xy"] - bolt["xy"]) < 0.13]
    if len(bolt.get("uv", ())) < 12:
        return None, info
    size, foot, gap = min((_standing_axis(arm, g) for g in [[bolt]] + [[bolt, p] for p in near]), key=lambda r: r[2])
    length, head_h, d, _ = BOLTS[size]
    depth = 0.138 - (0.024 / 0.067) * (d / 2)        # TCP to the pad tips when closed on this shank
    gz = head_h + 0.006 + depth                      # pad tips 6 mm above the head
    rel_z = 0.004 + 0.008 + gz                       # the same grip with the head 8 mm above the tray floor
    _, Rl = arm.tip(LOOK_Q)
    cur = math.atan2(Rl[1, 1], Rl[0, 1])
    # fingers as they are, or a quarter turn on: whichever keeps the open fingers off the block; next to the
    # block the gripper comes down only just wider than the shank
    opts = [(yw, _pre_open(foot, (math.cos(yw), math.sin(yw)), d, fxy, Rf)) for yw in (cur, cur - math.pi / 2)]
    gyaw, pre = next((o for o in opts if o[1] == OPEN), next((o for o in opts if o[1] is not None), (cur, OPEN)))
    if pre != OPEN:
        info["narrow"] = True
    Rg = _down(gyaw)
    fyaw = math.atan2(Rf[1, 0], Rf[0, 0])
    Rd = _down(cur + ((fyaw - cur + math.pi / 2) % math.pi - math.pi / 2))
    release = float(np.clip((d + 0.020 + 0.018) / 0.153, 0.3, 0.6))
    look_p, look_R = arm.tip(LOOK_Q)
    info.update(mode="bolt_standing_tray", bolt=(foot.round(3).tolist(), round(bolt["length"], 3)), size=size,
                tray=tray.round(3).tolist(), upright=True, head_tip_gap=round(float(gap), 4))
    wps = ([(np.r_[foot, 0.32], Rg, pre, MAX_D, 12)] if pre != OPEN else []) + [    # narrow above the block top
        (np.r_[foot, HOVER], Rg, pre, MAX_D, 0),
        (np.r_[foot, gz + 0.05], Rg, pre, MAX_D, 0),
        (np.r_[foot, gz], Rg, pre, SLOW_D, 2),
        (np.r_[foot, gz], Rg, CLOSED, SLOW_D, 14),
        (np.r_[foot, gz + 0.05], Rg, CLOSED, SLOW_D, 0),
        (np.r_[foot, 0.36], Rg, CLOSED, SLOW_D * 1.5, 0),
        (np.r_[tray, 0.36], Rd, CLOSED, MAX_D, 2),
        (np.r_[tray, rel_z + 0.04], Rd, CLOSED, SLOW_D * 1.5, 2),
        (np.r_[tray, rel_z], Rd, CLOSED, SLOW_D * 0.6, 6),
        (np.r_[tray, rel_z], Rd, release, SLOW_D * 0.5, 14),
        (np.r_[tray, rel_z + 0.10], Rd, release, SLOW_D, 0),
        (np.r_[tray, 0.36], Rd, OPEN, MAX_D, 0),
        (look_p, look_R, OPEN, MAX_D, 0),
    ]
    return self._execute(wps, info)


LEAN_CENTRE = {"m16": (0.022, 0.0315), "m24": (0.033, 0.045)}   # a leaning bolt's centre: out from the face, up (m)


def _plan_lean_stand(self, part, parts, Rf, tray, info):
    """An M16 or M24 leaning on the block (head on the table, tip on the face), for a place standing in the
    tray, in one pick: the tool comes straight down with the fingers along the face and closes on the shank
    just above the head (pad tips 6 mm over the head, the clamped point 12 mm higher, the tool at least
    31 mm out from the face so the finger links clear it); it lifts, leans by the bolt's own lean so the
    bolt hangs upright, and sets it on its head in the tray, head 8 mm over the floor."""
    arm = self.arm
    size = part.get("lean_size", "m16")
    if size not in LEAN_CENTRE or part.get("fix") is None or part.get("lean_y") is None:
        return None, info
    length, head_h, d, _ = BOLTS[size]
    fx, Rl_ = part["fix"]
    n3, t3, up = np.r_[Rl_[:, 0], 0.0], np.r_[Rl_[:, 1], 0.0], np.array([0.0, 0.0, 1.0])
    th = LEAN_THETA
    c_out, c_z = LEAN_CENTRE[size]
    centre = np.r_[fx + Rl_ @ np.array([LEAN_FACE_X + c_out, part["lean_y"]]), c_z]
    u3 = math.cos(th) * up - math.sin(th) * n3                       # head -> tip
    half = 0.5 * (length + head_h)
    under_z = c_z - (half - head_h) * math.cos(th)                   # centre of the head's bearing face
    tip_z = under_z + 0.006                                          # pad tips
    z_mid = tip_z + 0.012                                            # the point of the axis between the pads
    s_c = (z_mid - c_z) / math.cos(th)
    axis_pt = centre + s_c * u3
    s_grip = half + s_c                                              # from the head's outer face to that point
    depth = 0.138 - (0.024 / 0.067) * (d / 2)
    s_out = float(Rl_[:, 0] @ (axis_pt[:2] - fx)) - LEAN_FACE_X
    tcp = np.r_[axis_pt[:2] + (max(s_out + 0.004, LEAN_GRIP_OUT) - s_out) * n3[:2], tip_z + depth]
    release = float(np.clip((d + 0.020 + 0.018) / 0.153, 0.3, 0.6))
    look_p, look_R = arm.tip(LOOK_Q)
    cur = math.atan2(look_R[1, 1], look_R[0, 1])
    ysign = 1.0 if abs(_wrap(math.atan2(t3[1], t3[0]) - cur)) <= math.pi / 2 else -1.0
    av = -up
    fxy_now = np.asarray(info["fixture"][0], float) if info.get("fixture") is not None else fx
    info.update(mode="bolt_standing_tray", bolt=(axis_pt[:2].round(3).tolist(), 0.0), size=size,
                tray=tray.round(3).tolist(), lean_stand=True)
    # Over the tray the tool leans towards the block, wrist outside the fixture: the fingers then open along
    # the tray's long side and the couplers stay off its rim and off the block wall (leaning along the tray,
    # a coupler pressed on the wall with 143 N). Of the two ways round of the fingers, the one that puts the
    # wrist camera on the upper side of the leaning tool.
    hd = np.r_[Rf[:, 0], 0.0]
    for ys in (ysign, -ysign):
        y = ys * t3
        Rg = np.stack([np.cross(y, av), y, av], 1)
        bt = Rg.T @ u3                                               # the bolt in the hand (no part along y)
        o = Rg.T @ (axis_pt - tcp)                                   # the clamped point in the hand
        zp = bt[2] * up + math.sqrt(max(1.0 - bt[2] ** 2, 0.0)) * hd
        xp = (up - bt[2] * zp) / bt[0]
        Rp = np.stack([xp, np.cross(zp, xp), zp], 1)
        pp = np.r_[tray, 0.004 + 0.008 + s_grip] - Rp @ o
        cam = pp + Rp @ CAM_IN_TOOL
        if cam[2] < 0.07 or (_over_block(cam, fxy_now, Rf, 0.04) and cam[2] - 0.05 < BLOCK_TOP + 0.01):
            continue                                                 # the wrist camera would meet the tray or the block
        pick = [
            (tcp + 0.10 * up, Rg, OPEN, MAX_D, 0),
            (tcp + 0.04 * up, Rg, OPEN, MAX_D, 0),
            (tcp, Rg, OPEN, SLOW_D, 2),
            (tcp, Rg, CLOSED, SLOW_D, 16),
            (tcp + 0.06 * up, Rg, CLOSED, SLOW_D, 0),
            (np.r_[tcp[:2] + 0.05 * n3[:2], 0.30], Rg, CLOSED, SLOW_D * 1.5, 0),
        ]
        # From the pick to the set-down the fingers end up the other way round (half a turn about the tool)
        # and the tool leans by the bolt's lean. Done as one blend that turn can pass through an upturned
        # tool and swing the bolt over the top. So: two quarter turns about the vertical with the tool
        # straight down, on the way to the tray, then the lean, in place above the tray.
        Rmid = np.stack([np.cross(Rp[:, 1], av), Rp[:, 1], av], 1)
        hover = pp + 0.16 * up
        mid_p = 0.5 * (pick[-1][0] + hover)
        for sgn in (1.0, -1.0):
            c9, s9 = 0.0, sgn
            Rq = np.array([[c9, -s9, 0.0], [s9, c9, 0.0], [0.0, 0.0, 1.0]]) @ Rg       # a quarter turn on
            path = [(Rg, Rq), (Rq, Rmid), (Rmid, Rp)]
            if any(_slerp_R(A, B, t)[2, 2] > -0.5 for A, B in path for t in (0.25, 0.5, 0.75)):
                continue                                                 # the tool would leave "pointing down"
            wps = pick + [
                (np.r_[mid_p[:2], 0.30], Rq, CLOSED, SLOW_D * 1.5, 0),
                (np.r_[hover[:2], max(hover[2], 0.30)], Rmid, CLOSED, SLOW_D * 1.5, 0),
                (hover, Rp, CLOSED, SLOW_D * 1.5, 4),
                (pp + 0.04 * up, Rp, CLOSED, SLOW_D, 4),
                (pp, Rp, CLOSED, SLOW_D * 0.6, 8),
                (pp, Rp, release, SLOW_D * 0.5, 16),
                (pp + 0.10 * up, Rp, release, SLOW_D, 0),
                (np.r_[pp[:2], 0.32], Rp, OPEN, MAX_D, 0),
                (look_p, look_R, OPEN, MAX_D, 0),
            ]
            plan, out = self._execute(wps, dict(info))
            if plan is not None:
                return plan, out
    return None, info


def _plan_bolt_standing_tray(self, parts, fxy, fyaw, Rf, tray, info, target=None):
    """Pick a lying bolt near its tip, turn it head-down and stand it on its head in the tray."""
    arm = self.arm
    low = info.get("instruction", "")
    bolts = [p for p in parts if _is_bolt(p) or (not p.get("kind") and p["length"] > 0.05)]
    if target is not None:           # plan() chose the bolt its clause names
        bolts = [target]
    if not bolts:
        info["skip"] = "no bolt"
        return None, info
    if (lb := _select(bolts, "bolt", low, tray)).get("lean"):
        if getattr(self, "lean_tries", 0) == 0:      # first try: taken where it leans and straightened in the hand
            plan, out = _plan_lean_stand(self, lb, parts, Rf, tray, dict(info))
            if plan is not None:
                self.lean_tries = 1
                return plan, out
        return self._plan_unlean(lb, parts, info)
    self.stand_tries = getattr(self, "stand_tries", 0) + 1
    if self.stand_tries > 4 or getattr(self, "stand_dead", False):
        info["skip"] = "standing: out of tries"
        return None, info
    bolt = _select(bolts, "bolt", low, tray)
    L = bolt["length"]
    size = _bolt_size(bolt)
    length, head_h, d, _ = BOLTS[size]
    # The crop classifier's "standing" comes in through _reads_standing. Its "lying" does not overrule the
    # short-outline test here: a lying bolt that shows under three quarters of its length is half hidden, the
    # grasp point read from it is off, and the upright try that the short outline triggers is what brings
    # it into full view (farm, s2_b16_lying_d24: four episodes lost when "lying" went straight to the tilt grasp).
    not_lying = (bolt["pose"] != "lying") if bolt.get("pose") else \
        (L < 0.75 * (length + head_h) or _reads_standing(bolt, arm))
    last = getattr(self, "stand_last", None)
    if last is not None and np.linalg.norm(bolt["xy"] - last[0]) < 0.03:
        not_lying = not last[1]               # the last try left it where it was: take the other reading
    elif getattr(self, "stood_at", None) is not None and np.linalg.norm(bolt["xy"] - self.stood_at) < 0.09:
        not_lying = True                      # this policy stood it there a moment ago
    self.stand_last = (np.array(bolt["xy"], float), bool(not_lying))
    if not_lying:
        # a bolt that already stands on its head is carried as it stands and set down on its head in the tray
        plan, out = _plan_stand_carry(self, bolt, parts, tray, fxy, Rf, dict(info))
        if plan is not None:
            return plan, out
        info["skip"] = "bolt not lying flat"
        return self._plan_knock(bolt, info)
    head, tip = _head_end(arm, bolt, d / 2)
    u = (tip - head) / max(np.linalg.norm(tip - head), 1e-6)
    total = length + head_h
    s_grip = total - 0.0135 - 0.006                 # near the tip, pads clear of the end
    grip = head + u * s_grip
    _, Rl = arm.tip(LOOK_Q)
    cur = math.atan2(Rl[1, 1], Rl[0, 1])
    gyaw = _near_yaw(math.atan2(u[1], u[0]) + math.pi / 2, cur, math.pi)
    Rg = _down(gyaw)
    depth = 0.138 - (0.024 / 0.067) * (d / 2)
    grasp_z = depth + 0.002
    a = grasp_z - d / 2
    head_in_x = float(Rg[:2, 0] @ (-u))           # >0: the head lies along TCP +x
    release_z = 0.004 + 0.008 + s_grip              # head face 8 mm above the tray floor
    look_p, look_R = arm.tip(LOOK_Q)
    info.update(mode="bolt_standing_tray", bolt=(grip.round(3).tolist(), round(L, 3)), size=size,
                tray=tray.round(3).tolist())
    # First choice: a tilted grasp. The tool leans STAND_TILT towards the bolt's tip as it picks, so with
    # the tool the complementary angle off vertical over the tray the bolt hangs head-down and the
    # gripper body stays high, clear of the tray walls and the block, and well inside the safety box.
    # (Flat over the tray the body sits 14 mm off the table: from over the block it cannot get there.)
    up = np.array([0.0, 0.0, 1.0])
    u3 = np.r_[u, 0.0]
    tipd = 0.138 - (0.024 / 0.067) * (d / 2)       # closed pad tips below the TCP
    release = float(np.clip((d + 0.020 + 0.018) / 0.153, 0.3, 0.6))   # open just past the shank
    for pick_tilt, last_resort in [(t, False) for t in STAND_TILTS] + [(None, None)] + [(t, True) for t in STAND_TILTS]:
        if pick_tilt is None:
            # between the two passes of the tilted pick: the flat tool into the tray, then the table
            plan, out = _stand_flat(self, parts, fxy, Rf, tray, info, bolt, grip, Rg, grasp_z, a, head_in_x, s_grip, d)
            if plan is not None:
                return plan, out
            continue
        cp_, sp_ = math.cos(pick_tilt), math.sin(pick_tilt)
        av = -cp_ * up - sp_ * u3                   # approach: down and towards the head
        ad = tipd + (0.002 + PAD_X_HALF * sp_ - d / 2) / cp_   # lowest pad corner 2 mm off the table
        y0 = np.cross(up, u3)
        if y0[:2] @ Rg[:2, 1] < 0:
            y0 = -y0
        tp = np.r_[grip, d / 2] - ad * av
        # The tilted tool trails up and back from the pads, and the wrist camera hangs 11 cm out on its -x
        # side: under the tool for one way round of the fingers, on top for the other. Camera or gripper
        # body on the block stops the arm short and the fingers close on air. Take the way round that is
        # clear (the nearer wrist turn first); a pick clear neither way is left for last.
        def blocked(yy):
            Rc = np.stack([np.cross(yy, av), yy, av], 1)
            pts = [(tp + Rc @ CAM_IN_TOOL, 0.05)] + [(tp - k * av, 0.06) for k in (0.0, 0.05, 0.10)]
            return any(_over_block(q3, fxy, Rf, 0.04) and q3[2] - r < BLOCK_TOP + 0.01 for q3, r in pts) \
                or any(_over_block(grip + sg * 0.085 * yy[:2], fxy, Rf, 0.02) for sg in (1.0, -1.0))
        ways = [yy for yy in (y0, -y0) if not blocked(yy)]
        if (not ways) != last_resort:
            continue
        y = ways[0] if ways else y0
        Rt = np.stack([np.cross(y, av), y, av], 1)
        bx, bz = float(u3 @ Rt[:, 0]), float(u3 @ Rt[:, 2])
        pick = [
            (tp - 0.12 * av, Rt, OPEN, MAX_D, 0),
            (tp - 0.04 * av, Rt, OPEN, MAX_D, 0),
            (tp, Rt, OPEN, SLOW_D, 2),
            (tp, Rt, CLOSED, SLOW_D, 16),
            (tp + 0.20 * up, Rt, CLOSED, SLOW_D * 1.5, 0),
        ]
        for ang in (0.0, math.pi / 2, -math.pi / 2):
            hd = np.r_[Rf @ np.array([math.cos(ang), math.sin(ang)]), 0.0]
            zp = -sp_ * up + cp_ * hd               # tool (90 deg - pick tilt) off vertical, heading hd
            xp = (up - bz * zp) / bx                # puts the bolt's tip straight up
            Rp = np.stack([xp, np.cross(zp, xp), zp], 1)
            pp = np.r_[tray, release_z] - ad * zp
            wps = pick + [
                (pp + 0.16 * up, Rp, CLOSED, SLOW_D * 1.5, 4),
                (pp + 0.04 * up, Rp, CLOSED, SLOW_D, 4),
                (pp, Rp, CLOSED, SLOW_D * 0.6, 8),
                (pp, Rp, release, SLOW_D * 0.5, 16),
                (pp - 0.07 * zp, Rp, release, SLOW_D * 0.6, 0),
                (pp - 0.07 * zp + 0.12 * up, Rp, OPEN, MAX_D, 0),
                (look_p, look_R, OPEN, MAX_D, 0),
            ]
            out = dict(info); out["tilt"] = round(math.degrees(pick_tilt))
            plan, out = self._execute(wps, out)
            if plan is not None:
                return plan, out
    self.stand_dead = True               # the next look would only repeat this search: do not pay for it again
    info["skip"] = "no safe approach to stand the bolt"
    return None, info


Planner._plan_washer_hole = _plan_washer_hole
Planner._plan_bolt_standing_tray = _plan_bolt_standing_tray
Planner._plan_bolt_hole = _plan_bolt_hole
Planner._bolt_hole_wps = _bolt_hole_wps
Planner._plan_knock = _plan_knock
Planner._plan_washer_on_bolt = _plan_washer_on_bolt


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
