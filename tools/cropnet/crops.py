"""Crops of the look image with truth labels and the rules' own labels, for the crop classifier.

Offline tooling only: nothing here runs in the policy. `extract(rgb, truth, K, P, arm)` takes the look image
as the policy gets it (640x360 RGB after the JPEG round trip), the scene truth (every part's kit id, position
and rotation, and the true wrist camera) and the policy modules of the tree under test. It runs the tree's
own `perception.find_parts`, and for each blob returns

  crop   CROP x CROP RGB cut round the blob's bounding-box centre (zero outside the image), uint8
  mask   the blob's own pixels in the same window
  truth  the kit part the blob shows (largest share of the blob's pixels inside the part's true outline in
         the image, at least MIN_COVER of them; else "none"), and that part's pose in words
  rules  what the planner's rules call it today: kind guess, bolt size and pose, nut size and pose, washer size

Parts are small in the look image (the largest outline is under 48 px): the classifier's input is the centre
FOV x FOV of the window scaled to NET x NET; the margin is for shift augmentation.
"""
from __future__ import annotations
import math
import numpy as np
import cv2

W, H = 640, 360
CROP, FOV, NET = 64, 48, 96      # saved window (px), the part of it the net sees, the net's input side
MIN_COVER = 0.30
PARTS = ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30",
         "nut_m36", "washer_m12", "washer_m16", "washer_m20", "washer_m33", "none"]
POSES = ["lying", "standing", "leaning", "on_edge", "flat", "none"]


def _hex(across_flats, phase=0.0):
    r = across_flats / math.sqrt(3.0)
    return [(r * math.cos(phase + k * math.pi / 3), r * math.sin(phase + k * math.pi / 3)) for k in range(6)]


def _circle(radius, n=20):
    return [(radius * math.cos(2 * math.pi * k / n), radius * math.sin(2 * math.pi * k / n)) for k in range(n)]


def solids(part):
    """Convex pieces of a kit part in its body frame (as farm/oracle.py)."""
    if part.shape == "bolt":
        h = part.head_height
        x0, x1 = part.under_head_x, part.under_head_x + h
        head = [(x, y, z) for x in (x0, x1) for y, z in _hex(part.across_flats)]
        shank = [(x, y, z) for x in (part.tip_x, x0) for y, z in _circle(part.diameter / 2)]
        return [np.array(head), np.array(shank)]
    t = part.thickness / 2
    ring = _hex(part.across_flats, math.pi / 6) if part.shape == "nut" else _circle(part.outer_diameter / 2)
    return [np.array([(x, y, z) for z in (-t, t) for x, y in ring])]


def state_of(shape, rot):
    """The part's pose in words (as farm/oracle.py; a bolt head-up counts as standing-like 'head_up')."""
    rot = np.asarray(rot, float)
    if shape == "bolt":
        up = float(-rot[2, 0])
        return "standing" if up > 0.94 else ("lying" if abs(up) < 0.35 else ("leaning" if up > 0 else "head_up"))
    return "flat" if abs(rot[2, 2]) > 0.8 else "on_edge"


def project(cam, pts):
    pos, R, fovy = np.asarray(cam["pos"], float), np.asarray(cam["mat"], float).reshape(3, 3), float(cam["fovy"])
    f = (H / 2) / math.tan(math.radians(fovy) / 2)
    pc = (np.asarray(pts, float) - pos) @ R
    z = np.minimum(pc[:, 2], -1e-6)
    return np.stack([W / 2 + f * pc[:, 0] / -z, H / 2 - f * pc[:, 1] / -z], 1), pc[:, 2] < -1e-3


def silhouette(kit_part, pos, rot, cam, grow=3):
    """The part's outline in the wrist image from its true pose and the true camera, grown by `grow` px."""
    m = np.zeros((H, W), np.uint8)
    pos, rot = np.asarray(pos, float), np.asarray(rot, float).reshape(3, 3)
    for piece in solids(kit_part):
        uv, ok = project(cam, pos + piece @ rot.T)
        if not ok.all():
            continue
        hull = cv2.convexHull(np.clip(uv, -2000, 2000).astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(m, hull, 1)
    if grow:
        m = cv2.dilate(m, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    return m


def rule_labels(p, K, P, arm, fxy, Rf, cp, cR):
    """What the planner's rules say about one outline, in the order plan() applies them."""
    q = dict(p)
    out = {"kind": None, "lean": None, "stands": None}
    try:
        if fxy is not None and K._mark_big_leaner(q, fxy, Rf, cp, cR, arm.cam_fovy):
            out["lean"] = q.get("lean_size")
    except Exception:
        pass
    try:
        if not q.get("lean") and hasattr(K, "_stand_size") and (s := K._stand_size(q, arm)) is not None:
            q["stands"] = s
            out["stands"] = s
    except Exception:
        pass
    def safe(f, default="?"):
        try:
            return f()
        except Exception:
            return default
    out["kind"] = safe(lambda: K._guess_kind(q), None)
    def bolt_pose():
        if q.get("lean"):
            return "leaning"
        if q.get("stands") or (hasattr(K, "_reads_standing") and K._reads_standing(q, arm)):
            return "standing"
        length, head_h = K.BOLTS[K._bolt_size(q)][:2]
        return "standing" if q["length"] < 0.62 * (length + head_h) else "lying"
    out["bolt_pose"] = safe(bolt_pose)
    out["bolt_size"] = safe(lambda: K._bolt_size(q))
    out["nut_pose"] = safe(lambda: "flat" if K._is_flat_nut(q) else ("on_edge" if K._is_edge_nut(q) else "?"))
    out["nut_size"] = safe(lambda: K._size_class(q, "nut"))
    out["washer_size"] = safe(lambda: K._size_class(q, "washer"))
    return out


def window(img, cu, cv_, size=CROP):
    """size x size window of img centred on (cu, cv_), zero where it leaves the image."""
    h, w = img.shape[:2]
    out = np.zeros((size, size) + img.shape[2:], img.dtype)
    x0, y0 = int(cu) - size // 2, int(cv_) - size // 2
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + size, w), min(y0 + size, h)
    if xb > xa and yb > ya:
        out[ya - y0:yb - y0, xa - x0:xb - x0] = img[ya:yb, xa:xb]
    return out


def extract(rgb, truth, K, P, arm, kit):
    """-> (rows, crops uint8 [n, CROP, CROP, 3], masks uint8 [n, CROP, CROP], part rows)."""
    cp, cR = arm.camera(K.LOOK_Q)
    parts, cyan = P.find_parts(rgb, cp, cR, arm.cam_fovy, z_part=0.012)
    fix = P.find_fixture_pose(cyan, cp, cR, arm.cam_fovy)
    fxy = Rf = None
    if fix is not None:
        fxy = fix[0] - K.FIX_BIAS
        c, s = math.cos(fix[1]), math.sin(fix[1])
        Rf = np.array([[c, -s], [s, c]])
    cam = truth["cam_look"]["wrist"]
    sil = []
    for q in truth["parts"]:
        m = silhouette(kit[q["part"]], q["pos"], q["rot"], cam)
        sil.append((q, m, int(silhouette(kit[q["part"]], q["pos"], q["rot"], cam, grow=0).sum())))
    rows, crops, masks = [], [], []
    seen = [0.0] * len(sil)
    for i, p in enumerate(parts):
        uv = np.asarray(p["uv"], int)
        blob = np.zeros((H, W), np.uint8)
        blob[uv[:, 1], uv[:, 0]] = 1
        n = len(uv)
        cov = [float(m[uv[:, 1], uv[:, 0]].sum()) / n for _q, m, _a in sil]
        order = np.argsort(cov)[::-1] if cov else []
        best = int(order[0]) if len(order) and cov[order[0]] >= MIN_COVER else -1
        second = float(cov[order[1]]) if len(order) > 1 else 0.0
        u0, v0, u1, v1 = uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()
        cu, cv_ = (u0 + u1) // 2, (v0 + v1) // 2
        row = {"blob": i, "cu": int(cu), "cv": int(cv_), "bw": int(u1 - u0 + 1), "bh": int(v1 - v0 + 1), "px": n,
               "length": float(p["length"]), "width": float(p["width"]), "hexness": float(p.get("hexness", 0.0)),
               "mean_r": float(p.get("mean_r", 0.0)), "xy": [float(p["xy"][0]), float(p["xy"][1])],
               "second": second, "rules": rule_labels(p, K, P, arm, fxy, Rf, cp, cR)}
        if fxy is not None:
            loc = Rf.T @ (np.asarray(p["xy"]) - fxy)
            tl = Rf.T @ (np.asarray(p["xy"]) - (fxy + Rf @ K.TRAY_OFFSET))
            row["on_fixture"] = bool(np.all(np.abs(loc) < K.FOOT_HALF + 0.012))
            row["in_tray"] = bool(abs(tl[0]) < 0.07 and abs(tl[1]) < 0.13)
        if best >= 0:
            q, m, area = sil[best]
            vis = float(m[uv[:, 1], uv[:, 0]].sum()) / max(area, 1)
            seen[best] = max(seen[best], vis)
            row.update(part=q["part"], kind=q["kind"], size=q["size"], pose=q["pose"], name=q["name"],
                       cover=float(cov[best]), vis=vis, clutter=bool(q.get("clutter")))
        else:
            row.update(part="none", kind="none", size="none", pose="none", name="", cover=float(cov[order[0]]) if len(order) else 0.0,
                       vis=0.0, clutter=False)
        rows.append(row)
        crops.append(window(rgb, cu, cv_))
        masks.append(window(blob * 255, cu, cv_))
    prow = [{"name": q["name"], "part": q["part"], "pose": q["pose"], "area": a, "seen": seen[k]}
            for k, (q, _m, a) in enumerate(sil)]
    crops = np.stack(crops) if crops else np.zeros((0, CROP, CROP, 3), np.uint8)
    masks = np.stack(masks) if masks else np.zeros((0, CROP, CROP), np.uint8)
    return rows, crops, masks, prow
