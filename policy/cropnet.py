"""A second opinion on what an outline is: a small CNN on a crop of the look image, run with cv2.dnn on the CPU.

The model file is `cropnet/cropnet.onnx` in the weights snapshot (RC_WEIGHTS_DIR, else /weights). It is trained
offline on look images of random scenes with the truth beside them (tools/cropnet). When the file is missing
or does not load, `load()` returns None and the planner's rules stand alone.

Input [1, 6, 96, 96] float32: RGB / 255 of the 48 x 48 window round the outline's bounding-box centre scaled x2,
the outline's own pixels in that window, and two constant planes with the window centre's column / 640 and
row / 360 (where a part is in the look image tells its distance from the camera, so its scale).
Output [1, 20]: 14 part logits (PARTS), 6 pose logits (POSES).
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
import cv2

PARTS = ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30",
         "nut_m36", "washer_m12", "washer_m16", "washer_m20", "washer_m33", "none"]
POSES = ["lying", "standing", "leaning", "on_edge", "flat", "none"]
FOV, NET = 48, 96
FILE = "cropnet/cropnet.onnx"


def _softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


class CropNet:
    def __init__(self, path):
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        y = self.forward(np.zeros((1, 6, NET, NET), np.float32))      # fail here, not in the middle of an episode
        if y.shape != (20,) or not np.isfinite(y).all():
            raise ValueError(f"unexpected model output {y.shape}")

    def forward(self, x):
        self.net.setInput(x)
        return np.asarray(self.net.forward(), np.float32).reshape(-1)

    @staticmethod
    def make_input(win_rgb, win_mask, cu, cv_):
        """48 x 48 RGB uint8 window and 0/1 mask of the outline, and the window centre in the image."""
        x = np.empty((1, 6, NET, NET), np.float32)
        rgb = cv2.resize(win_rgb.astype(np.float32) / 255.0, (NET, NET), interpolation=cv2.INTER_LINEAR)
        x[0, :3] = rgb.transpose(2, 0, 1)
        x[0, 3] = cv2.resize((win_mask > 0).astype(np.float32), (NET, NET), interpolation=cv2.INTER_LINEAR)
        x[0, 4] = cu / 640.0
        x[0, 5] = cv_ / 360.0
        return x

    def read(self, rgb, uv):
        """rgb: the look image (H, W, 3) uint8. uv: the outline's pixels (N, 2) as (column, row).
        -> {"part", "p", "pose", "p_pose", "kind", "size"}; kind and size are None for "none"."""
        uv = np.asarray(uv, int)
        h, w = rgb.shape[:2]
        cu = (int(uv[:, 0].min()) + int(uv[:, 0].max())) // 2
        cv_ = (int(uv[:, 1].min()) + int(uv[:, 1].max())) // 2
        x0, y0 = cu - FOV // 2, cv_ - FOV // 2
        win = np.zeros((FOV, FOV, 3), np.uint8)
        mask = np.zeros((FOV, FOV), np.uint8)
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + FOV, w), min(y0 + FOV, h)
        if xb > xa and yb > ya:
            win[ya - y0:yb - y0, xa - x0:xb - x0] = rgb[ya:yb, xa:xb]
        k = (uv[:, 0] >= x0) & (uv[:, 0] < x0 + FOV) & (uv[:, 1] >= y0) & (uv[:, 1] < y0 + FOV)
        mask[uv[k, 1] - y0, uv[k, 0] - x0] = 1
        y = self.forward(self.make_input(win, mask, cu, cv_))
        pp, po = _softmax(y[:14]), _softmax(y[14:])
        i, j = int(pp.argmax()), int(po.argmax())
        part = PARTS[i]
        kind, size = (None, None) if part == "none" else (part.split("_")[0], part.split("_")[1].split("x")[0])
        return {"part": part, "p": float(pp[i]), "pose": POSES[j], "p_pose": float(po[j]), "kind": kind, "size": size}


def load():
    """The classifier, or None when the model file is missing or does not load (the rules then stand alone)."""
    try:
        for root in (os.environ.get("RC_WEIGHTS_DIR"), "/weights"):
            if root and (Path(root) / FILE).is_file():
                return CropNet(Path(root) / FILE)
    except Exception as exc:
        print(f"[picker] crop classifier not loaded: {exc!r}", flush=True)
    return None
