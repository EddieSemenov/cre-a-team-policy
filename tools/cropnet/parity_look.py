"""End-to-end check of the policy's reader: for every crop of the farm's look scenes, run policy/cropnet.py
(`CropNet.read` on the full look image and the outline's pixels: numpy + cv2.dnn) and compare its label with
the training side's (torch on the GPU, preds.npz). Run with the image's packages:

  ~/hackathons/rc-image-venv/bin/python tools/cropnet/parity_look.py --run a
"""
import argparse, glob, json, os, sys, time
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
FARM = os.environ.get("RC_FARM", os.path.expanduser("~/hackathons/farm"))
sys.path.insert(0, REPO)
ap = argparse.ArgumentParser(); ap.add_argument("--run", default="a"); a = ap.parse_args()
import importlib.util
spec = importlib.util.spec_from_file_location("cropnet_policy", os.path.join(REPO, "policy", "cropnet.py"))
cn = importlib.util.module_from_spec(spec); spec.loader.exec_module(cn)
out = os.path.join(HERE, "out", a.run)
net = cn.CropNet(os.path.join(out, "cropnet.onnx"))
z = np.load(os.path.join(out, "preds.npz"))
ref = {(s, int(b)): l for s, b, l in zip(z["extra_scene"], z["extra_blob"], z["extra_logits"])}
d = np.load(os.path.join(HERE, "data", "look", "look.npz"))
rows = json.loads(str(d["rows"])); masks = d["masks"]
n = same_part = same_pose = 0; worst = 0.0; t0 = time.time(); img = {}
for r, m in zip(rows, masks):
    if max(r["bw"], r["bh"]) > 60:
        continue                                   # the saved mask window does not hold the whole outline
    if r["scene"] not in img:
        img = {r["scene"]: cv2.cvtColor(cv2.imread(os.path.join(FARM, "results", r["scene"], "look_wrist.jpg")), cv2.COLOR_BGR2RGB)}
    ys, xs = np.nonzero(m)
    uv = np.stack([xs + r["cu"] - 32, ys + r["cv"] - 32], 1)
    got = net.read(img[r["scene"]], uv)
    l = ref[(r["scene"], r["blob"])]
    e = np.exp(l[:14] - l[:14].max()); p = e / e.sum()
    n += 1
    same_part += got["part"] == cn.PARTS[int(l[:14].argmax())]
    same_pose += got["pose"] == cn.POSES[int(l[14:].argmax())]
    worst = max(worst, abs(got["p"] - float(p.max())) if got["part"] == cn.PARTS[int(l[:14].argmax())] else 1.0)
res = {"crops": n, "same_part": int(same_part), "same_pose": int(same_pose), "largest_probability_difference_same_label": round(worst, 4),
       "cv2": cv2.__version__, "ms_per_crop_with_image_io": round(1000 * (time.time() - t0) / max(n, 1), 2)}
print(json.dumps(res)); json.dump(res, open(os.path.join(out, "parity_look.json"), "w"), indent=1)
