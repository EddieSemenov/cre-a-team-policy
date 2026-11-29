"""A second test set from the farm's look scenes (farm/results/lookdata*: real task layouts with truth):
the same crops and labels as the training data, never trained on.

  ~/hackathons/rc-pack-v2/engine/.venv/bin/python tools/cropnet/local_look.py
  modal volume put rc-cropnet tools/cropnet/data/look/look.npz shards/look/look.npz
"""
import glob, json, os, sys
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
FARM = os.environ.get("RC_FARM", os.path.expanduser("~/hackathons/farm"))
sys.path[:0] = [REPO, HERE, os.environ.get("RC_ENGINE", os.path.expanduser("~/hackathons/rc-pack-v2/engine"))]
from policy.kin import Arm
from policy import perception as P, picker as K
import crops as C
from rc_engine.tasks.tabletop import KIT

arm = Arm(os.path.join(REPO, "policy", "arm.json"))
rows, crops, masks, prows = [], [], [], []
for d in sorted(glob.glob(os.path.join(FARM, "results", "lookdata*", "*"))):
    if not (os.path.exists(d + "/truth.json") and os.path.exists(d + "/look_wrist.jpg")):
        continue
    t = json.load(open(d + "/truth.json"))
    if "wrist" not in t.get("cam_look", {}):
        continue
    for q in t["parts"]:
        q["pose"] = C.state_of(q["kind"], q["rot"])
    rgb = cv2.cvtColor(cv2.imread(d + "/look_wrist.jpg"), cv2.COLOR_BGR2RGB)
    r, c, m, pr = C.extract(rgb, t, K, P, arm, KIT)
    key = os.path.basename(os.path.dirname(d)) + "/" + os.path.basename(d)
    for x in r:
        x.update(scene=key, task=t["task"], seed=t["seed"], profile=t["profile"])
    for x in pr:
        x.update(scene=key, profile=t["profile"])
    rows += r; prows += pr; crops.append(c); masks.append(m)
out = os.path.join(HERE, "data", "look")
os.makedirs(out, exist_ok=True)
np.savez_compressed(os.path.join(out, "look.npz"), crops=np.concatenate(crops), masks=np.concatenate(masks), rows=np.array(json.dumps(rows)))
with open(os.path.join(out, "rows.jsonl"), "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in rows)
with open(os.path.join(out, "parts.jsonl"), "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in prows)
print(len(rows), "crops from", len({r["scene"] for r in rows}), "scenes ->", out)
