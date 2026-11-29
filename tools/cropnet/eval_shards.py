"""Score an exported model on shards it was not trained on, on the CPU through the policy's own reader
(policy/cropnet.py, cv2.dnn), and print the report tables for a subset.

  ~/hackathons/rc-image-venv/bin/python tools/cropnet/eval_shards.py --run a --tag ep1 [--get]

--get first downloads rc-cropnet:/shards/<tag> to tools/cropnet/data/<tag>/shards. Writes
tools/cropnet/out/<run>/eval_<tag>.md with three sections: all crops, first looks, later looks (mid-episode)."""
import argparse, glob, importlib.util, json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import report as R
ap = argparse.ArgumentParser()
ap.add_argument("--run", default="a"); ap.add_argument("--tag", default="ep1"); ap.add_argument("--get", action="store_true")
ap.add_argument("--only-held", action="store_true", help="only episodes of the held-out 15% (for a model trained on this tag)")
a = ap.parse_args()
d = os.path.join(HERE, "data", a.tag, "shards")
if a.get:                                   # rc-cropnet:/shards/<tag>/ -> data/<tag>/shards/
    tmp = os.path.join(os.path.dirname(d), "dl")
    os.makedirs(tmp, exist_ok=True)
    subprocess.run(["modal", "volume", "get", "--force", "rc-cropnet", f"shards/{a.tag}/", tmp + "/"], check=True)
    os.replace(os.path.join(tmp, a.tag), d)
    os.rmdir(tmp)
spec = importlib.util.spec_from_file_location("cropnet_policy", os.path.join(REPO, "policy", "cropnet.py"))
cn = importlib.util.module_from_spec(spec); spec.loader.exec_module(cn)
net = cn.CropNet(os.path.join(HERE, "out", a.run, "cropnet.onnx"))
import hashlib
held = lambda g: int(hashlib.md5(g.encode()).hexdigest()[:8], 16) % 100 < 15
rows, logits = [], []
for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
    z = np.load(f)
    rs = json.loads(str(z["rows"]))
    for r, c, m in zip(rs, z["crops"], z["masks"]):
        if a.only_held and not held(r.get("group", r["scene"])):
            continue
        logits.append(net.forward(cn.CropNet.make_input(c[8:56, 8:56], m[8:56, 8:56], r["cu"], r["cv"])).copy())
        rows.append(r)
logits = np.stack(logits)
out = os.path.join(HERE, "out", a.run)
np.savez_compressed(os.path.join(out, f"eval_{a.tag}{'_held' if a.only_held else ''}.npz"), logits=logits,
                    scene=np.array([r["scene"] for r in rows]), blob=np.array([r["blob"] for r in rows]))
lines = [f"# Model `{a.run}` on `{a.tag}` crops ({'held-out episodes only' if a.only_held else 'none of them trained on'}): every look of real episodes\n"]
stats = {}
for name, sel in (("All looks", lambda r: True), ("First look of the episode", lambda r: r.get("look", 0) == 0),
                  ("Later looks (mid-episode: after a pick, knock, lay-down, stand-up or drop)", lambda r: r.get("look", 0) >= 1)):
    idx = [i for i, r in enumerate(rows) if sel(r)]
    if idx:
        stats[name] = R.evaluate([rows[i] for i in idx], logits[idx], name, lines)
open(os.path.join(out, f"eval_{a.tag}{'_held' if a.only_held else ''}.md"), "w").write("\n".join(lines) + "\n")
json.dump(stats, open(os.path.join(out, f"eval_{a.tag}{'_held' if a.only_held else ''}.json"), "w"), indent=1)
for k, v in stats.items():
    print(f"{k}: n={v['n']} of a kit part {v['real']} | identity rules {100*v['rules_strict']:.1f}% model {100*v['model_strict']:.1f}% | "
          f"size given kind rules {100*v['rules_given']:.1f}% model {100*v['model_given']:.1f}% | pose rules {100*v['rules_pose_strict']:.1f}% model {100*v['model_pose_strict']:.1f}%")
