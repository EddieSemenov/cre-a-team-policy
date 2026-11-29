"""Crops from every look of real episodes (not only the first): after a knock, a lay-down, a stand-up or a
dropped part the outlines are ones the start scenes never show. Runs the farm's own episode code with the
policy of this tree and, at each call of the planner, cuts the look image into labelled crops with the truth
of that moment (collect.truth_of, crops.extract). Half the episodes run with the classifier on (even seeds),
half with the rules alone (odd seeds), so both ways of getting into odd states are in the data.

  cd ~/hackathons/wt/cropnet
  RC_CN_WEIGHTS=tools/cropnet/out/a modal run tools/cropnet/modal_data_ep.py --seeds 100-105 --tag ep1

Shards: volume rc-cropnet:/shards/<tag>/<task>-<seed>-<profile>.npz; rows also to tools/cropnet/data/<tag>/.
Seeds 100 and up only: the farm's comparison seeds (0-7) and its held-out seeds (10-29) are never used.
"""
import json, os, sys, time
import modal

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
FARM = os.environ.get("RC_FARM", os.path.expanduser("~/hackathons/farm"))
ENGINE = os.environ.get("RC_ENGINE", os.path.expanduser("~/hackathons/rc-pack-v2/engine"))
WEIGHTS = os.environ.get("RC_CN_WEIGHTS", "")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libegl1", "libgl1", "libglx-mesa0", "libgl1-mesa-dri", "libosmesa6")
    .pip_install("mujoco==4.0.1", "numpy==2.4.6", "pillow==13.0.0", "opencv-python-headless")
    .env({"MUJOCO_GL": "osmesa", "RC_SCENES": "/root/farm/scenes", "PYTHONUNBUFFERED": "1", "RC_WEIGHTS_DIR": "/weights"})
)
if modal.is_local():
    image = (
        image.add_local_dir(os.path.join(ENGINE, "rc_engine"), remote_path="/root/engine/rc_engine")
        .add_local_dir(os.path.join(REPO, "policy"), remote_path="/root/pol/policy")
        .add_local_dir(os.path.join(REPO, "rc_sdk"), remote_path="/root/pol/rc_sdk")
        .add_local_dir(os.path.join(FARM, "scenes"), remote_path="/root/farm/scenes")
        .add_local_file(os.path.join(FARM, "episode.py"), remote_path="/root/farm/episode.py")
        .add_local_file(os.path.join(FARM, "debugviews.py"), remote_path="/root/farm/debugviews.py")
        .add_local_file(os.path.join(FARM, "oracle.py"), remote_path="/root/farm/oracle.py")
        .add_local_file(os.path.join(HERE, "collect.py"), remote_path="/root/cropnet/collect.py")
        .add_local_file(os.path.join(HERE, "crops.py"), remote_path="/root/cropnet/crops.py")
    )
    if WEIGHTS:
        image = image.add_local_file(os.path.join(os.path.expanduser(WEIGHTS), "cropnet.onnx"), remote_path="/weights/cropnet/cropnet.onnx")

app = modal.App("rc-cropnet-data", image=image)
vol = modal.Volume.from_name("rc-cropnet", create_if_missing=True)


@app.function(cpu=1.0, memory=4096, timeout=900, retries=1, max_containers=60, volumes={"/vol": vol})
def collect_eps(jobs: list) -> dict:
    for p in ("/root/cropnet", "/root/farm", "/root/engine", "/root/pol", "/root/pol/rc_sdk"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import atexit, contextlib, io
    import numpy as np
    import episode, collect, crops as C
    from policy import picker as K, perception as P
    from policy.kin import Arm
    from rc_engine.tasks.tabletop import KIT
    if not getattr(collect_eps, "_quiet", False):
        collect_eps._quiet = True
        atexit.register(lambda: os._exit(0))
        collect_eps._orig = K.Planner.plan
    arm = Arm(os.path.join(os.path.dirname(K.__file__), "arm.json"))
    cur = {}

    def plan(self, rgb, instruction):
        try:                                    # the truth of this moment, before the planner touches anything
            e = episode._ENVS.get(cur["task"])
            if e is not None and cur["looks"] < 12:
                r, c, m, pr = C.extract(rgb, collect.truth_of(e), K, P, arm, KIT)
                key = f"{cur['task']}-{cur['seed']}-{cur['profile']}"
                for x in r:
                    x.update(scene=f"{key}#{cur['looks']}", group=key, task=cur["task"], seed=cur["seed"], profile=cur["profile"],
                             look=cur["looks"], with_model=cur["with_model"])
                cur["rows"] += r; cur["crops"].append(c); cur["masks"].append(m)
                cur["looks"] += 1
        except Exception as exc:
            cur["bad"].append(repr(exc)[:160])
        return collect_eps._orig(self, rgb, instruction)

    K.Planner.plan = plan
    out = {"rows": [], "bad": [], "episodes": []}
    for job in jobs:
        cur.update(task=job["task"], seed=job["seed"], profile=job["profile"], looks=0, rows=[], crops=[], masks=[], bad=[],
                   with_model=not job["overrides"])
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                res = episode.run_episode(job)
            out["episodes"].append({"task": job["task"], "seed": job["seed"], "profile": job["profile"], "label": res.get("label"),
                                    "success": res.get("success"), "steps": res.get("steps"), "looks": cur["looks"]})
        except Exception as exc:
            cur["bad"].append(repr(exc)[:160])
        out["bad"] += cur["bad"]
        if cur["rows"]:
            d = f"/vol/shards/{job['tag']}"
            os.makedirs(d, exist_ok=True)
            np.savez_compressed(f"{d}/{job['task']}-{job['seed']}-{job['profile']}.npz", crops=np.concatenate(cur["crops"]),
                                masks=np.concatenate(cur["masks"]), rows=np.array(json.dumps(cur["rows"])))
            out["rows"] += cur["rows"]
    K.Planner.plan = collect_eps._orig
    vol.commit()
    return out


@app.local_entrypoint()
def main(seeds: str = "100-105", tag: str = "ep1", tasks: str = "all,matrix,sweep,clut,wob,nutk,h2t,h2s,h1,h2p,h4w,h4b", batch: int = 3):
    sys.path.insert(0, FARM)
    from farm import expand_tasks, parse_seeds
    ids = list(dict.fromkeys(expand_tasks(tasks)))
    jobs = [{"task": t, "seed": s, "profile": p, "overrides": {} if s % 2 == 0 else {"CN_SURE": 2.0}, "tag": tag, "maxsteps": 1200,
             "frames": False, "states": "none", "oracle": False}
            for t in ids for p in ("public", "eval") for s in parse_seeds(seeds)]
    batches = [jobs[i:i + batch] for i in range(0, len(jobs), batch)]
    out = os.path.join(HERE, "data", tag)
    os.makedirs(out, exist_ok=True)
    print(f"{len(ids)} tasks, {len(jobs)} episodes in {len(batches)} calls; weights: {WEIGHTS or 'none'}", flush=True)
    t0, n, nb, ne, ok = time.time(), 0, 0, 0, 0
    with open(os.path.join(out, "rows.jsonl"), "a") as fr, open(os.path.join(out, "episodes.jsonl"), "a") as fe:
        for i, r in enumerate(collect_eps.map(batches, order_outputs=False, return_exceptions=True), 1):
            if isinstance(r, Exception):
                print("  call failed:", repr(r)[:200], flush=True); continue
            for row in r["rows"]:
                fr.write(json.dumps(row) + "\n")
            for ep in r["episodes"]:
                fe.write(json.dumps(ep) + "\n"); ne += 1; ok += bool(ep["success"])
            n += len(r["rows"]); nb += len(r["bad"])
            for b in r["bad"][:1]:
                print("  problem:", b, flush=True)
            if i % 40 == 0 or i == len(batches):
                print(f"  {i}/{len(batches)} calls, {ne} episodes ({ok} completed), {n} crops, {nb} problems, {time.time() - t0:.0f}s", flush=True)
    print(f"done: {n} crops from {ne} episodes, {time.time() - t0:.0f}s")
