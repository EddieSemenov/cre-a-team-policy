"""Crop data on Modal: random look scenes in both profiles, cut into labelled crops (collect.py, crops.py).
A separate app from the farm, capped at 50 containers (the session's limit is 60).

  cd ~/hackathons/wt/cropnet && modal run tools/cropnet/modal_data.py --seeds 13 --tag v1

Each container call renders one task's scenes for one profile and writes one shard to the volume
`rc-cropnet` (/shards/<tag>/<task>-<profile>.npz: crops, masks, rows as JSON); the rows (labels, no pixels)
also come back and are written to tools/cropnet/data/<tag>/rows.jsonl for analysis here.
"""
import json, os, sys, time
import modal

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
ENGINE = os.environ.get("RC_ENGINE", os.path.expanduser("~/hackathons/rc-pack-v2/engine"))

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libegl1", "libgl1", "libglx-mesa0", "libgl1-mesa-dri", "libosmesa6")
    .pip_install("mujoco==4.0.1", "numpy==2.4.6", "pillow==13.0.0", "opencv-python-headless")
    .env({"MUJOCO_GL": "osmesa", "RC_SCENES": "/root/cropnet/scenes", "PYTHONUNBUFFERED": "1"})
)
if modal.is_local():
    image = (
        image.add_local_dir(os.path.join(ENGINE, "rc_engine"), remote_path="/root/engine/rc_engine")
        .add_local_dir(os.path.join(REPO, "policy"), remote_path="/root/pol/policy")
        .add_local_dir(os.path.join(REPO, "rc_sdk"), remote_path="/root/pol/rc_sdk")
        .add_local_dir(os.path.join(HERE, "scenes"), remote_path="/root/cropnet/scenes")
        .add_local_file(os.path.join(HERE, "collect.py"), remote_path="/root/cropnet/collect.py")
        .add_local_file(os.path.join(HERE, "crops.py"), remote_path="/root/cropnet/crops.py")
    )

app = modal.App("rc-cropnet-data", image=image)
vol = modal.Volume.from_name("rc-cropnet", create_if_missing=True)


@app.function(cpu=1.0, memory=4096, timeout=1500, retries=1, max_containers=50, volumes={"/vol": vol})
def collect_batch(job: dict) -> dict:
    for p in ("/root/cropnet", "/root/engine", "/root/pol", "/root/pol/rc_sdk"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import atexit, contextlib, io
    import numpy as np
    import collect
    if not getattr(collect_batch, "_quiet", False):
        collect_batch._quiet = True
        atexit.register(lambda: os._exit(0))
    rows, crops, masks, prows, bad = [], [], [], [], []
    for seed in job["seeds"]:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                r, c, m, pr, _rgb = collect.scene(job["task"], seed, job["profile"])
        except Exception as exc:
            bad.append(f"{job['task']}-{seed}-{job['profile']}: {exc!r}"[:200])
            continue
        rows += r; prows += pr
        crops.append(c); masks.append(m)
    name = f"{job['task']}-{job['profile']}"
    if rows:
        d = f"/vol/shards/{job['tag']}"
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(f"{d}/{name}.npz", crops=np.concatenate(crops), masks=np.concatenate(masks),
                            rows=np.array(json.dumps(rows)))
        vol.commit()
    return {"name": name, "rows": rows, "parts": prows, "bad": bad}


@app.local_entrypoint()
def main(seeds: int = 13, tag: str = "v1", tasks: int = 0, first_seed: int = 0):
    ids = [t["task_id"] for t in json.load(open(os.path.join(HERE, "scenes", "cropnet.json")))["tasks"]]
    if tasks:
        ids = ids[:tasks]
    # public and eval scenes of a task use different seeds: twice the layouts
    jobs = [{"task": t, "profile": p, "tag": tag,
             "seeds": list(range(first_seed + k * seeds, first_seed + (k + 1) * seeds))}
            for t in ids for k, p in enumerate(("public", "eval"))]
    out = os.path.join(HERE, "data", tag)
    os.makedirs(out, exist_ok=True)
    print(f"{len(jobs)} calls, {len(jobs) * seeds} scenes -> volume rc-cropnet:/shards/{tag}, rows -> {out}", flush=True)
    t0, n, nb, bad = time.time(), 0, 0, 0
    with open(os.path.join(out, "rows.jsonl"), "a") as fr, open(os.path.join(out, "parts.jsonl"), "a") as fp:
        for i, r in enumerate(collect_batch.map(jobs, order_outputs=False, return_exceptions=True), 1):
            if isinstance(r, Exception):
                bad += 1; print("  call failed:", repr(r)[:200], flush=True); continue
            for row in r["rows"]:
                fr.write(json.dumps(row) + "\n")
            for row in r["parts"]:
                fp.write(json.dumps(row) + "\n")
            n += len(r["rows"]); nb += len(r["bad"])
            for b in r["bad"][:2]:
                print("  scene failed:", b, flush=True)
            if i % 40 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} calls, {n} crops, {nb} scenes failed, {time.time() - t0:.0f}s", flush=True)
    print(f"done: {n} crops, {bad} calls failed, {nb} scenes failed, {time.time() - t0:.0f}s")
