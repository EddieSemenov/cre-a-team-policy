"""The farm's episodes for the crop-classifier candidate, in an app of its own (not the main farm queue, no
mfarm slot), capped at 60 containers. Same episode code, scenes and seeds as farm/modal_farm.py; the only
additions are the model mounted as the weights snapshot (/weights/cropnet/cropnet.onnx) and results written
under tools/cropnet/out/farm/.

  cd ~/hackathons/wt/cropnet
  modal run tools/cropnet/modal_farm_cn.py --tasks <...> --seeds 0-7 --tag cnA --weights tools/cropnet/out/a
  modal run tools/cropnet/modal_farm_cn.py --tasks public --seeds 0-7 --tag cn0 --weights none     (rules only)
  RC_POLICY_FILES=~/hackathons/wt/frame/policy modal run ... --tag base --weights none             (the base tree)
"""
import json, os, sys, time
import modal

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
FARM = os.environ.get("RC_FARM", os.path.expanduser("~/hackathons/farm"))
ENGINE = os.environ.get("RC_ENGINE", os.path.expanduser("~/hackathons/rc-pack-v2/engine"))
POLICY_FILES = os.path.expanduser(os.environ.get("RC_POLICY_FILES", os.path.join(REPO, "policy")))
WEIGHTS = os.environ.get("RC_CN_WEIGHTS", "")          # a folder holding cropnet.onnx, or empty for none

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libegl1", "libgl1", "libglx-mesa0", "libgl1-mesa-dri", "libosmesa6")
    .pip_install("mujoco==4.0.1", "numpy==2.4.6", "pillow==13.0.0", "opencv-python-headless")
    .env({"MUJOCO_GL": "osmesa", "RC_SCENES": "/root/farm/scenes", "PYTHONUNBUFFERED": "1", "RC_WEIGHTS_DIR": "/weights"})
)
if modal.is_local():
    image = (
        image.add_local_dir(os.path.join(ENGINE, "rc_engine"), remote_path="/root/engine/rc_engine")
        .add_local_dir(POLICY_FILES, remote_path="/root/pol/policy")
        .add_local_dir(os.path.join(REPO, "rc_sdk"), remote_path="/root/pol/rc_sdk")
        .add_local_dir(os.path.join(FARM, "scenes"), remote_path="/root/farm/scenes")
        .add_local_file(os.path.join(FARM, "episode.py"), remote_path="/root/farm/episode.py")
        .add_local_file(os.path.join(FARM, "debugviews.py"), remote_path="/root/farm/debugviews.py")
        .add_local_file(os.path.join(FARM, "oracle.py"), remote_path="/root/farm/oracle.py")
    )
    if WEIGHTS:
        image = image.add_local_file(os.path.join(os.path.expanduser(WEIGHTS), "cropnet.onnx"), remote_path="/weights/cropnet/cropnet.onnx")

app = modal.App("rc-cropnet-farm", image=image)
vol = modal.Volume.from_name("rc-cropnet", create_if_missing=True)


# 60 containers for this session in all: two arms at once take RC_CN_CONTAINERS=30 each.
@app.function(cpu=1.0, memory=3072, timeout=300, retries=1, max_containers=int(os.environ.get("RC_CN_CONTAINERS", "60")))
def run_batch(jobs: list) -> list:
    for p in ("/root/farm", "/root/engine", "/root/pol", "/root/pol/rc_sdk"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import atexit, contextlib, io
    from episode import run_episode
    if not getattr(run_batch, "_quiet", False):
        run_batch._quiet = True
        atexit.register(lambda: os._exit(0))
    out = []
    for job in jobs:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r = run_episode(job)
        text = buf.getvalue()
        r["cn_loaded"] = "crop classifier: loaded" in text if "crop classifier:" in text else None
        r["cn_changes"] = []                     # per plan: what the classifier relabelled (rules' kind, size -> its kind, size, pose, p)
        for l in text.splitlines():
            k = l.find("'cn': [(")
            if k >= 0:
                r["cn_changes"].append(l[k + 6:l.find(")]", k) + 2][:400])
        out.append(r)
    return out


@app.function(cpu=1.0, memory=4096, timeout=3600, volumes={"/vol": vol}, max_containers=2)
def drive(batches: list, tag: str) -> dict:
    """Runs the whole batch from inside Modal and writes rc-cropnet:/farm/<tag>.jsonl, so a run launched with
    `modal run --detach` finishes and keeps its results when the launching machine loses its connection."""
    results, failed = [], 0
    for rs in run_batch.map(batches, order_outputs=False, return_exceptions=True):
        if isinstance(rs, Exception):
            failed += 1
            continue
        results += rs
    os.makedirs("/vol/farm", exist_ok=True)
    with open(f"/vol/farm/{tag}.jsonl", "w") as f:
        for r in results:
            r.pop("frames", None)
            f.write(json.dumps(r) + "\n")
    vol.commit()
    return {"episodes": len(results), "failed_batches": failed, "completed": sum(bool(r.get("success")) for r in results)}


@app.local_entrypoint()
def main(tasks: str = "", seeds: str = "0-7", profiles: str = "public,eval", sets: str = "", tag: str = "", batch: int = 3):
    """Launch detached and collect afterwards:
      modal run --detach tools/cropnet/modal_farm_cn.py --tasks ... --tag X
      modal volume get rc-cropnet farm/X.jsonl tools/cropnet/out/farm/X.jsonl"""
    sys.path.insert(0, FARM)
    from farm import expand_tasks, make_jobs, parse_seeds, parse_set
    jobs = make_jobs(expand_tasks(tasks), parse_seeds(seeds), profiles.split(","), parse_set([s for s in sets.split(";") if s]),
                     tag, frames=False, states="none")
    batches = [jobs[i:i + batch] for i in range(0, len(jobs), batch)]
    print(f"policy files: {POLICY_FILES}; weights: {WEIGHTS or 'none'}")
    print(f"{len(jobs)} episodes in {len(batches)} batches -> rc-cropnet:/farm/{tag}.jsonl", flush=True)
    print(drive.remote(batches, tag), flush=True)
