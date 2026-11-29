"""Does cv2.dnn load and run the classifier inside the published contest runtime image?

  cd ~/hackathons/wt/cropnet && modal run tools/cropnet/modal_image.py --run a

Runs tools/cropnet/bench.py in `ghcr.io/lucasucal/rc-policy:v13` (rc-pack-v2/runtime/release.json) on a
2-CPU container with no GPU and no network, reading the model from volume `rc-cropnet`:/models/<run>/."""
import json, os
import modal

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
image = modal.Image.from_registry("ghcr.io/lucasucal/rc-policy:v13").entrypoint([])
if modal.is_local():
    image = image.add_local_file(os.path.join(REPO, "policy", "cropnet.py"), remote_path="/root/repo/policy/cropnet.py") \
                 .add_local_file(os.path.join(HERE, "bench.py"), remote_path="/root/repo/tools/bench.py")
app = modal.App("rc-cropnet-image", image=image)
vol = modal.Volume.from_name("rc-cropnet")


@app.function(cpu=2.0, memory=4096, timeout=900, volumes={"/vol": vol}, block_network=True, max_containers=1)
def check(run: str) -> dict:
    import sys
    sys.path.insert(0, "/root/repo/tools")
    import bench
    d = f"/vol/models/{run}"
    if not os.path.exists(f"{d}/cropnet.onnx"):          # no model yet: only what the image holds
        import cv2, numpy
        return {"cv2": cv2.__version__, "numpy": numpy.__version__, "python": sys.version.split()[0], "dnn": hasattr(cv2, "dnn"),
                "build": [l for l in cv2.getBuildInformation().splitlines() if "DNN" in l.upper() or "Protobuf" in l][:8]}
    out = {"default": bench.bench(f"{d}/cropnet.onnx", f"{d}/parity.npz", "/root/repo")}
    out["one_thread"] = bench.bench(f"{d}/cropnet.onnx", f"{d}/parity.npz", "/root/repo", threads=1)
    return out


@app.local_entrypoint()
def main(run: str = "a"):
    r = check.remote(run)
    print(json.dumps(r, indent=1))
    os.makedirs(os.path.join(HERE, "out", run), exist_ok=True)
    json.dump(r, open(os.path.join(HERE, "out", run, "bench_image.json"), "w"), indent=1)
