"""The same load, timing and parity check as modal_image.py, in the farm's image (its unpinned
opencv-python-headless is newer than the contest image's 4.13.0): does the farm run the same model?

  modal run tools/cropnet/modal_farmcv.py --run a"""
import json, os
import modal

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("libegl1", "libgl1", "libglx-mesa0", "libgl1-mesa-dri", "libosmesa6")
         .pip_install("mujoco==4.0.1", "numpy==2.4.6", "pillow==13.0.0", "opencv-python-headless"))
if modal.is_local():
    image = image.add_local_file(os.path.join(REPO, "policy", "cropnet.py"), remote_path="/root/repo/policy/cropnet.py") \
                 .add_local_file(os.path.join(HERE, "bench.py"), remote_path="/root/repo/tools/bench.py")
app = modal.App("rc-cropnet-image", image=image)
vol = modal.Volume.from_name("rc-cropnet")


@app.function(cpu=1.0, memory=3072, timeout=600, volumes={"/vol": vol}, max_containers=1)
def check(run: str) -> dict:
    import sys
    sys.path.insert(0, "/root/repo/tools")
    import bench
    return bench.bench(f"/vol/models/{run}/cropnet.onnx", f"/vol/models/{run}/parity.npz", "/root/repo")


@app.local_entrypoint()
def main(run: str = "a"):
    r = check.remote(run)
    print(json.dumps(r, indent=1))
    json.dump(r, open(os.path.join(HERE, "out", run, "bench_farm_image.json"), "w"), indent=1)
