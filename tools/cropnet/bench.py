"""Load and timing check of the exported classifier through the policy's own module (policy/cropnet.py, cv2.dnn).

  ~/hackathons/rc-image-venv/bin/python tools/cropnet/bench.py --run a        the image's packages, this machine
  modal run tools/cropnet/modal_image.py --run a                              the published runtime image itself

Reports the cv2 / numpy versions, the load time (read the file and one forward), the time per crop for the
network alone and for a whole `read()` (window, mask, resize, forward, softmax), and the largest difference
from the torch outputs saved at export (parity.npz)."""
import argparse, json, os, sys, time
import numpy as np


def bench(onnx_path, parity_path, repo, threads=None):
    sys.path.insert(0, repo)
    import cv2
    if threads is not None:
        cv2.setNumThreads(threads)
    import importlib.util
    spec = importlib.util.spec_from_file_location("cropnet_policy", os.path.join(repo, "policy", "cropnet.py"))
    cn = importlib.util.module_from_spec(spec); spec.loader.exec_module(cn)
    out = {"cv2": cv2.__version__, "numpy": np.__version__, "python": sys.version.split()[0], "threads": cv2.getNumThreads(),
           "cpus": os.cpu_count(), "dnn": hasattr(cv2, "dnn")}
    t = time.perf_counter(); net = cn.CropNet(onnx_path); out["load_ms"] = round(1000 * (time.perf_counter() - t), 1)
    t = time.perf_counter(); cn.CropNet(onnx_path); out["load_again_ms"] = round(1000 * (time.perf_counter() - t), 1)
    z = np.load(parity_path)
    x, y = z["x"], z["y"]
    got = np.stack([net.forward(x[i:i + 1]) for i in range(len(x))])
    out["max_diff_vs_torch"] = float(np.abs(got - y).max())
    out["same_part"] = int((got[:, :14].argmax(1) == y[:, :14].argmax(1)).sum()); out["same_pose"] = int((got[:, 14:].argmax(1) == y[:, 14:].argmax(1)).sum())
    out["n_parity"] = len(x)
    ts = []
    for k in range(300):
        t = time.perf_counter(); net.forward(x[k % len(x):k % len(x) + 1]); ts.append(time.perf_counter() - t)
    out["forward_ms_median"] = round(1000 * float(np.median(ts)), 2); out["forward_ms_p99"] = round(1000 * float(np.percentile(ts, 99)), 2)
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
    uv = np.stack(np.meshgrid(np.arange(300, 330), np.arange(100, 115)), -1).reshape(-1, 2)
    ts = []
    for k in range(300):
        t = time.perf_counter(); r = net.read(rgb, uv); ts.append(time.perf_counter() - t)
    out["read_ms_median"] = round(1000 * float(np.median(ts)), 2); out["read_ms_p99"] = round(1000 * float(np.percentile(ts, 99)), 2)
    out["read_example"] = r
    return out


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="a"); ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    d = os.path.join(here, "out", a.run)
    r = bench(os.path.join(d, "cropnet.onnx"), os.path.join(d, "parity.npz"), os.path.dirname(os.path.dirname(here)), a.threads)
    print(json.dumps(r, indent=1))
    json.dump(r, open(os.path.join(d, f"bench_local{'' if a.threads is None else '_t%d' % a.threads}.json"), "w"), indent=1)
