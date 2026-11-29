"""Train the crop classifier on a Modal GPU from the shards on volume `rc-cropnet`, export it to ONNX.

  cd ~/hackathons/wt/cropnet && modal run tools/cropnet/modal_train.py --tag v1 --run a

Reads /shards/<tag>/*.npz (and /shards/<extra>/*.npz as a second test set that is never trained on), holds out
15% of the scenes, trains, and writes to the volume /models/<run>/ and back to tools/cropnet/out/<run>/:
  cropnet.onnx       one input [1, 6, 96, 96] (RGB/255, blob mask, centre u/640, centre v/360), one output
                     [1, 20]: 14 part logits (crops.PARTS) then 6 pose logits (crops.POSES)
  preds.npz          logits for every held-out and extra-set crop with its scene and blob index
  train.json         the training log and the split
report.py turns preds.npz and rows.jsonl into the accuracy tables and the comparison with the rules.
"""
import json, os, sys, time
import modal

HERE = os.path.dirname(os.path.abspath(__file__))
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", "numpy<2.3", "onnx==1.17.0", "onnxruntime==1.20.1", "opencv-python-headless==4.10.0.84"))
if modal.is_local():
    image = image.add_local_file(os.path.join(HERE, "crops.py"), remote_path="/root/cropnet/crops.py") \
                 .add_local_file(os.path.join(HERE, "net.py"), remote_path="/root/cropnet/net.py")
app = modal.App("rc-cropnet-train", image=image)
vol = modal.Volume.from_name("rc-cropnet", create_if_missing=True)


def held_out(scene: str) -> bool:
    import hashlib
    return int(hashlib.md5(scene.encode()).hexdigest()[:8], 16) % 100 < 15


@app.function(gpu="A10G", cpu=4, memory=24576, timeout=3600, volumes={"/vol": vol}, max_containers=2)
def train(tag: str, run: str, extra: str = "", epochs: int = 40, width: int = 32, seed: int = 0) -> dict:
    sys.path.insert(0, "/root/cropnet")
    import glob
    import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
    import crops as C
    from net import CropNet, batch_input
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cuda"

    def load(t):
        cs, ms, rows = [], [], []
        for f in sorted(glob.glob(f"/vol/shards/{t}/*.npz")):
            z = np.load(f)
            cs.append(z["crops"]); ms.append(z["masks"]); rows += json.loads(str(z["rows"]))
        return np.concatenate(cs), np.concatenate(ms), rows

    def targets(rows):
        pose = lambda r: {"head_up": "lying"}.get(r["pose"], r["pose"])
        return (torch.tensor([C.PARTS.index(r["part"]) for r in rows]), torch.tensor([C.POSES.index(pose(r)) for r in rows]),
                torch.tensor([[r["cu"], r["cv"]] for r in rows], dtype=torch.float32))

    t0 = time.time()
    cs, ms, rows = [], [], []
    for t in tag.split(","):
        c, m, r = load(t)
        for x in r:
            x["tag"] = t
        cs.append(c); ms.append(m); rows += r
    crops, masks = np.concatenate(cs), np.concatenate(ms)
    del cs, ms
    # held out by whole scene; every look of one episode counts as one scene ("group")
    test = np.array([held_out(r.get("group", r["scene"])) for r in rows])
    yp, yo, uv = targets(rows)
    X = torch.tensor(crops).to(dev); M = torch.tensor(masks).to(dev)
    yp, yo, uv = yp.to(dev), yo.to(dev), uv.to(dev)
    tr = torch.tensor(np.nonzero(~test)[0]).to(dev); te = torch.tensor(np.nonzero(test)[0]).to(dev)
    log = {"crops": len(rows), "train": int(len(tr)), "held_out": int(len(te)),
           "scenes": len({r.get("group", r["scene"]) for r in rows}),
           "held_out_scenes": len({r.get("group", r["scene"]) for r, t in zip(rows, test) if t}),
           "load_s": round(time.time() - t0, 1), "epochs": []}
    print(log, flush=True)

    net = CropNet(width).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=5e-4)
    bs = 256
    steps = epochs * (len(tr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps, pct_start=0.15)

    def predict(Xs, Ms, uvs):
        net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(Xs), 1024):
                out.append(net(batch_input(Xs[i:i + 1024], Ms[i:i + 1024], uvs[i:i + 1024], train=False)).float().cpu())
        return torch.cat(out).numpy()

    for ep in range(epochs):
        net.train()
        perm = tr[torch.randperm(len(tr), device=dev)]
        tot = n = 0
        for i in range(0, len(perm) - bs + 1, bs):
            idx = perm[i:i + bs]
            out = net(batch_input(X[idx], M[idx], uv[idx], train=True))
            loss = F.cross_entropy(out[:, :14], yp[idx], label_smoothing=0.05) + F.cross_entropy(out[:, 14:], yo[idx], label_smoothing=0.05)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += float(loss) * len(idx); n += len(idx)
        if ep % 5 == 4 or ep == epochs - 1:
            lg = predict(X[te], M[te], uv[te])
            acc_p = float((lg[:, :14].argmax(1) == yp[te].cpu().numpy()).mean())
            acc_o = float((lg[:, 14:].argmax(1) == yo[te].cpu().numpy()).mean())
            log["epochs"].append({"epoch": ep + 1, "loss": round(tot / n, 4), "held_part": round(acc_p, 4), "held_pose": round(acc_o, 4)})
            print(log["epochs"][-1], f"{time.time() - t0:.0f}s", flush=True)

    out_dir = f"/vol/models/{run}"
    os.makedirs(out_dir, exist_ok=True)
    lg = predict(X[te], M[te], uv[te])
    te_np = te.cpu().numpy()
    pred = {"held_logits": lg, "held_scene": np.array([rows[i]["scene"] for i in te_np]),
            "held_blob": np.array([rows[i]["blob"] for i in te_np]), "held_tag": np.array([rows[i]["tag"] for i in te_np])}
    if extra:
        ec, em, er = load(extra)
        _, _, euv = targets(er)
        pred.update(extra_logits=predict(torch.tensor(ec).to(dev), torch.tensor(em).to(dev), euv.to(dev)),
                    extra_scene=np.array([r["scene"] for r in er]), extra_blob=np.array([r["blob"] for r in er]))
        log["extra"] = len(er)
    np.savez_compressed(f"{out_dir}/preds.npz", **pred)

    # ONNX: batch 1, plain ops, checked against torch with onnxruntime and with cv2.dnn
    net.eval().cpu()
    x1 = batch_input(X[te[:64]], M[te[:64]], uv[te[:64]], train=False).cpu()
    torch.onnx.export(net, x1[:1], f"{out_dir}/cropnet.onnx", input_names=["x"], output_names=["y"], opset_version=12,
                      do_constant_folding=True)
    import onnxruntime as ort, cv2
    ref = net(x1).detach().numpy()
    sess = ort.InferenceSession(f"{out_dir}/cropnet.onnx", providers=["CPUExecutionProvider"])
    o1 = np.concatenate([sess.run(None, {"x": x1[i:i + 1].numpy()})[0] for i in range(len(x1))])
    dn = cv2.dnn.readNetFromONNX(f"{out_dir}/cropnet.onnx")
    o2 = []
    for i in range(len(x1)):
        dn.setInput(x1[i:i + 1].numpy()); o2.append(dn.forward().copy())
    o2 = np.concatenate(o2)
    log.update(params=int(sum(p.numel() for p in net.parameters())), onnx_bytes=os.path.getsize(f"{out_dir}/cropnet.onnx"),
               onnxruntime_max_diff=float(np.abs(o1 - ref).max()), cv2dnn_max_diff=float(np.abs(o2 - ref).max()),
               cv2_version=cv2.__version__, train_s=round(time.time() - t0, 1), width=width, seed=seed, tag=tag, run=run)
    np.savez_compressed(f"{out_dir}/parity.npz", x=x1.numpy(), y=ref)
    json.dump(log, open(f"{out_dir}/train.json", "w"), indent=1)
    vol.commit()
    print({k: v for k, v in log.items() if k != "epochs"}, flush=True)
    return {"log": log}


@app.local_entrypoint()
def main(tag: str = "v1", run: str = "a", extra: str = "", epochs: int = 40, width: int = 32, seed: int = 0):
    """Launch detached; the files are on the volume when it ends:
      modal run --detach tools/cropnet/modal_train.py --tag v1,ep1 --run b --extra look
      modal volume get rc-cropnet models/b tools/cropnet/out/"""
    r = train.remote(tag, run, extra, epochs, width, seed)
    print(json.dumps({k: v for k, v in r["log"].items() if k != "epochs"}))
    for e in r["log"]["epochs"]:
        print(" ", e)
