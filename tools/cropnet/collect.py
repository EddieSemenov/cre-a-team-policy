"""One look scene -> crops with labels (see crops.py). Used locally and by modal_data.py.
Needs on sys.path: the engine dir, the policy repo and its rc_sdk, this folder; RC_SCENES set to the pack folder."""
import io, os
import numpy as np

_ENVS, _POL = {}, {}


def _env(task):
    if task not in _ENVS:
        for k in list(_ENVS):                # one scene in memory per worker
            try:
                _ENVS.pop(k).close()
            except Exception:
                pass
        from rc_engine.tasks import builtin_catalog
        from rc_engine.packs import load_packs
        if "cat" not in _POL:
            cat = builtin_catalog()
            load_packs(os.environ["RC_SCENES"], cat)
            _POL["cat"] = cat
        _ENVS[task] = _POL["cat"].make(task)
    return _ENVS[task]


def _tools():
    if "arm" not in _POL:
        from policy.kin import Arm
        from policy import perception as P, picker as K
        from rc_engine.tasks.tabletop import KIT
        arm = Arm(os.path.join(os.path.dirname(K.__file__), "arm.json"))
        _POL.update(arm=arm, P=P, K=K, kit=KIT, look=K.Planner(arm).look_chunk())
    return _POL


def truth_of(e):
    """Every part's kit id, pose in words, position and rotation right now, and the true wrist camera."""
    import mujoco
    import crops as C
    m, d = e.model, e.data
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
    cam = {"pos": d.cam_xpos[cid].tolist(), "mat": d.cam_xmat[cid].tolist(), "fovy": float(m.cam_fovy[cid])}
    parts = []
    for n in [tp.name for tp in e.task.parts] + list(getattr(e, "active_clutter", ())):
        part = e._parts[n].part
        pos, rot = e.part_pose(n)
        parts.append({"name": n, "part": part.part_id, "kind": part.shape, "size": part.part_id.split("_")[1].split("x")[0],
                      "pose": C.state_of(part.shape, rot), "pos": pos.tolist(), "rot": np.asarray(rot).tolist(),
                      "clutter": n.startswith("clutter")})
    return {"parts": parts, "cam_look": {"wrist": cam}}


def scene(task, seed, profile):
    """-> (rows, crops, masks, part rows) for one scene; rows carry the scene key."""
    import cv2, mujoco
    from PIL import Image
    from rc_engine.schema import JointDelta
    import crops as C
    t = _tools()
    e = _env(task)
    e.render = False
    e.reset(seed, {"profile": profile})
    res = None
    for i, a in enumerate(t["look"]):
        e.render = (i == len(t["look"]) - 1)
        res = e.step(JointDelta(tuple(a["values"]), a["gripper"]))
    b = io.BytesIO(); Image.fromarray(res.obs.images["wrist"]).save(b, format="JPEG", quality=90)
    rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(b.getvalue(), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    truth = truth_of(e)
    fx = e.episode.fixture
    rows, crops, masks, prow = C.extract(rgb, truth, t["K"], t["P"], t["arm"], t["kit"])
    key = f"{task}-{seed}-{profile}"
    for r in rows:
        r.update(scene=key, task=task, seed=seed, profile=profile, fixture=[fx.x, fx.y, fx.yaw])
    for q in prow:
        q.update(scene=key, profile=profile)
    return rows, crops, masks, prow, rgb
