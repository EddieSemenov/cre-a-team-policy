"""Random scenes for the crop classifier: writes tools/cropnet/scenes/cropnet.json (a task pack) and copies
the farm's eval-profile guess beside it, so RC_SCENES=tools/cropnet/scenes gives both profiles.

  ~/hackathons/rc-pack-v2/engine/.venv/bin/python tools/cropnet/gen_pack.py --n 400

Each task holds 4 kit parts (the engine's limit) and a clutter pool of 4 more nuts and washers; every seed
draws its own start poses, positions, fixture pose, light, room and clutter. Parts cycle through the kit so
the 13 ids are balanced; bolts are in every task (1 to 3) because they have the most poses. The goal is a
dummy (first part to the tray): nothing is scored.
"""
import argparse, json, os, random, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
FARM = os.environ.get("RC_FARM", os.path.expanduser("~/hackathons/farm"))
sys.path.insert(0, FARM)
sys.path.insert(0, os.environ.get("RC_ENGINE", os.path.expanduser("~/hackathons/rc-pack-v2/engine")))
import make_scenes as M

BOLTS = list(M.BOLTS.values()); NUTS = list(M.NUTS.values()); WASHERS = list(M.WASHERS.values())
BOLT_POSES = [{"lying": 5, "standing": 3, "leaning": 2}, {"lying": 1, "standing": 1}, {"lying": 3, "leaning": 2},
              {"standing": 3, "leaning": 2, "lying": 1}, "lying", "standing"]
# Four tasks in ten spread their parts over the whole reachable table (after a knock or a lay-down a part can
# lie anywhere); the rest use the farm's region right of the block, where the tasks start them.
GRID_STD = list(M.GRID)
GRID_WIDE = [(round(0.46 + 0.02 * i, 2), round(-0.40 + 0.02 * j, 2)) for i in range(24) for j in range(39)]
NUT_POSES = [{"lying": 6, "on_edge": 4}, {"lying": 1, "on_edge": 1}, "lying", "on_edge"]


def one(tid, rng, bolts, smalls):
    M.GRID = GRID_WIDE if rng.random() < 0.4 else GRID_STD
    nb = rng.choices([1, 2, 3], [0.4, 0.45, 0.15])[0]
    ids = [bolts.pop() for _ in range(nb)]
    while len(ids) < 4:
        s = smalls.pop()
        if s not in ids:
            ids.append(s)
    parts, lean_used = [], False
    for pid in ids:
        kind = M.kind_of(pid)
        if kind == "bolt":
            pose = rng.choice(BOLT_POSES)
            if isinstance(pose, dict) and "leaning" in pose:
                if lean_used:
                    pose = {k: v for k, v in pose.items() if k != "leaning"}
                lean_used = True
        else:
            pose = rng.choice(NUT_POSES) if kind == "nut" else "lying"
        sp = M.spawn((0.7, -0.2), kind, pose, rng)
        sp["yaw_deg"], sp["yaw_jitter_deg"] = rng.choice([0, 45, 90, 135]), 180
        parts.append({"id": f"{kind}_{M.size_of(pid)}", "part": pid, "spawn": sp})
    pool = [p for p in NUTS + WASHERS if p not in ids]
    rng.shuffle(pool)
    task = {"task_id": tid, "kind": "tabletop", "visibility": "public", "instructions": [f"Put the {parts[0]['id'].split('_')[0]} in the tray."],
            "parts": parts, "goals": [{"part": parts[0]["id"], "seat": "tray"}], "ordered": False,
            "description": "cropnet random scene", "clutter": [{"part": p} for p in pool[:4]]}
    return task if M.lay_out(task, rng) and M.validate(task) is None else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261129)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    tasks, bad = [], 0
    bolts, smalls = [], []
    while len(tasks) < a.n and bad < a.n * 20:
        if len(bolts) < 3:
            b = BOLTS * 4; rng.shuffle(b); bolts = b + bolts
        if len(smalls) < 6:
            s = (NUTS + WASHERS) * 2; rng.shuffle(s); smalls = s + smalls
        t = one(f"cn_{len(tasks):04d}", rng, bolts, smalls)
        if t is None:
            bad += 1; continue
        t.pop("_why", None)
        tasks.append(t)
    out = os.path.join(HERE, "scenes")
    os.makedirs(os.path.join(out, "profiles"), exist_ok=True)
    M.write_pack("cropnet", tasks, os.path.join(out, "cropnet.json"))
    shutil.copy(os.path.join(FARM, "scenes", "profiles", "eval.json"), os.path.join(out, "profiles", "eval.json"))
    print(len(tasks), "tasks,", bad, "rejected ->", out)
