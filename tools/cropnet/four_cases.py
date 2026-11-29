"""Held-out accuracy on the four cases that matter most for the wiring, rules against model, on the same crops.

  python3 tools/cropnet/four_cases.py --run a            -> tools/cropnet/out/a/four_cases.md

 1. a standing M24 against a lying M16, a standing M16 and a standing M30: the (size, pose) label of each
 2. two bolts in different poses in one look: is the smaller one ranked smaller (rules: the planner's size key;
    model: its size label; a tie counts as wrong)
 3. an M30 bolt labelled as a smaller bolt
 4. a bolt that stood or leaned at the first look and lies at a later look of the same episode (after a
    lay-down, a knock or a pull-off): its identity at the later look
Sets: the held-out scenes of the random data, and the episode crops (all of them for a model that never saw
them; only the held-out episodes otherwise)."""
import argparse, collections, hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import report as R
ap = argparse.ArgumentParser(); ap.add_argument("--run", default="a"); ap.add_argument("--tags", default="v1"); a = ap.parse_args()
O = os.path.join(HERE, "out", a.run)
KEY = {"m16": 0.060 * 0.018, "m24": 0.083 * 0.033, "m30": 0.118 * 0.033}      # picker.LEAN_LYING_KEY
SZ = {"bolt_m16x50": "m16", "bolt_m24x70": "m24", "bolt_m30x100": "m30"}
ORDER = ["m16", "m24", "m30"]
held = lambda g: int(hashlib.md5(g.encode()).hexdigest()[:8], 16) % 100 < 15


def rows_of(tag):
    return {(r["scene"], r["blob"]): r for r in map(json.loads, open(os.path.join(HERE, "data", tag, "rows.jsonl")))}


def model_label(l):
    p = R.softmax(l[None, :14])[0]; o = R.softmax(l[None, 14:])[0]
    part = R.PARTS[int(p.argmax())]
    return part, R.POSES[int(o.argmax())], float(p.max())


def rule_key(r):
    ru = r["rules"]
    if ru.get("lean"):
        return KEY[ru["lean"]]
    if ru.get("stands"):
        return KEY[ru["stands"]]
    return r["length"] * max(r["width"], 0.005)


def load_sets():
    sets = {}
    z = np.load(os.path.join(O, "preds.npz"))
    R1 = {}
    for t in a.tags.split(","):
        R1.update(rows_of(t if t != "ep1m" else "ep1"))
    rows = [R1[(s, int(b))] for s, b in zip(z["held_scene"], z["held_blob"])]
    sets["held-out (15% of scenes and episodes)"] = (rows, z["held_logits"])
    f = os.path.join(O, "eval_ep1.npz")
    if os.path.exists(f) and "ep1" not in a.tags:
        e = np.load(f); R2 = rows_of("ep1")
        sets["episode crops (none trained on)"] = ([R2[(s, int(b))] for s, b in zip(e["scene"], e["blob"])], e["logits"])
    return sets


L = [f"# The four cases, rules against model `{a.run}` (same crops)\n"]
for name, (rows, logits) in load_sets().items():
    ml = [model_label(l) for l in logits]
    rs = [R.rule_strict(r) for r in rows]
    tpose = [{"head_up": "lying"}.get(r["pose"], r["pose"]) for r in rows]
    L.append(f"\n## {name}: {len(rows)} crops\n")
    # 1
    L.append("**1. Standing M24 against lying M16, standing M16, standing M30.** Share of each true class given its own (size, pose) label, "
             "and what a standing M24 is called instead:\n")
    L.append("| true | n | rules right | model right |\n|---|---|---|---|")
    four = [("bolt_m24x70", "standing"), ("bolt_m16x50", "lying"), ("bolt_m16x50", "standing"), ("bolt_m30x100", "standing")]
    conf_r, conf_m = collections.Counter(), collections.Counter()
    for part, pose in four:
        idx = [i for i, r in enumerate(rows) if r["part"] == part and tpose[i] == pose]
        rr = sum(rs[i] == (part, pose) for i in idx); mm = sum(ml[i][:2] == (part, pose) for i in idx)
        L.append(f"| {SZ[part].upper()} {pose} | {len(idx)} | {R.pct(rr, len(idx))} | {R.pct(mm, len(idx))} |")
        if (part, pose) == four[0]:
            for i in idx:
                short = lambda lab: f"{SZ.get(lab[0], lab[0] or 'unsure')} {lab[1] or ''}".strip()
                if rs[i] != (part, pose): conf_r[short(rs[i])] += 1
                if ml[i][:2] != (part, pose): conf_m[short(ml[i][:2])] += 1
    L.append(f"\nA standing M24 called something else, rules: {dict(conf_r.most_common(6)) or 'never'}; model: {dict(conf_m.most_common(6)) or 'never'}.\n")
    # 2
    by = collections.defaultdict(dict)
    for i, r in enumerate(rows):
        if r["kind"] == "bolt":
            cur = by[r["scene"]].get(r["name"])
            if cur is None or r["px"] > rows[cur]["px"]:
                by[r["scene"]][r["name"]] = i                     # one outline per bolt: the largest
    pairs = {"different poses": [0, 0, 0], "same pose": [0, 0, 0]}
    for sc, d in by.items():
        ids = list(d.values())
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                i, j = ids[x], ids[y]
                if rows[i]["size"] == rows[j]["size"]:
                    continue
                if ORDER.index(rows[i]["size"]) > ORDER.index(rows[j]["size"]):
                    i, j = j, i                                   # i is the truly smaller bolt
                k = "different poses" if tpose[i] != tpose[j] else "same pose"
                pairs[k][0] += 1
                pairs[k][1] += rule_key(rows[i]) < rule_key(rows[j])
                si, sj = SZ.get(ml[i][0]), SZ.get(ml[j][0])
                pairs[k][2] += bool(si and sj and ORDER.index(si) < ORDER.index(sj))
    L.append("**2. Two bolts in one look ranked by size** (the smaller one ranked smaller):\n")
    L.append("| pair | n | rules (planner's size key) | model (size label) |\n|---|---|---|---|")
    for k, (n, rr, mm) in pairs.items():
        L.append(f"| {k} | {n} | {R.pct(rr, n)} | {R.pct(mm, n)} |")
    # 3
    idx = [i for i, r in enumerate(rows) if r["part"] == "bolt_m30x100"]
    small = ("bolt_m16x50", "bolt_m24x70")
    rr = sum(rs[i][0] in small for i in idx); mm = sum(ml[i][0] in small for i in idx)
    mm9 = sum(ml[i][0] in small and ml[i][2] >= 0.9 for i in idx)
    L.append(f"\n**3. An M30 bolt labelled as a smaller bolt** ({len(idx)} M30 crops, every pose): rules {rr} ({R.pct(rr, len(idx)).strip()}), "
             f"model {mm} ({R.pct(mm, len(idx)).strip()}), model when at least 0.9 sure {mm9}.")
    for pose in ("lying", "standing", "leaning"):
        sub = [i for i in idx if tpose[i] == pose]
        L.append(f"   {pose}: n {len(sub)}, rules {sum(rs[i][0] in small for i in sub)}, model {sum(ml[i][0] in small for i in sub)}.")
    # 4
    first = {}
    for i, r in enumerate(rows):
        if r.get("look") == 0 and r["kind"] == "bolt":
            first[(r.get("group"), r["name"])] = tpose[i]
    idx = [i for i, r in enumerate(rows) if r["kind"] == "bolt" and r.get("look", 0) >= 1 and tpose[i] == "lying"
           and first.get((r.get("group"), r["name"])) in ("standing", "leaning")]
    if idx:
        L.append(f"\n**4. A bolt that stood or leaned at the first look and lies at a later one** ({len(idx)} crops, "
                 f"{len({(rows[i]['group'], rows[i]['name']) for i in idx})} bolts): identity right, rules {R.pct(sum(rs[i][0] == rows[i]['part'] for i in idx), len(idx)).strip()}, "
                 f"model {R.pct(sum(ml[i][0] == rows[i]['part'] for i in idx), len(idx)).strip()}.\n")
        L.append("| bolt | n | rules | model |\n|---|---|---|---|")
        for part in SZ:
            sub = [i for i in idx if rows[i]["part"] == part]
            L.append(f"| {SZ[part].upper()} | {len(sub)} | {R.pct(sum(rs[i][0] == part for i in sub), len(sub))} | {R.pct(sum(ml[i][0] == part for i in sub), len(sub))} |")
    else:
        L.append("\n**4. After a lay-down:** this set has start scenes only; see the episode crops.")
open(os.path.join(O, "four_cases.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
