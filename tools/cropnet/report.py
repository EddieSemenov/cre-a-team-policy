"""Accuracy tables for a trained crop classifier and the comparison with the planner's rules on the same crops.

  python3 tools/cropnet/report.py --run a --tag v1          -> tools/cropnet/out/a/report.md (and printed)

Two test sets: the held-out 15% of the random scenes, and the farm's look scenes (real task layouts, never
trained on). Rules: the planner's own labels saved with each crop (crops.rule_labels): its kind guess, and for
each kind its size and pose reading. Two comparisons:
  strict       kind, size and pose all from the outline alone (rules: _guess_kind then that kind's size / pose)
  given kind   size and pose when the true kind is known (how farm/tools/truth_table.py scores the rules; the
               model's answer is then its best class of that kind)
"""
import argparse, collections, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30",
         "nut_m36", "washer_m12", "washer_m16", "washer_m20", "washer_m33", "none"]
POSES = ["lying", "standing", "leaning", "on_edge", "flat", "none"]
KIND_IDX = {"bolt": [0, 1, 2], "nut": [3, 4, 5, 6, 7, 8], "washer": [9, 10, 11, 12]}
KIND_POSE = {"bolt": [0, 1, 2], "nut": [3, 4], "washer": [4]}
BOLT_ID = {"m16": "bolt_m16x50", "m24": "bolt_m24x70", "m30": "bolt_m30x100"}
SHORT = lambda p: p.replace("bolt_", "B").replace("nut_", "N").replace("washer_", "W").replace("x50", "").replace("x70", "").replace("x100", "")


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def rule_strict(r):
    """(part id or None, pose or None) from the rules with no outside knowledge."""
    ru = r["rules"]; k = ru.get("kind")
    if ru.get("lean"):
        return BOLT_ID.get(ru["lean"]), "leaning"
    if k == "bolt":
        return BOLT_ID.get(ru.get("bolt_size")), ru.get("bolt_pose")
    if k == "nut":
        return "nut_" + str(ru.get("nut_size")), ru.get("nut_pose")
    if k == "washer":
        return "washer_" + str(ru.get("washer_size")), "flat"
    return None, None


def rule_given(r):
    """(part id, pose) from the rules when the true kind is known."""
    ru = r["rules"]; k = r["kind"]
    if k == "bolt":
        if ru.get("lean"):
            return BOLT_ID.get(ru["lean"]), "leaning"
        return BOLT_ID.get(ru.get("bolt_size")), ru.get("bolt_pose")
    if k == "nut":
        return "nut_" + str(ru.get("nut_size")), ru.get("nut_pose")
    return "washer_" + str(ru.get("washer_size")), "flat"


def pct(a, b):
    return f"{100 * a / b:5.1f}%" if b else "    - "


def evaluate(rows, logits, name, lines, conf_tables=True):
    P = softmax(logits[:, :14]); O = softmax(logits[:, 14:])
    mp, mo, conf = P.argmax(1), O.argmax(1), P.max(1)
    n = len(rows)
    true_pose = [{"head_up": "lying"}.get(r["pose"], r["pose"]) for r in rows]
    tp = np.array([PARTS.index(r["part"]) for r in rows]); to = np.array([POSES.index(p) for p in true_pose])
    real = tp != 13
    free = np.array([not r.get("on_fixture") and not r.get("in_tray") for r in rows])
    W = lines.append
    W(f"\n## {name}: {n} crops, {len({r['scene'] for r in rows})} scenes "
      f"({int(real.sum())} of a kit part, {int((~real).sum())} of nothing; {int(free.sum())} off the fixture)\n")
    # ---- strict
    rs = [rule_strict(r) for r in rows]
    r_part = np.array([a == r["part"] for (a, _b), r in zip(rs, rows)])
    r_pose = np.array([b == p for (_a, b), p in zip(rs, true_pose)])
    r_none = np.array([a is None for a, _b in rs])
    m_part, m_pose = mp == tp, mo == to
    W("Strict (kind, size and pose from the outline alone), crops of a kit part:\n")
    W("| | part identity | pose | both |\n|---|---|---|---|")
    W(f"| rules | {pct(r_part[real].sum(), real.sum())} | {pct(r_pose[real].sum(), real.sum())} | {pct((r_part & r_pose)[real].sum(), real.sum())} |")
    W(f"| model | {pct(m_part[real].sum(), real.sum())} | {pct(m_pose[real].sum(), real.sum())} | {pct((m_part & m_pose)[real].sum(), real.sum())} |")
    W(f"\nRules give no kind (unsure) on {pct(r_none[real].sum(), real.sum()).strip()} of these. "
      f"Crops of nothing: the model says \"none\" on {pct((mp[~real] == 13).sum(), (~real).sum()).strip()} of {int((~real).sum())}; "
      f"it says \"none\" on {pct((mp[real] == 13).sum(), real.sum()).strip()} of real parts.\n")
    # ---- given kind
    rg = [rule_given(r) if r["part"] != "none" else (None, None) for r in rows]
    g_part = np.array([a == r["part"] for (a, _b), r in zip(rg, rows)])
    g_pose = np.array([b == p for (_a, b), p in zip(rg, true_pose)])
    mg_part = np.zeros(n, bool); mg_pose = np.zeros(n, bool)
    for i, r in enumerate(rows):
        if r["part"] == "none":
            continue
        ki, kp = KIND_IDX[r["kind"]], KIND_POSE[r["kind"]]
        mg_part[i] = ki[int(P[i, ki].argmax())] == tp[i]
        mg_pose[i] = kp[int(O[i, kp].argmax())] == to[i]
    W("Given the true kind (how the gate's truth table scores the rules):\n")
    W("| | size | pose | both |\n|---|---|---|---|")
    W(f"| rules | {pct(g_part[real].sum(), real.sum())} | {pct(g_pose[real].sum(), real.sum())} | {pct((g_part & g_pose)[real].sum(), real.sum())} |")
    W(f"| model | {pct(mg_part[real].sum(), real.sum())} | {pct(mg_pose[real].sum(), real.sum())} | {pct((mg_part & mg_pose)[real].sum(), real.sum())} |")
    # ---- per class
    W("\nPer class (part and pose): n, then identity strict, size given kind, pose given kind, each rules / model:\n")
    W("| class | n | identity strict (rules / model) | size given kind (rules / model) | pose given kind (rules / model) |\n|---|---|---|---|---|")
    cells = collections.defaultdict(list)
    for i, r in enumerate(rows):
        cells[(r["part"], true_pose[i])].append(i)
    for (part, pose), idx in sorted(cells.items(), key=lambda kv: (PARTS.index(kv[0][0]), kv[0][1])):
        idx = np.array(idx); k = len(idx)
        if part == "none":
            W(f"| none | {k} | - / {pct(m_part[idx].sum(), k)} | - | - |")
            continue
        W(f"| {part} {pose} | {k} | {pct(r_part[idx].sum(), k)} / {pct(m_part[idx].sum(), k)} | "
          f"{pct(g_part[idx].sum(), k)} / {pct(mg_part[idx].sum(), k)} | {pct(g_pose[idx].sum(), k)} / {pct(mg_pose[idx].sum(), k)} |")
    # ---- confusion
    W("\nConfusion table, model (rows: true part, columns: predicted; counts):\n")
    W("| true \\ pred | " + " | ".join(SHORT(p) for p in PARTS) + " |\n|---|" + "---|" * 14)
    cm = np.zeros((14, 14), int)
    for a, b in zip(tp, mp):
        cm[a, b] += 1
    for a in range(14):
        if cm[a].sum():
            W(f"| {SHORT(PARTS[a])} | " + " | ".join(str(v) if v else "." for v in cm[a]) + " |")
    W("\nPose confusion, model (rows: true pose, columns: predicted):\n")
    W("| true \\ pred | " + " | ".join(POSES) + " |\n|---|" + "---|" * 6)
    cm = np.zeros((6, 6), int)
    for a, b in zip(to, mo):
        cm[a, b] += 1
    for a in range(6):
        if cm[a].sum():
            W(f"| {POSES[a]} | " + " | ".join(str(v) if v else "." for v in cm[a]) + " |")
    # ---- confidence: what a second opinion would do
    stats = {"n": n, "real": int(real.sum()), "rules_strict": float(r_part[real].mean()), "model_strict": float(m_part[real].mean()),
             "rules_given": float(g_part[real].mean()), "model_given": float(mg_part[real].mean()),
             "rules_pose_given": float(g_pose[real].mean()), "model_pose_given": float(mg_pose[real].mean()),
             "rules_pose_strict": float(r_pose[real].mean()), "model_pose_strict": float(m_pose[real].mean())}
    if conf_tables:
        W("\nAs a second opinion (crops of a kit part, off the fixture): where the model is at least this sure of the "
          "part and its label differs from the rules' strict label (or the rules are unsure), who is right:\n")
        W("| model sure >= | crops it covers | its accuracy there | disagreements | model right | rules right | neither |\n|---|---|---|---|---|---|---|")
        sel = real & free
        rpart_id = np.array([PARTS.index(a) if a in PARTS else -1 for a, _b in rs])
        for th in (0.5, 0.8, 0.9, 0.95, 0.98, 0.99):
            c = sel & (conf >= th) & (mp != 13)
            dis = c & (mp != rpart_id)
            W(f"| {th} | {pct(c.sum(), sel.sum())} | {pct(m_part[c].sum(), c.sum())} | {int(dis.sum())} | {int((dis & m_part).sum())} | "
              f"{int((dis & r_part).sum())} | {int((dis & ~m_part & ~r_part).sum())} |")
            stats[f"dis_{th}"] = [int(dis.sum()), int((dis & m_part).sum()), int((dis & r_part).sum())]
        W("\nThe same for the pose (model sure of the pose; rules' strict pose differs or is missing):\n")
        W("| model sure >= | crops it covers | its accuracy there | disagreements | model right | rules right | neither |\n|---|---|---|---|---|---|---|")
        oconf = O.max(1)
        rpose_id = np.array([POSES.index(b) if b in POSES else -1 for _a, b in rs])
        for th in (0.5, 0.8, 0.9, 0.95, 0.98, 0.99):
            c = sel & (oconf >= th) & (mo != 5)
            dis = c & (mo != rpose_id)
            W(f"| {th} | {pct(c.sum(), sel.sum())} | {pct(m_pose[c].sum(), c.sum())} | {int(dis.sum())} | {int((dis & m_pose).sum())} | "
              f"{int((dis & r_pose).sum())} | {int((dis & ~m_pose & ~r_pose).sum())} |")
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="a"); ap.add_argument("--tag", default="v1"); ap.add_argument("--extra", default="look")
    a = ap.parse_args()
    out = os.path.join(HERE, "out", a.run)
    z = np.load(os.path.join(out, "preds.npz"))
    log = json.load(open(os.path.join(out, "train.json")))
    lines = [f"# Crop classifier run `{a.run}` (data `{a.tag}`)\n",
             f"Data: {log['crops']} crops from {log['scenes']} scenes; trained on {log['train']}, held out {log['held_out']} crops "
             f"({log['held_out_scenes']} scenes, 15% by scene). Model: {log['params']} weights, ONNX {log['onnx_bytes'] // 1024} KB. "
             f"ONNX against torch: onnxruntime max difference {log['onnxruntime_max_diff']:.2e}, cv2.dnn ({log['cv2_version']}) {log['cv2dnn_max_diff']:.2e}."]
    stats = {}
    def rows_of(tags):                           # several data tags; the merged episode shard ep1m has ep1's rows
        out = {}
        for tag in tags.split(","):
            tag = {"ep1m": "ep1"}.get(tag, tag)
            out.update({(r["scene"], r["blob"]): r for r in map(json.loads, open(os.path.join(HERE, "data", tag, "rows.jsonl")))})
        return out
    R = rows_of(a.tag)
    rows = [R[(s, int(b))] for s, b in zip(z["held_scene"], z["held_blob"])]
    stats["held"] = evaluate(rows, z["held_logits"], "Held-out scenes (and held-out episodes, when episode crops are in the data)", lines)
    for prof in ("public", "eval"):
        idx = [i for i, r in enumerate(rows) if r["profile"] == prof]
        sub = []
        stats["held_" + prof] = evaluate([rows[i] for i in idx], z["held_logits"][idx], "x", sub, conf_tables=False)
    lines.append(f"\nBy profile, identity strict rules / model: public {100 * stats['held_public']['rules_strict']:.1f}% / "
                 f"{100 * stats['held_public']['model_strict']:.1f}%, eval {100 * stats['held_eval']['rules_strict']:.1f}% / "
                 f"{100 * stats['held_eval']['model_strict']:.1f}%.")
    if "extra_logits" in z.files:
        R2 = rows_of(a.extra)
        rows2 = [R2[(s, int(b))] for s, b in zip(z["extra_scene"], z["extra_blob"])]
        stats["look"] = evaluate(rows2, z["extra_logits"], "Farm look scenes (real task layouts, not trained on)", lines)
    open(os.path.join(out, "report.md"), "w").write("\n".join(lines) + "\n")
    json.dump(stats, open(os.path.join(out, "stats.json"), "w"), indent=1)
    print("\n".join(lines))
