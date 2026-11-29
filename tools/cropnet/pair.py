"""Cell-by-cell paired comparison of two farm runs on the same episodes, as a Markdown table.

  python3 tools/cropnet/pair.py NEW.jsonl[,NEW2.jsonl] BASE.jsonl[,BASE2.jsonl] [--title TEXT]

Per cell: completions base -> new of n, public-profile completions, mean score, decoy / seat violations,
protective stops, episodes lost (done by the base, not by the new), and how many episodes are identical in
label and step count. Then the totals. As farm/tools/paired.py, which it follows."""
import json, statistics as st, sys
from collections import defaultdict


def load(paths):
    return [json.loads(l) for p in paths.split(",") for l in open(p)]


def compare(new, base, title=""):
    b = {(r["task"], r["seed"], r["profile"]): r for r in base}
    T = defaultdict(list)
    for r in new:
        k = (r["task"], r["seed"], r["profile"])
        if k in b:
            T[r["task"]].append((r, b[k]))
    n = sum(len(v) for v in T.values())
    L = [f"{title}: {n} paired episodes, {len(T)} cells; crashes in the new run {sum(r['label'] == 'crash' for r in new)}, "
         f"in the base {sum(r['label'] == 'crash' for r in base)}\n",
         "| cell | completed (base -> new) | public profile | mean score | violations | stops (new) | identical | lost (seed, profile) |",
         "|---|---|---|---|---|---|---|---|"]
    ta = tb = pa = pb = sa = sb = va_t = vb_t = same_t = 0
    for t, v in sorted(T.items()):
        a, bb = sum(x["success"] for x, o in v), sum(o["success"] for x, o in v)
        ap = sum(x["success"] for x, o in v if x["profile"] == "public"); bp = sum(o["success"] for x, o in v if o["profile"] == "public")
        va, vb = sum(bool(x.get("violations")) for x, o in v), sum(bool(o.get("violations")) for x, o in v)
        stops = sum(x["label"] == "protective_stop" for x, o in v)
        same = sum(x["label"] == o["label"] and x["steps"] == o["steps"] for x, o in v)
        lost = [f"{x['seed']}{x['profile'][0]}" for x, o in v if o["success"] and not x["success"]]
        ma, mb = st.mean(x["score"] for x, o in v), st.mean(o["score"] for x, o in v)
        ta += a; tb += bb; pa += ap; pb += bp; sa += ma * len(v); sb += mb * len(v); va_t += va; vb_t += vb; same_t += same
        mark = " **+**" if a > bb else (" **-**" if a < bb else "")
        L.append(f"| {t} | {bb} -> {a} of {len(v)}{mark} | {bp} -> {ap} | {mb:.1f} -> {ma:.1f} | {vb} -> {va} | {stops} | {same}/{len(v)} | {' '.join(lost) or '-'} |")
    L.append(f"| **total** | **{tb} -> {ta} of {n}** | {pb} -> {pa} | {sb / max(n, 1):.1f} -> {sa / max(n, 1):.1f} | {vb_t} -> {va_t} | "
             f"{sum(r['label'] == 'protective_stop' for r in new)} | {same_t}/{n} | |")
    L.append(f"\nPolicy seconds per episode, new run: max {max([r.get('act_s', 0) for r in new] or [0]):.1f}, "
             f"median {st.median([r.get('act_s', 0) for r in new] or [0]):.1f}; base: max {max([r.get('act_s', 0) for r in base] or [0]):.1f}.")
    return "\n".join(L), {"base": tb, "new": ta, "n": n, "same": same_t}


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    title = sys.argv[sys.argv.index("--title") + 1] if "--title" in sys.argv else f"{args[0]} against {args[1]}"
    if "--title" in sys.argv:
        args = [a for a in args if a != title]
    print(compare(load(args[0]), load(args[1]), title)[0])
