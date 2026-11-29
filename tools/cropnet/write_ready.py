"""Write farm/scratch/cropnet_ready.md for the main session from the measured files (nothing typed by hand
but the verdict line and the notes).

  python3 tools/cropnet/write_ready.py --verdict "NOT READY" --commit e5f02ec --run a --cand cand_e5f02ec_a \\
      --notes notes.md
"""
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
FARM = os.environ.get("RC_FARM", os.path.expanduser("~/hackathons/farm"))
sys.path.insert(0, HERE)
import pair
ap = argparse.ArgumentParser()
ap.add_argument("--verdict", required=True); ap.add_argument("--headline", default="")
ap.add_argument("--commit", required=True); ap.add_argument("--run", default="a"); ap.add_argument("--cand", required=True)
ap.add_argument("--notes", default=""); ap.add_argument("--out", default=os.path.join(FARM, "scratch", "cropnet_ready.md"))
a = ap.parse_args()
O = os.path.join(HERE, "out")
J = lambda *p: json.load(open(os.path.join(O, *p)))
st, tr, bench = J(a.run, "stats.json"), J(a.run, "train.json"), J(a.run, "bench_image.json")
ep = J(a.run, "eval_ep1_held.json") if os.path.exists(os.path.join(O, a.run, "eval_ep1_held.json")) else J(a.run, "eval_ep1.json")
ep_note = "held-out episodes only" if os.path.exists(os.path.join(O, a.run, "eval_ep1_held.json")) else "none trained on"
mid = next(v for k, v in ep.items() if k.startswith("Later")); first = next(v for k, v in ep.items() if k.startswith("First"))
cand = pair.load(os.path.join(O, "farm", a.cand + ".jsonl"))
cca = pair.load(os.path.join(O, "farm", "base_cca9885.jsonl"))
frame = pair.load(os.path.join(FARM, "results", "1129-064823-all11a.jsonl") + "," + os.path.join(FARM, "results", "1129-064847-all11b.jsonl"))
t_cca, s_cca = pair.compare(cand, cca, f"Candidate `{a.commit}` with model `{a.run}` against `cca9885`")
t_fr, s_fr = pair.compare(cand, frame, f"Candidate `{a.commit}` with model `{a.run}` against `75382a2` (the farm's `all11a` + `all11b`)")
changed = "\n".join(l for l in t_fr.splitlines() if not l.startswith("| ") or "**" in l or l.startswith("| cell"))
pub = {}
for name, rs in (("cca", cca), ("frame", frame), ("cand", cand)):
    for t in ("bolt_to_tray", "bolt_and_nut_to_fixture"):
        x = [r for r in rs if r["task"] == t]
        pub[(name, t)] = (sum(r["success"] for r in x), len(x), sum(r["score"] for r in x) / max(len(x), 1),
                          {(r["seed"], r["profile"]): (r["label"], r["steps"]) for r in x})
p = lambda v: f"{100 * v:.1f}%"
d, o = bench["default"], bench["one_thread"]
full = subprocess.run(["git", "-C", os.path.dirname(os.path.dirname(HERE)), "rev-parse", a.commit], capture_output=True, text=True).stdout.strip()
L = [f"{a.verdict}, {time.strftime('%H:%M')} (29 Nov). {a.headline}".strip(), "",
     "# Crop classifier as a second opinion (session `wt/cropnet`, branch `fix/cropnet`)", ""]
if a.notes:
    L += [open(a.notes).read().rstrip(), ""]
L += [f"## Branch and commit", f"`fix/cropnet` at `{full}` (on `75382a2`, queue line 1). Not pushed, not merged.",
      f"Model file: `wt/cropnet/tools/cropnet/out/{a.run}/cropnet.onnx` ({tr['onnx_bytes'] // 1024} KB; also `rc-cropnet:/models/{a.run}/` on Modal). "
      "The policy reads `/weights/cropnet/cropnet.onnx` (`RC_WEIGHTS_DIR`): the file has to be uploaded to the Hugging Face weights "
      "repo under `cropnet/`. That upload is Eddie's step and is not done; without the file the policy runs on the rules alone.", "",
      "## What it changes in the picker",
      "- New `policy/cropnet.py`: `CropNet` (cv2.dnn reader: a 48 px window round an outline scaled to 96 x 96, the outline's own pixels, "
      "and where it is in the image) and `load()` (None when the file is missing or does not load).",
      "- `policy/picker_policy.py`, `PickerPolicy.load()`: puts the model on `planner.cropnet`.",
      "- `policy/picker.py`: `Planner._second_opinion()`, called in `plan()` after `_mark_big_leaner`, asks the model about each outline off "
      "the fixture and keeps its label (`p[\"cn\"]`) where it is at least `CN_SURE` = 0.90 sure of the part, only on the largest outline "
      "called that part, and only when it agrees with the rules on bolt / not bolt (`CN_BOLT_AGREE`). New `_cn()`, `_cn_pose()`. A kept "
      "label is followed in `_is_bolt`, `_is_kind`, `_bolt_size`, `_guess_kind`, `_size_class`, `_surely`, `_is_flat_nut`, `_is_edge_nut`, "
      "`_is_dim_nut`, `_task_washer`, `_stand_size`, `_reads_standing`, and the lying test in `_plan_bolt_hole` and "
      "`_plan_bolt_standing_tray`. Oracle labels and a leaning mark outrank it. `_size_key`, `_same_part`, the tray skill's own pose "
      "reading and every motion are untouched.",
      "- New `tests/test_cropnet_fallback.py` (not in `farm/gate.sh`); offline tooling under `tools/cropnet/`.", "",
      "## How to switch it off",
      "Leave `cropnet/cropnet.onnx` out of the weights (rules only: the gate passes that way and the label functions fall straight "
      "through), or set `CN_KINDS = ()` or `CN_SURE = 2.0` in `policy/picker.py` (farm: `--sets 'CN_SURE=2.0'`).", "",
      f"## Held-out accuracy against the rules (model `{a.run}`)",
      f"Trained on {tr['train']} crops; {tr['held_out']} held out ({tr['held_out_scenes']} whole scenes or episodes, 15%, none in both sets).", "",
      "| test set | crops | identity: rules | identity: model | size given kind: rules | model | pose: rules | pose: model |", "|---|---|---|---|---|---|---|---|"]
    
for name, v in (("held-out scenes", st["held"]), ("farm look scenes (74 other tasks, never trained on)", st.get("look")),
                (f"episodes, first look ({ep_note})", first), (f"episodes, later looks: mid-episode ({ep_note})", mid)):
    if v:
        L.append(f"| {name} | {v['real']} | {p(v['rules_strict'])} | {p(v['model_strict'])} | {p(v['rules_given'])} | {p(v['model_given'])} | "
                 f"{p(v['rules_pose_strict'])} | {p(v['model_pose_strict'])} |")
dis = st["held"].get("dis_0.9"); dm = mid.get("dis_0.9")
L += ["", f"Where the model is at least 0.9 sure and differs from the rules: held-out {dis[0]} crops, model right {dis[1]}, rules right {dis[2]}; "
      f"mid-episode {dm[0]} crops, model right {dm[1]}, rules right {dm[2]}. Per class, confusion tables and confidence tables: "
      f"`tools/cropnet/out/{a.run}/report.md` and `eval_ep1*.md`. The rules' nut pose reading is only meant for pocket nuts (M24 and up), "
      "which lowers their pose column. Limits: no examples of something that is not a kit part, so such a blob is named as a part; "
      "washers on edge are almost absent from the data.", "",
      "## Load and per-crop time",
      f"In the published image `ghcr.io/lucasucal/rc-policy:v13` (cv2 {d['cv2']}, numpy {d['numpy']}, python {d['python']}; Modal, no network, "
      f"measured with model `a`, same network): cv2.dnn imports and loads the model; first load {d['load_ms']:.0f} ms, later {d['load_again_ms']:.0f} ms; "
      f"one crop {d['read_ms_median']} ms ({o['read_ms_median']} ms on one thread); outputs within {d['max_diff_vs_torch']:.0e} of torch. "
      f"Farm, policy seconds per episode: at most {max(r.get('act_s', 0) for r in cand):.1f} for the candidate, "
      f"{max(r.get('act_s', 0) for r in frame):.1f} for `75382a2`, against the 90 s budget.", "",
      "## Public tasks (seeds 0-7, both profiles, 16 episodes each)",
      "| task | `cca9885` | `75382a2` | candidate | identical to `75382a2` (label and steps) | identical to `cca9885` |", "|---|---|---|---|---|---|"]
for t in ("bolt_to_tray", "bolt_and_nut_to_fixture"):
    c, f, b = pub[("cand", t)], pub[("frame", t)], pub[("cca", t)]
    same = lambda x, y: sum(x[3].get(k) == v for k, v in y[3].items())
    L.append(f"| {t} | {b[0]} of {b[1]}, score {b[2]:.1f} | {f[0]} of {f[1]}, score {f[2]:.1f} | {c[0]} of {c[1]}, score {c[2]:.1f} | {same(c, f)} of {f[1]} | {same(c, b)} of {b[1]} |")
    diff = [f"seed {k[0]} {k[1]}: {f[3][k][0]} {f[3][k][1]} -> {c[3][k][0]} {c[3][k][1]} steps" for k in sorted(f[3]) if c[3].get(k) != f[3][k]]
    if diff:
        L.append(f"|   differs from `75382a2` | | | {'; '.join(diff)} | | |")
L += ["", "## Paired farm result against `cca9885`, cell by cell", "", t_cca, "",
      "## The classifier's effect alone: against `75382a2`, cells that changed", "", changed, "",
      f"Full table: `tools/cropnet/out/farm/`. The `cca9885` arm was run from `wt/all6` in this session's own app `rc-cropnet-farm` "
      "(60 containers, no mfarm slot, same episode code, scenes and seeds); `75382a2` is the farm's own `all11a` + `all11b`. "
      "Repeat runs of one tree differ in one to three episodes of a marginal cell (the farm's own measure at 05:50)."]
open(a.out, "w").write("\n".join(L) + "\n")
print("wrote", a.out, "|", s_cca, s_fr)
