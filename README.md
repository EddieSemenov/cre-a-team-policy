# Reality Check pick-and-place policy

A scripted policy for the Reality Check hackathon (London, 28-29 Nov 2026): it reads the instruction, looks
at the table once with the wrist camera, plans one pick-and-place at a time and checks each grasp. It uses
numpy and OpenCV only. A small crop classifier (ONNX, run on the CPU with `cv2.dnn`) gives a second opinion
on which bolt an outline is; without the model file the policy runs on its rules alone.

Best judged run: **72.91** (run #395, commit `f50a71d`, model commit `bfc55a6`):
bolt_to_tray 96.57, bolt_and_nut_to_fixture 75.76, hidden tasks 76.59 / 67.22 / 87.58 / 42.58.

## How to run it

1. **Get the model file.** It is in the public Hugging Face model repo `EddieSemenov/rc-picker`
   (commit `bfc55a63b328ee928243d955adc30e2b835a818b`), at `cropnet/cropnet.onnx`:

       hf download EddieSemenov/rc-picker --revision bfc55a63b328ee928243d955adc30e2b835a818b --local-dir weights

2. **Self-test** (runs `load()` and `act()` on a real step-0 observation and checks the HTTP contract):

       python3 scripts/selftest.py --weights weights

   The last line must be `ALL PASS`. It needs numpy and opencv-python-headless.

3. **Judged run.** Submit this repository's URL with a commit, and the Hugging Face model link, in the
   dashboard. `manifest.json` names the entry point, `policy.picker_policy:PickerPolicy`. The runtime mounts
   the model snapshot at `/weights` (or `RC_WEIGHTS_DIR`); the policy reads `/weights/cropnet/cropnet.onnx`.

4. **Practice runs on the public tasks** use the contest pack's practice tool with this repository as the
   policy and the folder from step 1 as `--weights-dir` (see the pack's `contestants/PRACTICE.md`).

## What is in here

| Path | What it is |
|---|---|
| `policy/picker_policy.py` | The policy class: the act loop (look, plan, grasp check, re-plan) |
| `policy/picker.py` | The planner and its skills: tray, bolt into hole, nut into pocket, washer over a hole or onto a bolt, bolt left standing in the tray |
| `policy/parse.py` | Reads the instruction into ordered clauses (which part, which seat) |
| `policy/perception.py` | Finds the fixture, the tray and the parts in the wrist image |
| `policy/cropnet.py` | Loads and runs the crop classifier |
| `policy/kin.py`, `policy/arm.json` | Arm kinematics |
| `tests/` | Parser tests and the classifier fallback test |
| `tools/cropnet/` | How the classifier was trained and checked; not loaded by the policy, and it needs packages the judged image does not have |
| `scripts/`, `rc_sdk/`, `examples/` | From the contest's starter: self-test, the HTTP server around the policy class, example servers |

## Licence

My code (`policy/`, `tests/`, `tools/`) is MIT licensed, see [LICENSE](LICENSE). `scripts/`, `rc_sdk/` and
`examples/` come from the contest's starter pack and belong to the organisers; the MIT licence does not cover
them.
