"""The crop classifier is a second opinion: with no model file the policy loads and the rules decide exactly as
before; a label is followed only where the classifier is sure. Needs numpy and opencv (not in CI).
  python3 tests/test_cropnet_fallback.py [policy repo root]"""
import os, sys, tempfile
root = next((a for a in sys.argv[1:] if not a.startswith("-")), os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root); sys.path.insert(0, os.path.join(root, "rc_sdk"))
import numpy as np
from policy import picker as K, cropnet
def part(L, W, h=0.0, **kw):
    return dict({"length": L, "width": W, "hexness": h, "xy": np.array([0.6, -0.3]), "axis": np.array([1.0, 0.0]),
                 "uv": np.zeros((0, 2), int), "mean_r": W / 2}, **kw)
cn = lambda kind, size, pose=None: {"kind": kind, "size": size, "pose": pose, "p": 0.95}
checks = []
# no model file: load() gives None, and a broken file gives None too (never an exception)
with tempfile.TemporaryDirectory() as d:
    os.environ["RC_WEIGHTS_DIR"] = d
    checks.append(("no model file -> None", cropnet.load() is None))
    os.makedirs(os.path.join(d, "cropnet"))
    open(os.path.join(d, "cropnet", "cropnet.onnx"), "wb").write(b"not a model")
    checks.append(("broken model file -> None", cropnet.load() is None))
    from policy.picker_policy import PickerPolicy
    pol = PickerPolicy(); pol.load()
    checks.append(("policy loads with a broken model file, rules only", pol.planner.cropnet is None))
    checks.append(("no model: nothing asked", pol.planner._second_opinion(np.zeros((360, 640, 3), np.uint8), [part(0.06, 0.016)]) is None))
# without a label the rules are untouched
stub, long_ = part(0.045, 0.030), part(0.118, 0.033)
checks += [("rules: a short fat outline is no bolt", K._is_bolt(stub) is False), ("rules: 118 mm is an M30", K._bolt_size(long_) == "m30")]
# with a sure label the label decides
b = part(0.045, 0.030, cn=cn("bolt", "m24", "standing"))
checks += [("label: bolt", K._is_bolt(b) and K._guess_kind(b) == "bolt"), ("label: size", K._bolt_size(b) == "m24" and K._size_class(b, "bolt") == "m24"),
           ("label: standing", K._cn_pose(b) == "standing")]
# two bolts in different poses rank by true size: a standing M24 (a short outline) above a lying M16
st24, ly16 = part(0.045, 0.030, cn=cn("bolt", "m24", "standing")), part(0.060, 0.016, cn=cn("bolt", "m16", "lying"))
checks += [("rank: standing M24 above lying M16", K._size_key(st24, {}) > K._size_key(ly16, {})),
           ("rank: without labels the outline would say the reverse", K._size_key(part(0.045, 0.030), {}) < K._size_key(part(0.075, 0.020), {})),
           ("rank: a labelled bolt against an unlabelled lying M30", K._size_key(st24, {}) < K._size_key(part(0.118, 0.033), {}))]
n = part(0.046, 0.045, 0.004, cn=cn("nut", "m30", "flat"))
checks += [("label: flat pocket nut", K._is_flat_nut(n) and not K._is_edge_nut(n) and K._guess_kind(n) == "nut" and K._size_class(n, "nut") == "m30")]
w = part(0.046, 0.045, 0.03, cn=cn("washer", "m33"))
checks += [("label: washer, not a nut", not K._is_flat_nut(w) and K._guess_kind(w) == "washer" and K._task_washer(w) and K._surely(w, "washer"))]
# the part list's own label (oracle) and a leaning mark outrank the classifier
o = part(0.118, 0.033, kind="bolt", size="m30", cn=cn("nut", "m36", "flat"))
checks += [("oracle label outranks", K._is_bolt(o) and K._bolt_size(o) == "m30"),
           ("leaning mark outranks", K._bolt_size(part(0.05, 0.04, lean=True, lean_size="m24", cn=cn("nut", "m24"))) == "m24")]
# CN_KINDS empty or thresholds over 1 switch it off: _second_opinion keeps nothing
class Fake:
    def read(self, rgb, uv):
        return {"part": "bolt_m24x70", "p": 0.95, "pose": "standing", "p_pose": 0.95, "kind": "bolt", "size": "m24"}
pl = K.Planner.__new__(K.Planner); pl.cropnet = Fake()
mk = lambda L, W, n=20: part(L, W, uv=np.zeros((n, 2), int))
p1 = mk(0.060, 0.016); pl._second_opinion(None, [p1])
checks.append(("sure label is kept on what the rules call a bolt too", p1.get("cn", {}).get("size") == "m24"))
p3 = mk(0.045, 0.030); pl._second_opinion(None, [p3])
checks.append(("no bolt is made of what the rules call no bolt", "cn" not in p3))
big, small = mk(0.074, 0.016, 40), mk(0.060, 0.016, 20); pl._second_opinion(None, [small, big])
checks.append(("one part, two outlines: only the largest carries the label", "cn" in big and "cn" not in small))
class FakeNut:
    def read(self, rgb, uv):
        return {"part": "nut_m30", "p": 0.95, "pose": "flat", "p_pose": 0.95, "kind": "nut", "size": "m30"}
pl.cropnet = FakeNut(); p4 = mk(0.046, 0.045); pl._second_opinion(None, [p4])
checks.append(("bolt labels only by default: a nut answer is not kept", K.CN_KINDS == ("bolt",) and "cn" not in p4))
pl.cropnet = Fake()
# the one crossing of the split: a sure "bolt, standing" when every goal is a bolt standing in the tray
stub = lambda: mk(0.045, 0.030)                       # the rules call this no bolt
p5 = stub(); pl._second_opinion(None, [p5], stand_goal=True)
checks.append(("standing-in-tray goal: a sure standing bolt is followed across the split", p5.get("cn", {}).get("size") == "m24" and K._is_bolt(p5)))
p6 = stub(); pl._second_opinion(None, [p6], stand_goal=False)
checks.append(("any other goal: it is not", "cn" not in p6))
class FakeLying:
    def read(self, rgb, uv):
        return {"part": "bolt_m24x70", "p": 0.95, "pose": "lying", "p_pose": 0.95, "kind": "bolt", "size": "m24"}
pl.cropnet = FakeLying(); p7 = stub(); pl._second_opinion(None, [p7], stand_goal=True)
checks.append(("standing-in-tray goal: a lying bolt does not cross", "cn" not in p7))
class FakeUnsurePose:
    def read(self, rgb, uv):
        return {"part": "bolt_m24x70", "p": 0.95, "pose": "standing", "p_pose": 0.80, "kind": "bolt", "size": "m24"}
pl.cropnet = FakeUnsurePose(); p8 = stub(); pl._second_opinion(None, [p8], stand_goal=True)
checks.append(("standing-in-tray goal: a pose under 0.90 does not cross", "cn" not in p8))
pl.cropnet = Fake()
from policy.parse import parse_instruction, clause_skill
goal_is_stand = lambda text: (lambda cl: bool(cl) and all(clause_skill(c) == "standing_tray" for c in cl))(parse_instruction(text) or [])
checks.append(("the crossing is on for a standing-in-tray instruction only",
               goal_is_stand("Stand the smaller bolt upright on its head in the tray.") and not goal_is_stand("Put the bolt in the tray.")
               and not goal_is_stand("Seat the smaller bolt in its matching hole and the nut in its matching hex pocket.")))
old = K.CN_SURE; K.CN_SURE = 2.0
p2 = mk(0.060, 0.016); pl._second_opinion(None, [p2])
K.CN_SURE = old
checks.append(("CN_SURE over 1 keeps nothing", "cn" not in p2))
bad = 0
for name, ok in checks:
    bad += not ok
    print(("ok   " if ok else "MISS ") + name)
print("misses:", bad, "of", len(checks))
sys.exit(1 if bad else 0)
