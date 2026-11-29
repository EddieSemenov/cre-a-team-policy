"""Bolt-hole insert: while the fingers are closed the plan is fed two steps at a time, and waits while the arm
trails its command by more than GUARD_LAG (a jammed bolt must not wind the arm up: it snaps free over the
0.6 m/s stop). Needs numpy and opencv (not in CI).
  python3 tests/test_insert_guard.py [policy repo root]"""
import os, sys
root = next((a for a in sys.argv[1:] if not a.startswith("-")), os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root); sys.path.insert(0, os.path.join(root, "rc_sdk"))
import numpy as np
from policy import picker_policy as PP
from policy.picker import LOOK_Q
pol = PP.PickerPolicy(); pol.load()
act = lambda v, g: {"type": "joint_delta", "values": [v] * 6, "gripper": g}
def start(guard, plan):
    pol.episode, pol.plan, pol.plan_start, pol.attempts = "e", list(plan), 100, 0
    pol.checks, pol.pending, pol.guard, pol.q_cmd, pol.held = [], None, guard, np.array(LOOK_Q, float), 0
obs = lambda step, q: {"episode_id": "e", "step": step, "proprio": {"joint_pos": [float(v) for v in q], "gripper": 0.2}, "images": {}}
checks = []
closed = [act(0.01, 0.0)] * 30 + [act(0.0, 1.0)] * 20
start(True, closed)
r = pol.act(obs(100, LOOK_Q))
checks.append(("fingers closed, arm on its command: two steps", len(r["actions"]) == PP.GUARD_CHUNK and r["actions"][0]["values"][0] == 0.01))
r = pol.act(obs(102, LOOK_Q + 0.02 - 0.03))            # 0.03 rad behind: free motion
checks.append(("0.03 rad behind: still fed", len(r["actions"]) == PP.GUARD_CHUNK and r["actions"][0]["values"][0] == 0.01))
r = pol.act(obs(104, LOOK_Q + 0.04 - 0.08))            # 0.08 rad behind: held back
checks.append(("0.08 rad behind: one standing step, fingers kept closed",
               len(r["actions"]) == 1 and not any(r["actions"][0]["values"]) and r["actions"][0]["gripper"] == 0.0))
checks.append(("the plan waits (same place in the plan at the next step)", pol.plan_start == 101 and pol.held == 1))
r = pol.act(obs(105, LOOK_Q + 0.04 - 0.02))            # caught up
checks.append(("caught up: fed again from where it stopped", len(r["actions"]) == PP.GUARD_CHUNK and abs(pol.q_cmd[0] - LOOK_Q[0] - 0.06) < 1e-9))
start(True, [act(0.0, 1.0)] * 40)
checks.append(("fingers open: whole chunks, no guard", len(pol.act(obs(100, LOOK_Q - 0.3))["actions"]) == 16))
start(False, closed)
checks.append(("another skill: whole chunks, no guard", len(pol.act(obs(100, LOOK_Q - 0.3))["actions"]) == 16))
start(True, closed)
o = obs(100, LOOK_Q); o["proprio"] = {}
checks.append(("no joint reading: fed as planned", len(pol.act(o)["actions"]) == PP.GUARD_CHUNK))
bad = 0
for name, ok in checks:
    bad += not ok
    print(("ok   " if ok else "MISS ") + name)
print("misses:", bad, "of", len(checks))
sys.exit(1 if bad else 0)
