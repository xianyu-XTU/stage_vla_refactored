"""CPU self-test for the STAGE_RP_HOOK wrapper (no Isaac, no GPU).

Run from the repo root after patch_rp_control.py:
    python selftest_rp_control.py

Checks
  1. identity quaternion + A1   -> correction ~ 0 (this is what the ORIGINAL
     carry_leveling path gets catastrophically wrong: it reads wxyz as xyzw)
  2. 20 deg tilt about x + A1   -> out[:,3] ~ -0.349, out[:,4] ~ 0
  3. A2 only, omega=(1.0,0.5,0) -> out[:,3:5] = (-0.02, -0.015)
  4. A1+A2 combo                -> leveling survives the clamp (|out[:,3]| > 0.3)
  5. A2 outside radius          -> no effect
  6. A2 in GRASP                -> no effect (TRANSPORT only)
  7. a_xyz / dyaw / gripper channels are never touched
"""

from __future__ import annotations

import math
import os

import torch

from action.franka.controller.franka_controller import FrankaController


def make_state(quat_wxyz, omega_xy, rel_xy=0.01, xyz=(0.0, 0.0, 0.0)):
    n = quat_wxyz.shape[0]
    return {
        "object_quaternion": quat_wxyz.clone(),
        "physical_grasp": torch.ones(n, dtype=torch.bool),
        "object_angular_velocity": torch.tensor(
            [[omega_xy[0], omega_xy[1], 0.0]] * n, dtype=torch.float32
        ),
        "object_position": torch.tensor([[rel_xy, 0.0, 0.05]] * n, dtype=torch.float32),
        "support_position": torch.zeros((n, 3), dtype=torch.float32),
    }


def run(ctrl, action_name, state, n=1):
    action = torch.zeros((n, 5), dtype=torch.float32)
    action[:, 0] = 0.001
    action[:, 3] = 0.01
    action[:, 4] = 1.0
    return ctrl.to_isaac_action(action_name, action, state=state)


def main() -> int:
    ctrl = FrankaController(environment=None, device=torch.device("cpu"))
    fails = []

    def check(name, cond, detail=""):
        print(("  ok   " if cond else "  FAIL ") + name + ("   " + detail if detail else ""))
        if not cond:
            fails.append(name)

    # --- 1. identity quaternion under A1: the repo's native path would emit a
    #        0.35 rad phantom correction here; the wrapper must emit ~0.
    os.environ.update(STAGE_CARRY_LEVELING="1", STAGE_RP_DAMP_K="0.0")
    state = make_state(torch.tensor([[1.0, 0.0, 0.0, 0.0]]), (0.0, 0.0))
    out = run(ctrl, "TRANSPORT", state)
    print("1. identity + A1     out[3:5] =", out[0, 3:5].tolist())
    check("identity -> ~0 correction", out[0, 3:5].abs().max().item() < 1e-3)

    # --- 2. 20 deg tilt about x -> bounded counter-pitch
    half = math.radians(20.0) / 2.0
    q_tilt_x = torch.tensor([[math.cos(half), math.sin(half), 0.0, 0.0]])  # wxyz
    state = make_state(q_tilt_x, (0.0, 0.0))
    out = run(ctrl, "TRANSPORT", state)
    print("2. 20deg tilt(x)+A1  out[3:5] =", out[0, 3:5].tolist())
    check(
        "tilt x -> |corr| ~ 0.349",
        abs(out[0, 3].item() + 0.349) < 0.01 and abs(out[0, 4].item()) < 1e-3,
    )

    # --- 3. A2 only
    os.environ.update(STAGE_CARRY_LEVELING="0", STAGE_RP_DAMP_K="0.03")
    state = make_state(torch.tensor([[1.0, 0.0, 0.0, 0.0]]), (1.0, 0.5))
    out = run(ctrl, "TRANSPORT", state)
    print("3. A2 only           out[3:5] =", out[0, 3:5].tolist())
    check(
        "A2 saturated delta (-0.02,-0.015)",
        abs(out[0, 3].item() + 0.02) < 1e-4 and abs(out[0, 4].item() + 0.015) < 1e-4,
    )

    # --- 4. combo: leveling must survive A2's clamp
    os.environ.update(STAGE_CARRY_LEVELING="1", STAGE_RP_DAMP_K="0.03")
    state = make_state(q_tilt_x, (1.0, 0.0))
    out = run(ctrl, "TRANSPORT", state)
    print("4. A1+A2 combo       out[3:5] =", out[0, 3:5].tolist())
    check("combo keeps A1 (|out3|>0.3)", abs(out[0, 3].item()) > 0.3)

    # --- 5. outside radius
    os.environ.update(STAGE_CARRY_LEVELING="0", STAGE_RP_DAMP_K="0.03")
    state = make_state(torch.tensor([[1.0, 0.0, 0.0, 0.0]]), (1.0, 1.0), rel_xy=0.2)
    out = run(ctrl, "TRANSPORT", state)
    print("5. outside radius    out[3:5] =", out[0, 3:5].tolist())
    check("no effect outside 0.06 m", out[0, 3:5].abs().max().item() < 1e-6)

    # --- 6. A2 in GRASP must not fire
    state = make_state(torch.tensor([[1.0, 0.0, 0.0, 0.0]]), (1.0, 1.0))
    out = run(ctrl, "GRASP", state)
    print("6. A2 in GRASP       out[3:5] =", out[0, 3:5].tolist())
    check("A2 inert outside TRANSPORT", out[0, 3:5].abs().max().item() < 1e-6)

    # --- 7. untouched channels
    os.environ.update(STAGE_CARRY_LEVELING="1", STAGE_RP_DAMP_K="0.03")
    state = make_state(q_tilt_x, (1.0, 1.0))
    out = run(ctrl, "TRANSPORT", state)
    check("shape is [N,7]", tuple(out.shape) == (1, 7))
    # baseline behaviour: a_xyz is scaled by the 5 mm translation limit, and
    # HOLDING actions force the gripper channel to -|a|
    check("a_xyz = action*0.005", abs(out[0, 0].item() - 0.001 * 0.005) < 1e-9)
    check("gripper = -|a| for HOLDING", abs(out[0, 6].item() + 1.0) < 1e-6)

    print()
    if fails:
        print("FAILED: %d check(s) -> %s" % (len(fails), ", ".join(fails)))
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
