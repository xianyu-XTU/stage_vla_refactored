# Carry leveling (A1) and roll/pitch damping (A2) — falsified

Two mechanisms were proposed to attack the residual failures of the locked
`F10_C0015` baseline (98.32%, 2458/2500). Both were implemented, unit-tested and
measured. **Neither moves the success rate.** This directory keeps the code and
the raw JSON so the negative result does not get re-run.

Baseline under test: `config/baseline_9832.json` (1.0 N / 1.5 mm / couple / yaw 0.10),
weights unchanged (`C723BC84…` transport).

## 1. What was actually implemented

The proposed patch had to be rewritten before it could run. Four defects were
found by reading the real source, not by running it:

| # | Defect in the proposal | Consequence | Fix used here |
|---|---|---|---|
| 1 | `object_local_up_axis=(0.0, 0.0, 1.0)` (a tuple) | `franka_controller.py:48` only accepts `{None, "y", "-y", "z"}` → `ValueError` at construction, so A1 and the combo group crash before episode 1 | pass `"z"`; validation kept |
| 2 | Native `carry_leveling` feeds `state["object_quaternion"]` (Isaac `root_quat_w`, **wxyz**) into `upright.py`, which unpacks `x, y, z, w` | the correction is computed from a wrong axis triple. This path has never been enabled before, which is why the bug was still there | reorder `q[:, [1, 2, 3, 0]]` before calling the native function |
| 3 | A2 clamps the *sum* to ±0.02 rad | in the combo group this clamps A1's absolute correction (up to 0.35 rad) back to 0.02, i.e. A1 is silently disabled | clamp bound is `max(0.02, carry_leveling_max_rad)` when A1 is on |
| 4 | `set -euo pipefail` + `timeout … \| tee` | the first failing seed aborts the whole matrix | per-seed `rc` recorded, loop continues; JSON presence is the resume key |

Two more, found while running: the runner used `GROUPS`, which is a **bash
reserved array variable** (group IDs), so the group list silently became `1000`;
and a stage-filter variable was read outside its defining branch (`UnboundLocalError`
on the first open action). Both fixed; the variable is now `RP_GROUPS`.

Design choice: nothing in `eval_policy_500.py` was touched. The whole experiment
is one env-gated wrapper appended to `FrankaController.to_isaac_action`
(`scripts/patch_rp_control.py`, `--revert` restores the byte-identical backup).
With no environment variable set the wrapper returns the original tensor
unchanged — verified by the `BASE_REF` arm of the screen, which reproduces the
baseline distribution.

Knobs (all default off):

```
STAGE_CARRY_LEVELING=1            A1 on
STAGE_CARRY_LEVELING_MAX_RAD      per-step cap, default 0.35
STAGE_CARRY_STAGES                optional whitelist, e.g. TRANSPORT
STAGE_RP_DAMP_K=0.03              A2 gain on [3:5]
STAGE_RP_DAMP_SIGN                -1 (counter-rotation), +1 available
STAGE_RP_DAMP_LIMIT               per-step cap, default 0.02 rad
STAGE_RP_DAMP_RADIUS              near-zone radius, default 0.060 m
```

`scripts/selftest_rp_control.py` is a CPU-only test (no Isaac, no GPU) covering
7 properties, including "identity quaternion must give zero correction" — the
exact case the native path gets wrong.

## 2. A1: leveling the carried cube destroys the grasp

Transported cube is only held by friction between two fingertips. Commanding a
wrist roll/pitch rotation does not rotate the cube: it levers it out.

32 episodes, seed 69171, everything else at the locked baseline:

| variant | cap | scope | success | failure |
|---|---|---|---|---|
| A1 as proposed | 0.35 rad | all HOLDING stages | **0/32** | LIFT failed 32/32 (cube ejected while lifting) |
| A1 scaled | 0.02 rad | all HOLDING stages | **3/32** | 6 drops, 5 ALIGN vetoes |
| A1 scaled | 0.02 rad | TRANSPORT only | **17/32** | 8 drops |

0.35 rad/step is ~20°, i.e. 17× the normal action scale (`yaw_limit_rad` is 0.02,
`STAGE_YAW_LIMIT=0.10`). Even at the correct scale, and even restricted to
TRANSPORT, the mechanism loses far more grasps than it saves.

Diagnostic printed once per run by the wrapper during these tests:

```
[RP-HOOK/A1] quat_wxyz0=[-0.   -0.    0.096  0.995] corr0=[0.1927 0.]
```

`w = 0.995` sits in slot 3 → the state quaternion is indeed wxyz, and the
unmodified native path was reading it as xyzw. That is defect 2, measured.

## 3. A2: damping trades every timeout for a drop or an ALIGN veto

3 seeds × 128 episodes, same seeds, same directory, identical N per arm
(`results/ep128_screen/`):

| group | 65136 | 66760 | 69171 | merged | LIFT fail/to | TR drop/to | ALIGN |
|---|---|---|---|---|---|---|---|
| `BASE_REF` | 99.22 | 96.09 | 99.22 | **377/384 = 98.18%** | 0/2 | 0/5 | 0 |
| `A2_RPDAMP_003` | 98.44 | 97.66 | 98.44 | **377/384 = 98.18%** | 0/2 | 2/0 | 3 |

Identical totals, different failure taxonomy: **5 TRANSPORT timeouts became
2 drops + 3 ALIGN vetoes**. Damping the object's world `wx/wy` through the
fingers stops the rotation, but the cube then either slips (drop) or arrives
with a residual tilt that the ALIGN gate rejects. There is no arm where the
count goes down.

Note also that A2 narrows the per-seed spread (96.09–99.22 → 97.66–98.44).
With 3 seeds × 128 episodes this is not evidence of improvement: it is the same
total failure count redistributed, and 128-episode arms cannot resolve anything
below ~3 pp (see `experiments/light_grip/README.md` §statistics).

## 4. Why this closes the roll/pitch route

A1 and A2 both assume the wrist can steer the carried cube. The earlier
`experiments/failures/` analysis already showed the 5-D action interface has no
transmitted roll/pitch authority (`cmd_droll = cmd_dpitch = 0.0000`, and
`|obj wz| / |ee wz| = 0.0146`). These two runs measure what happens when that
missing authority is synthesised anyway: the grasp absorbs it as slip, not as
rotation.

Consequences for future work:

- do not spend 3 × 500 episodes on either arm — the screen has the answer;
- do not re-enable native `carry_leveling` without fixing the quaternion order;
- the remaining +1.5 pp is in the grasp itself (contact symmetry / finger force
  balance), not in the wrist.

## 5. Layout

```
scripts/patch_rp_control.py      wrapper patch + --revert, py_compile self-check
scripts/selftest_rp_control.py   7 CPU assertions
scripts/run_rp_ab.sh             matrix runner (RP_GROUPS, per-seed rc, resume)
scripts/summarize_rp_ab.py       per-seed table + failure mix
results/ep32_smoke/              5 JSONs: A1 0.35, A1 0.02, A1 0.02/TRANSPORT, combo, A2
results/ep128_screen/            6 JSONs: BASE_REF x3, A2 x3
```

Reproduce:

```bash
cd ~/stage_vla
~/env_isaaclab/bin/python patch_rp_control.py
~/env_isaaclab/bin/python selftest_rp_control.py     # expect ALL CHECKS PASSED
RP_GROUPS=BASE_REF,A2_RPDAMP_003 EPISODES=128 SEEDS="65136 66760 69171" ./run_rp_ab.sh
~/env_isaaclab/bin/python summarize_rp_ab.py output/rp_ab_ep128
~/env_isaaclab/bin/python patch_rp_control.py --revert
```
