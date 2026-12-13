# 01 · Action interface failures

Every experiment here tried to fix the residual cube rotation by **changing what
the policy outputs**, without changing the action contract. All of them are
bounded by the same fact: `isaac_action[:, 3:5]` (roll, pitch) is identically
zero, so the five-value action space has exactly one rotational degree of freedom
(yaw).

Tags decode as `C<couple>Y<yaw×100>F<force×10>`; this decoding is inferred from
the run tags of that period and matches the configs recorded in `ms20/summary.json`
style logs.

## TRANSPORT direct RL (`eval_transport_128.json`)

| Arm | Episodes | Success | TRANSPORT drops | TRANSPORT timeouts |
|---|---:|---:|---:|---:|
| RL-trained TRANSPORT | 128 | **10.16%** (13) | **79** | 33 |

Training a fresh TRANSPORT policy on teacher rollouts produced the worst drop
rate in the project: 79 of 128 episodes lost the block. The policy has no contact
authority — the only grasp command it controls is a scalar closure, and RL
exploits it by opening under load to reduce the immediate penalty, then drops the
block. Nothing in the reward makes "still holding at the end" dominant.

## Freeze `dyaw` (`eval_wz_ablation_128.json`)

| Arm | Episodes | Success | TRANSPORT timeouts |
|---|---:|---:|---:|
| `dyaw` zeroed | 128 | 65.62% (84) | 44 |

Zeroing the yaw command removed the arm's contribution to the cube's spin but
left the other two angular axes entirely — and there is no channel to act on
them. 44 timeouts, no drops: the failure is pure angular non-convergence.

## r5 distillation arms (single seed 69171, unless noted)

| Tag | Config | Episodes | Success | TRANSPORT timeouts | ALIGN failures |
|---|---|---:|---:|---:|---:|
| `r5_C0Y014` | couple off, yaw 0.14 | 128 | 89.84% | 10 | 3 |
| `r5_C1Y010` | couple on, yaw 0.10 | 128 | 94.53% | 7 | 0 |
| `r5_C1Y014` | couple on, yaw 0.14 | 128 | 87.50% | 14 | 2 |
| `r5_C1Y014F15` | + force 1.5 N | 128 | 96.88% | 3 | 1 |
| `r5b_F12Y014_128` | force 1.2 N | 128 | 93.75% | 5 | 3 |
| `r5b_F15Y010_500` | force 1.5 N, yaw 0.10 | 500 | **96.20%** | 15 | 1 |
| `r5b_F15Y014_500` | force 1.5 N, yaw 0.14 | 500 | 94.60% | 19 | 5 |
| `r5c_F15Y012` | force 1.5 N, yaw 0.12 | 128 | 94.53% | 6 | 1 |
| `r5c_F17Y010` | force 1.7 N | 128 | 92.19% | 8 | 2 |

The best r5 arm (96.20%) is the same number the r4 weights reached with a better
grip, and the r4 teacher itself only reached 91.60%. Distillation cannot exceed
the teacher, and the teacher was itself limited to damping one axis. Ceiling for
this whole direction: ~91.6% on r4-era grip, i.e. below the 94.8% baseline.

## Near-region dead-band (`eval_B1_DB15.json`, `eval_B2_DB20.json`)

| Arm | Dead-band | Episodes | Success | TRANSPORT timeouts | Drops |
|---|---|---:|---:|---:|---:|
| B1 | 15 mm / 0.025 | 500 | 91.20% (456) | **43** | 0 |
| B2 | 20 mm / 0.030 | 500 | 92.00% (460) | **37** | 0 |

Against the 98.40% same-seed baseline with 7 timeouts. Drops stay at zero, so the
degradation is entirely the angular gate. Interpretation: the tiny near-region
`a_xyz` corrections are the only active damper the block has; freezing them
leaves passive contact damping only, and the cube keeps rotating until timeout.

## The diagnostic that explains all of the above

`diagnose_wz_timeseries.json` (seed fixed, one timing-out episode, 32 envs):

```
|obj wz| = 1.3053 rad/s
|ee  wz| = 0.0191 rad/s        ratio 0.0146
f_left  = 2.58 N   f_right = 1.53 N
cmd_dyaw = -0.0185   cmd_droll = 0.0   cmd_dpitch = 0.0
wz_sign_flip_rate = 0.0  → PERSISTENT_SINGLE_SIGN_DRIFT
```

Two facts in one file:

1. The arm is not rotating (0.019 rad/s); the cube rotates inside the grasp
   (1.31 rad/s). So this is a **contact** problem, not a trajectory problem.
2. The two finger forces differ by ~1 N, and the drift never changes sign. An
   asymmetric grasp produces a constant-sign moment; nothing in the action space
   can cancel it, and the controller's roll/pitch outputs are literally zero.

## Verdict

Do not retrain, distill, or filter the TRANSPORT policy to fix residual rotation,
and do not smooth the near-target action. The remaining angular error is a
contact-force asymmetry expressed through two degrees of freedom the interface
cannot command. The only untested lever here is `carry_leveling`, which already
exists in `franka_controller.py` but is not wired in `eval_policy_500.py`'s
controller construction.
