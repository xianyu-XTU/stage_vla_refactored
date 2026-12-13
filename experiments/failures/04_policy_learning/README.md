# 04 · Policy-learning failures

Learning-based attempts on the TRANSPORT stage, plus the calibration runs that
established the baseline they were measured against.

## Starting point

| Arm | Episodes | Success | TRANSPORT timeouts |
|---|---:|---:|---:|
| `eval_policy_500.json` (2026-12-06) | 500 | **22.80%** (114) | **379** |
| `eval_smoke.json` (first smoke test) | 64 | 23.44% (15) | 49 |

Every stage except TRANSPORT is already at or near 100%. The whole task fails in
one stage, and inside that stage the residual spin is the single cause. That
diagnosis was available on day one and it is why later work went to grip/yaw
rather than to perception or planning.

## DAgger rounds

| Arm | Teacher / student | Episodes | Success | TRANSPORT timeouts |
|---|---|---:|---:|---:|
| `eval_transport_dagger_pure_500.json` | DAgger r1, pure student | 500 | **68.80%** (344) | 151 |
| `eval_transport_r2_pure_500.json` | DAgger r2, pure student | 500 | **66.00%** (330) | 162 |
| `eval_wz_collect_r2_500.json` | r2 with `wz` collection enabled | 500 | 67.00% (335) | 160 |
| `eval_r4_teacher_500.json` | r4 teacher (privileged damping) | 500 | **91.60%** (458) | 35 |
| `eval_r4_pure_500.json` | r4 student, no damping | 500 | **90.20%** (451) | 45 |

Three readings:

1. **The student is within 1.4 pp of its teacher** (91.60% → 90.20%). Distillation
   is not the bottleneck; the teacher is. Effort spent on better distillation has
   a hard ceiling at the teacher's own score.
2. **The teacher's advantage is itself small** (35 vs 45 timeouts out of 500),
   because the privileged signal (`--pd-kw`) only damps the object's `wz`. It
   cannot teach roll/pitch correction — the action space has no channel for it.
3. r2 is worse than r1 (66.00% vs 68.80%). Extra DAgger rounds did not accumulate
   authority; the residual error is not a state-distribution problem, so adding
   rollouts only adds variance.

`transport_r4_weights/transport.pt` hashes to
`C723BC840E4EA4E1…DD4A04` — **the same file as the currently locked baseline
weight**. So the 90.20% above and today's 98.32% are the same policy; the entire
+8.12 pp came from grip force, not from learning. That is the single most useful
fact in this archive.

## Yaw scale calibration

| Arm | `STAGE_YAW_LIMIT` | Episodes | Success | TRANSPORT timeouts |
|---|---:|---:|---:|---:|
| `eval_yaw_006.json` | 0.06 | 128 | 71.88% (92) | 35 |
| `eval_yaw_010.json` | 0.10 | 128 | 76.56% (98) | 28 |
| `eval_yaw_010_500.json` | 0.10 | 500 | **76.60%** (383) | 104 |

Yaw scale was genuinely effective (+4.7 pp at 128 episodes, +5.0 pp at 500) and
became part of the baseline. Its ceiling is structural: the yaw command passes
through a fixed `1/N` transfer ratio, so beyond ~0.10 the ALIGN stage starts to
pay for it (see `01_action_interface`, yaw 0.14 arms lose ALIGN).

## REACH RL (no JSON survives)

Retraining REACH by RL from scratch measured **0/128** and is recorded in the
handover notes only; the weights remain at
`output/rl_from_scratch/weights/reach.pt` (223345 B, sha256 `A8FE4E3D…`). The
frozen REACH policy is a reaching primitive with no residual error worth
optimising; RL replaced a working controller with a non-working one.

## Verdict

Policy learning is the wrong tool for this task's residual error:

- the student already matches the teacher (1.4 pp),
- the teacher only damps `wz`,
- the action space cannot express roll/pitch correction,
- and the same weights score 90.20% or 98.32% depending purely on grip force.

Weight-level work is exhausted. Nothing in this folder should be re-run.
