# 02 · Criterion, budget and damping failures

These runs all share one hypothesis: *the episode would pass if only it were
given more time, less speed, or more damping on the object.* All of them were
executed on the 22.80% era baseline (2026-12-06..09, before the yaw/couple fix),
so read them as relative to that baseline, not to 94.8% or 98.3%.

## More budget

| Arm | Change | Episodes | Success | TRANSPORT timeouts |
|---|---|---:|---:|---:|
| `eval_budget700.json` | step budget 500 → 700 | 128 | **19.53%** (25) | 103 |
| baseline of the era | — | 500 | 22.80% (114) | 379 |

Doubling the budget did not help: the same episodes still time out, they just
time out later. 100% of the loss is TRANSPORT (every other stage is 100%), and
the failure is a sustained oscillation that does not decay in time. **A time
shortage and a damping shortage look identical in a success-rate column but they
are not**; this run is what proved it was the latter.

## Sync-with-grid damping (A/B)

| Arm | Episodes | Success | TRANSPORT timeouts |
|---|---:|---:|---:|
| `eval_damp_A.json` | 128 | 21.88% (28) | 100 |
| `eval_damp_B.json` | 128 | 21.88% (28) | 100 |
| `eval_transport_damp_128.json` | 128 | 17.19% (22) | 105 |
| `eval_transport_dampA_500.json` | 500 | 20.20% (101) | **394** |

The two arms are byte-for-byte identical in result, i.e. the A/B contrast was
below the resolution of the metric — the first sign that single-factor probing on
this system cannot discriminate.

`eval_transport_dampA_500.json` is the "near-target speed limit" idea taken to
500 episodes: 394 of 500 TRANSPORT timeouts, success 20.20%. Slowing the approach
does not remove the residual spin; it removes what little excitation the contact
was getting.

## Object PD damping sweep

| Arm | Parameter | Episodes | Success | TRANSPORT timeouts |
|---|---|---:|---:|---:|
| `eval_pd_probe_128.json` | first probe | 128 | 59.38% (76) | 51 |
| `eval_pd_R10.json` | radius 1.0 | 128 | 64.06% (82) | 45 |
| `eval_pd_R12.json` | radius 1.2 | 128 | 64.06% (82) | 46 |
| `eval_pd_KP50.json` | kp 50 | 128 | 65.62% (84) | 44 |
| `eval_pd_kp50_500.json` | kp 50, 500 ep | 500 | 66.00% (330) | 165 |
| `eval_pd_kw04_128.json` | kw 0.4 | 128 | 66.41% (85) | 43 |
| `eval_pd_kw10_128.json` | kw 1.0 | 128 | 74.22% (95) | 32 |
| `eval_pd_kw10_collect_500.json` | kw 1.0, 500 ep | 500 | 71.60% (358) | 136 |
| `eval_pd_diag_128.json` | diagnostic rerun | 128 | 65.62% (84) | 44 |

This sweep did work — 65.6% → 74.2% at 128 episodes, 71.6% at 500 — and it is the
reason `--pd-radius` became a first-class flag. But it tops out around 72–74%
because **`--pd-kw` damps the object's angular velocity, and only its `wz`
component under this controller**; it cannot damp the roll/pitch the interface
never commands. Every arm here still fails through TRANSPORT timeouts with zero
or near-zero drops.

## Broken-probe runs (kept as evidence of what a bad config looks like)

| Arm | Episodes | Success | Signature |
|---|---:|---:|---|
| `sanity_pd_off_32.json` | 32 | 12.50% (4) | 28/32 TRANSPORT timeouts, all other stages 100% |
| `dbg_pd_probe_32.json` | 32 | 3.12% (1) | **LIFT 30/32 failed** — grasp never established |
| `eval_transport_pd_probe_128.json` | 128 | 1.56% (2) | **LIFT 123/128 failed** — same |

The last two are not "policy got worse"; they are a broken grasp configuration
where the gripper never closes on the block. Signature to recognise: LIFT stage
failure rate near 100% while GRASP still reports pass. Worth keeping because the
stage counter tells you instantly which stage to debug.

## Verdict

More time, less speed, and object-level damping are all dead ends for the
residual rotation, because none of them acts on the roll/pitch of the block. The
`wz` damping line did yield a real 5–9 pp and was kept as `--pd-radius`
(now `0` in the locked baseline, since the light grip made it unnecessary).
