# 05 · The 1.5 N baseline (the ceiling this project started from)

Six seeds × 500 episodes at the validated 1.5 N / 1.8 mm / `MIN_FORCE` 1.0 N /
`COUPLE=1` / `YAW_LIMIT=0.10` setting, before any light-grip work.

| Seed | Success | TRANSPORT timeouts | LIFT timeouts | ALIGN failures |
|---|---:|---:|---:|---:|
| 60577 | 94.80% (474) | 24 | 0 | 1 |
| 61966 | 94.20% (471) | 27 | 0 | 2 |
| 62051 | 96.20% (481) | 18 | 1 | 0 |
| 63969 | 93.80% (469) | 30 | 1 | 0 |
| 68008 | 96.20% (481) | 16 | 0 | 3 |
| 69171 | 93.60% (468) | 30 | 0 | 1 |
| **pooled** | **94.80% (2844/3000)** | 145 | 2 | 7 |

95% CI on the pooled figure: 94.01–95.59%.

## Why this is in a failure archive

Because the number this project originally reported — 96.20%, from seed 61081
alone — was **the upper edge of this distribution, not the mean.** Single-seed
claims at 500 episodes carry about ±1.5 pp of selection bias, and the 6-seed
spread here is 2.6 pp (93.60–96.20). The 96.20% figure survived as the headline
for a while; it should not have.

Two consequences that shaped everything after:

1. **Only pooled multi-seed numbers are quotable.** The locked baseline therefore
   reports 2500 pooled episodes, not a best seed.
2. **The failure structure was finally measured properly.** Of 3000 episodes:
   145 TRANSPORT timeouts (92.9% of failures), 7 ALIGN vetoes, 2 LIFT timeouts,
   1 drop, 1 DESCEND failure. Earlier narrations claiming "zero drops" were
   wrong — there was one, plus one DESCEND failure.

Median residual `|wz|` on the timing-out episodes at 1.5 N is 0.964 rad/s against
a 1.0 rad/s gate, with relative distance 2.3 mm and speed 0.0138 m/s. Position and
linear speed already pass; the angular gate alone is what fails. This is the
measurement that motivated the light-grip direction and, later, the discovery
that at 1.0 N the limiting axis changes from `wz` to `wx`/`wy`.

## Configuration of these runs

```
STAGE_GRIP_INITIAL_FORCE=1.5
STAGE_GRIP_MIN_FORCE=1.0
STAGE_GRIP_MAX_COMP=0.0018
STAGE_GRIP_COUPLE=1
STAGE_YAW_LIMIT=0.10
--num-envs 32
weights: r4 distilled (transport.pt 226921 B)
```

`ms20/summary.json` records the seed list, the grip string and the reference seed
(61081 = 96.20%) for these runs. `--pd-radius` is not stored in that summary; the
era's exact flag value is in `output/ms20/ms20_driver.log` on the eval host.
