#!/usr/bin/env bash
set -uo pipefail
cd ~/stage_vla
export ISAACSIM_ASSET_ROOT=/home/xtu/isaac_local
export TMPDIR=$HOME/.cache/isaac_assets
export OMNI_KIT_ACCEPT_EULA=YES
export STAGE_GRIP_INITIAL_FORCE=1.0
export STAGE_GRIP_MIN_FORCE=0.5
export STAGE_GRIP_MAX_COMP=0.0015
export STAGE_GRIP_COUPLE=1
OUT=output/yaw_sanity
mkdir -p "$OUT"

echo "=== A: yaw 0.10, no OTHER_SCALE (must equal 31/32) ==="
STAGE_YAW_LIMIT=0.10 ~/env_isaaclab/bin/python eval_policy_500.py \
  --episodes 32 --num-envs 32 --headless --seed 69171 --pd-radius 0 \
  --output-json "$OUT/eval_noop.json" 2>&1 | tail -n 4

echo "=== B: yaw 0.10, OTHER_SCALE=0.2 (scaled path) ==="
STAGE_YAW_LIMIT=0.10 STAGE_YAW_OTHER_SCALE=0.2 ~/env_isaaclab/bin/python eval_policy_500.py \
  --episodes 32 --num-envs 32 --headless --seed 69171 --pd-radius 0 \
  --output-json "$OUT/eval_scaled.json" 2>&1 | tail -n 4

~/env_isaaclab/bin/python - <<'EOF'
import json
for tag in ("noop", "scaled"):
    d = json.load(open("output/yaw_sanity/eval_%s.json" % tag))
    print("%-7s success=%d/%d rate=%.2f%% align_steps=%.1f" % (
        tag, d["full_successes"], d["episodes"], d["overall_success_rate_pct"],
        d["stages"]["ALIGN"].get("avg_pass_steps", 0.0)))
EOF