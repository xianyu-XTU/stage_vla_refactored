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
export STAGE_YAW_LIMIT=0.01
unset STAGE_YAW_OTHER_SCALE || true

OUT=output/verify_yaw001_3seed_ep500
mkdir -p "$OUT"
cp -f output/yaw_multivalue_s69171_ep500/eval_Y001.json "$OUT/eval_ms_69171.json"

for s in 65136 66760; do
  if [[ -s "$OUT/eval_ms_${s}.json" ]]; then echo "[SKIP] $s"; continue; fi
  echo ">>> [RUN] Y001 seed=$s"
  timeout 3000 ~/env_isaaclab/bin/python eval_policy_500.py \
    --episodes 500 --num-envs 32 --headless --seed "$s" --pd-radius 0 \
    --output-json "$OUT/eval_ms_${s}.json" 2>&1 | tee "$OUT/run_${s}.log" | tail -n 2
done

~/env_isaaclab/bin/python - <<'EOF'
import json
tot = 0
for s in (65136, 66760, 69171):
    d = json.load(open("output/verify_yaw001_3seed_ep500/eval_ms_%d.json" % s))
    tot += d["full_successes"]
    st = d["stages"]["TRANSPORT"]
    print("seed %d  %d/%d  %.2f%%  TRdrop=%d TRto=%d ALIGNsteps=%.1f" % (
        s, d["full_successes"], d["episodes"], d["overall_success_rate_pct"],
        st["failed"], st["timed_out"], d["stages"]["ALIGN"].get("avg_pass_steps", 0.0)))
print("Y001 3-seed total %d/1500 = %.2f%%   (baseline 1478/1500 = 98.53%%)" % (tot, 100.0 * tot / 1500))
EOF