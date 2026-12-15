#!/usr/bin/env bash
# Resume: full confirmation of the Y001 baseline (yaw 0.01) on 3 seeds x 500 episodes.
# Uses run_baseline_9832.sh, which now exports STAGE_YAW_LIMIT=0.01 itself.
set -uo pipefail
cd ~/stage_vla
export ISAACSIM_ASSET_ROOT=/home/xtu/isaac_local
export TMPDIR=$HOME/.cache/isaac_assets
export OMNI_KIT_ACCEPT_EULA=YES

for SEED in 69171 65136 66760; do
  echo "=== seed ${SEED} 500 eps"
  bash run_baseline_9832.sh "${SEED}" 500 > "output/y001_confirm_s${SEED}_ep500.log" 2>&1
  echo "=== seed ${SEED} rc=$?"
done

echo "=== summary"
~/env_isaaclab/bin/python eval_stat.py \
  output/baseline_9832_s69171_ep500.json \
  output/baseline_9832_s65136_ep500.json \
  output/baseline_9832_s66760_ep500.json
echo "ALL DONE"
