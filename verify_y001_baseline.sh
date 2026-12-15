#!/usr/bin/env bash
# Verify the new Y001 baseline: (a) bare default (no STAGE_YAW_LIMIT), (b) run_baseline_9832.sh
set -uo pipefail
cd ~/stage_vla

export ISAACSIM_ASSET_ROOT=/home/xtu/isaac_local
export TMPDIR=$HOME/.cache/isaac_assets
export OMNI_KIT_ACCEPT_EULA=YES
export STAGE_GRIP_INITIAL_FORCE=1.0
export STAGE_GRIP_MIN_FORCE=0.5
export STAGE_GRIP_MAX_COMP=0.0015
export STAGE_GRIP_COUPLE=1
unset STAGE_YAW_LIMIT
unset STAGE_YAW_OTHER_SCALE

echo "=== (a) bare default, no STAGE_YAW_LIMIT, 32 eps"
~/env_isaaclab/bin/python eval_policy_500.py \
  --episodes 32 --num-envs 32 --headless --seed 69171 --pd-radius 0 \
  --output-json output/y001_baseline_default_ep32_s69171.json \
  > output/y001_baseline_default_ep32_s69171.log 2>&1
echo "=== (a) rc=$?"

echo "=== (b) run_baseline_9832.sh 69171 128"
bash run_baseline_9832.sh 69171 128 > output/y001_baseline_ep128_s69171.log 2>&1
echo "=== (b) rc=$?"
echo "ALL DONE"
