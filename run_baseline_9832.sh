#!/usr/bin/env bash
# 标准基线复现脚本（Y001 · F10_C0015 · yaw 0.01 · 3 种子 1486/1500 = 99.07%）
set -euo pipefail
SEED="${1:-69171}"
EPISODES="${2:-500}"
export ISAACSIM_ASSET_ROOT="${ISAACSIM_ASSET_ROOT:-/home/xtu/isaac_local}"
export TMPDIR="${TMPDIR:-$HOME/.cache/isaac_assets}"
export OMNI_KIT_ACCEPT_EULA=YES
export STAGE_GRIP_INITIAL_FORCE=1.0
export STAGE_GRIP_MIN_FORCE=0.5
export STAGE_GRIP_MAX_COMP=0.0015
export STAGE_GRIP_COUPLE=1
export STAGE_YAW_LIMIT=0.01
cd ~/stage_vla
~/env_isaaclab/bin/python eval_policy_500.py \
  --episodes "${EPISODES}" --num-envs 32 --headless --seed "${SEED}" --pd-radius 0 \
  --output-json "output/baseline_9832_s${SEED}_ep${EPISODES}.json"
