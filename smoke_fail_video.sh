#!/usr/bin/env bash
# Smoke test: 32 episodes (batch 1 only), record env 28 which timed out in TRANSPORT.
set -uo pipefail

export ISAACSIM_ASSET_ROOT=/home/xtu/isaac_local
export TMPDIR=$HOME/.cache/isaac_assets
export OMNI_KIT_ACCEPT_EULA=YES

export STAGE_GRIP_INITIAL_FORCE=1.0
export STAGE_GRIP_MIN_FORCE=0.5
export STAGE_GRIP_MAX_COMP=0.0015
export STAGE_GRIP_COUPLE=1
export STAGE_YAW_LIMIT=0.10

OUT_DIR=$HOME/stage_vla/output/fail_videos_smoke
mkdir -p "${OUT_DIR}"

export STAGE_FAIL_VIDEO_DIR="${OUT_DIR}"
export STAGE_FAIL_VIDEO_TARGETS="1:28:smoke_tr"
export STAGE_FAIL_VIDEO_WIDTH=480
export STAGE_FAIL_VIDEO_HEIGHT=360
export STAGE_FAIL_VIDEO_FPS=20

cd $HOME/stage_vla
~/env_isaaclab/bin/python eval_policy_500.py \
  --episodes 32 --num-envs 32 --headless --seed 69171 --pd-radius 0 \
  --output-json "${OUT_DIR}/eval_smoke.json" 2>&1 | tee "${OUT_DIR}/run.log"

echo "--- files ---"
ls -la "${OUT_DIR}"
