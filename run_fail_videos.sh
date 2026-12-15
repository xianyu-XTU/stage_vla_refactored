#!/usr/bin/env bash
# Replay the 500-episode baseline run (seed 69171) with the observer camera on and
# record only the six episodes that failed in the force_diag run.
set -uo pipefail

export ISAACSIM_ASSET_ROOT=/home/xtu/isaac_local
export TMPDIR=$HOME/.cache/isaac_assets
export OMNI_KIT_ACCEPT_EULA=YES

export STAGE_GRIP_INITIAL_FORCE=1.0
export STAGE_GRIP_MIN_FORCE=0.5
export STAGE_GRIP_MAX_COMP=0.0015
export STAGE_GRIP_COUPLE=1
export STAGE_YAW_LIMIT=0.10

OUT_DIR=$HOME/stage_vla/output/fail_videos_ep500_s69171
mkdir -p "${OUT_DIR}"

export STAGE_FAIL_VIDEO_DIR="${OUT_DIR}/videos"
export STAGE_FAIL_VIDEO_TARGETS="1:28:tr_timeout,8:18:tr_timeout,10:21:tr_timeout,11:21:lift_fail,14:16:tr_timeout,15:19:grasp_timeout"
export STAGE_FAIL_VIDEO_WIDTH=480
export STAGE_FAIL_VIDEO_HEIGHT=360
export STAGE_FAIL_VIDEO_FPS=20

cd $HOME/stage_vla
~/env_isaaclab/bin/python eval_policy_500.py \
  --episodes 500 --num-envs 32 --headless --seed 69171 --pd-radius 0 \
  --output-json "${OUT_DIR}/eval_replay.json" 2>&1 | tee "${OUT_DIR}/run.log"

echo "--- videos ---"
ls -la "${OUT_DIR}/videos"
