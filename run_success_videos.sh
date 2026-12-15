#!/usr/bin/env bash
# Record mp4s of SUCCESSFUL episodes, two configs, same seed 69171, 32 eps (batch 1).
# Targets are envs known to succeed from output/force_diag_s69171.jsonl (batch 1).
set -uo pipefail
cd ~/stage_vla

export ISAACSIM_ASSET_ROOT=/home/xtu/isaac_local
export TMPDIR=$HOME/.cache/isaac_assets
export OMNI_KIT_ACCEPT_EULA=YES
export STAGE_GRIP_INITIAL_FORCE=1.0
export STAGE_GRIP_MIN_FORCE=0.5
export STAGE_GRIP_MAX_COMP=0.0015
export STAGE_GRIP_COUPLE=1
export STAGE_FAIL_VIDEO_WIDTH=480
export STAGE_FAIL_VIDEO_HEIGHT=360
export STAGE_FAIL_VIDEO_FPS=20
export STAGE_FAIL_VIDEO_TARGETS="1:0:ok,1:7:ok,1:15:ok,1:23:ok,1:29:ok,1:31:ok"

run_one () {
  local tag="$1"
  local yaw="$2"
  local dir="output/success_videos_${tag}_ep32_s69171"
  mkdir -p "${dir}"
  echo "=== ${tag}  STAGE_YAW_LIMIT=${yaw}  -> ${dir}"
  STAGE_YAW_LIMIT="${yaw}" STAGE_FAIL_VIDEO_DIR="${dir}" \
    ~/env_isaaclab/bin/python eval_policy_500.py \
      --episodes 32 --num-envs 32 --headless --seed 69171 --pd-radius 0 \
      --output-json "${dir}/eval.json" > "${dir}/run.log" 2>&1
  local rc=$?
  echo "=== ${tag} rc=${rc} videos=$(ls -1 "${dir}"/*.mp4 2>/dev/null | wc -l)"
}

run_one y001 0.01
run_one base 0.10
echo "ALL DONE"
