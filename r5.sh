#!/bin/bash
cd /home/xtu/stage_vla || exit 1
export OMNI_KIT_ACCEPT_EULA=YES
STAGE_YAW_LIMIT=0.10 ~/env_isaaclab/bin/python -u eval_wz_ablation.py \
  --episodes 500 --num-envs 32 --headless --seed 61081 \
  --pd-radius 0.060 --pd-kp 0.50 --pd-kd 0.10 \
  --pd-kw 1.0 --wz-deadband 0.0 --global-dyaw-scale 1.0 \
  --output-json output/eval_yaw_010_500.json > /tmp/yaw_010_500.log 2>&1
echo "[DONE] yaw010_500 exit=$? $(date '+%F %T')"
