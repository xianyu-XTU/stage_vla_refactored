#!/bin/bash
# 3x / 5x yaw limit quick test (128 episodes each), P-D kw=1.0 as the anti-spin actuator
cd /home/xtu/stage_vla || exit 1
export OMNI_KIT_ACCEPT_EULA=YES
PY=~/env_isaaclab/bin/python

for LIM in 0.06 0.10; do
  TAG=$(echo "$LIM" | tr -d '.')
  echo "[RUN] yaw_limit=$LIM -> /tmp/yaw_$TAG.log  $(date '+%F %T')"
  STAGE_YAW_LIMIT=$LIM $PY -u eval_wz_ablation.py \
    --episodes 128 --num-envs 32 --headless --seed 61081 \
    --pd-radius 0.060 --pd-kp 0.50 --pd-kd 0.10 \
    --pd-kw 1.0 --wz-deadband 0.0 --global-dyaw-scale 1.0 \
    --output-json output/eval_yaw_${TAG}.json > /tmp/yaw_${TAG}.log 2>&1
  echo "[RUN] yaw_limit=$LIM exit=$? $(date '+%F %T')"
  grep -A14 "EVALUATION SUMMARY" /tmp/yaw_${TAG}.log | head -16
done
echo "[DONE] $(date '+%F %T')"
