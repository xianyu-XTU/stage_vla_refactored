#!/usr/bin/env bash
set -euo pipefail

# 在 ~/stage_vla 根目录执行：
#   chmod +x run_round2_improve.sh
#   ./run_round2_improve.sh

REPO_DIR="${REPO_DIR:-$HOME/stage_vla}"
PY_BIN="${PY_BIN:-$HOME/env_isaaclab/bin/python}"
SANDBOX_WEIGHTS="${REPO_DIR}/output/transport_r2_weights"

export OMNI_KIT_ACCEPT_EULA=YES
cd "${REPO_DIR}"

echo "[1/4] 128 回合抑旋快测 (全程冻结 dyaw + 死区温和反旋 kw=0.35 + GRASP 偏航归因)..."
${PY_BIN} eval_wz_ablation.py \
  --episodes 128 --num-envs 32 --headless --seed 61081 \
  --pd-radius 0.060 --pd-kp 0.50 --pd-kd 0.10 \
  --pd-kw 0.35 --wz-deadband 0.25 --global-dyaw-scale 0.0 \
  --output-json output/eval_wz_ablation_128.json

echo "[2/4] 500 回合精英 DAgger 采数 (基于当前已部署的 68.8% 权重，只留 |wz|<=0.45 轨迹)..."
${PY_BIN} eval_wz_ablation.py \
  --episodes 500 --num-envs 32 --headless --seed 61081 \
  --pd-radius 0.060 --pd-kp 0.50 --pd-kd 0.10 \
  --pd-kw 0.35 --wz-deadband 0.25 --global-dyaw-scale 0.0 \
  --collect-dagger-out output/transport_dagger_r2.pt \
  --near-oversample 4 --dagger-max-wz 0.45 \
  --output-json output/eval_wz_collect_r2_500.json

echo "[3/4] 沙盒热启动微调 transport.pt (不改动 action/franka/weight/)..."
mkdir -p "${SANDBOX_WEIGHTS}"
cp -f action/franka/weight/*.pt "${SANDBOX_WEIGHTS}/"

${PY_BIN} train_action.py \
  --action TRANSPORT \
  --dataset output/transport_dagger_r2.pt \
  --start-weight action/franka/weight/transport.pt \
  --output "${SANDBOX_WEIGHTS}/transport.pt" \
  --epochs 30 \
  --batch-size 256 \
  --learning-rate 1e-4 \
  --overwrite

echo "[4/4] 关闭全部辅助钩子，验证第 2 轮纯权重 500 回合成功率..."
${PY_BIN} eval_wz_ablation.py \
  --weights-dir "${SANDBOX_WEIGHTS}" \
  --episodes 500 --num-envs 32 --headless --seed 61081 \
  --pd-radius 0.0 --global-dyaw-scale 1.0 \
  --output-json output/eval_transport_r2_pure_500.json
