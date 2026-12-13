#!/usr/bin/env bash
set -euo pipefail

# 轻夹参数探底对比实验（固定难种子 69171，纯 r4 权重 --pd-radius 0，完全对齐 94.8% 复验口径）
#
# 用法（在 ~/stage_vla 根目录执行）：
#   chmod +x run_light_grip_probe_v2.sh
#   ./run_light_grip_probe_v2.sh                  # 默认 500 回合 × 6 组（约 65 分钟，支持断点续跑）
#   EPISODES=128 ./run_light_grip_probe_v2.sh     # 快筛模式：128 回合 × 6 组（约 16 分钟）

REPO_DIR="${REPO_DIR:-$HOME/stage_vla}"
PY_BIN="${PY_BIN:-$HOME/env_isaaclab/bin/python}"
SEED="${SEED:-69171}"
EPISODES="${EPISODES:-500}"
NUM_ENVS="${NUM_ENVS:-32}"
OUT_DIR="${REPO_DIR}/output/light_grip_probe_v2_ep${EPISODES}_s${SEED}"

export ISAACSIM_ASSET_ROOT="${ISAACSIM_ASSET_ROOT:-/home/xtu/isaac_local}"
export TMPDIR="${TMPDIR:-$HOME/.cache/isaac_assets}"
export OMNI_KIT_ACCEPT_EULA=YES
export STAGE_GRIP_COUPLE=1
export STAGE_YAW_LIMIT=0.10

cd "${REPO_DIR}"
mkdir -p "${OUT_DIR}"

run_one() {
    local tag="$1"
    local init_f="$2"
    local min_f="$3"
    local comp="$4"
    local out_json="${OUT_DIR}/eval_${tag}.json"
    local out_log="${OUT_DIR}/run_${tag}.log"

    if [[ -s "${out_json}" ]]; then
        echo "[SKIP] ${tag} 已有结果：${out_json}"
        return 0
    fi

    echo ""
    echo ">>> [RUN] ${tag} | seed=${SEED} ep=${EPISODES} | INIT_F=${init_f}N MIN_F=${min_f}N COMP=${comp}m COUPLE=1 YAW=0.10"
    STAGE_GRIP_INITIAL_FORCE="${init_f}" \
    STAGE_GRIP_MIN_FORCE="${min_f}" \
    STAGE_GRIP_MAX_COMP="${comp}" \
    STAGE_GRIP_COUPLE=1 \
    STAGE_YAW_LIMIT=0.10 \
    timeout 2700 ${PY_BIN} eval_policy_500.py \
      --episodes "${EPISODES}" --num-envs "${NUM_ENVS}" --headless --seed "${SEED}" \
      --pd-radius 0 \
      --output-json "${out_json}" \
      2>&1 | tee "${out_log}"

    if [[ ! -s "${out_json}" ]]; then
        echo "[FAIL] ${tag} 未产出 JSON（看 ${out_log}），跳过该组继续下一组"
        return 1
    fi
    return 0
}

FAILED_TAGS=()

# 1~3 档：固定 INIT_F=1.5N，纯降最大压缩量 MAX_COMP（1.8mm -> 1.5 / 1.2 / 1.0mm）
# 4~6 档：同步下探初始夹力（1.5N -> 1.2N / 1.0N），MIN_F 同步下放到 0.5N 防截断
for spec in \
    "F15_C0015 1.5 1.0 0.0015" \
    "F15_C0012 1.5 1.0 0.0012" \
    "F15_C0010 1.5 1.0 0.0010" \
    "F12_C0015 1.2 0.5 0.0015" \
    "F10_C0015 1.0 0.5 0.0015" \
    "F10_C0012 1.0 0.5 0.0012"
do
    read -r tag f m c <<< "${spec}"
    if ! run_one "${tag}" "${f}" "${m}" "${c}"; then
        FAILED_TAGS+=("${tag}")
    fi
done

echo ""
if (( ${#FAILED_TAGS[@]} > 0 )); then
    echo "[WARN] 以下组别未产出结果，总结报告将跳过它们：${FAILED_TAGS[*]}"
fi

echo ">>> 正在生成对比实验总结报告..."
${PY_BIN} summarize_light_grip_probe.py \
  --probe-dir "${OUT_DIR}" \
  --baseline-json "${REPO_DIR}/output/ms20/eval_ms_${SEED}.json" \
  --baseline-log "${REPO_DIR}/output/ms20/run_${SEED}.log" \
  --seed "${SEED}" \
  --episodes "${EPISODES}" \
  --out-md "${OUT_DIR}/轻夹探底对比实验总结.md"
