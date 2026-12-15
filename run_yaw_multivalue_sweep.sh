#!/usr/bin/env bash
# Phase 1: multi-value STAGE_YAW_LIMIT sweep on the locked F10_C0015 baseline.
# seed 69171, 500 episodes x 6 arms, resumable, ~65 min total.
#
# Differs from the draft in stage_vla_yaw.md:
#   * no `set -e` (a single failed arm used to abort the whole sweep through
#     `timeout ... | tee` + pipefail); each arm records its own return code;
#   * STAGE_YAW_OTHER_SCALE is only exported for the stage-scoped arm, so the
#     five plain arms see an untouched controller.
#
# Usage:  cd ~/stage_vla && ./run_yaw_multivalue_sweep.sh
#         EPISODES=128 ./run_yaw_multivalue_sweep.sh     # quick screen

set -uo pipefail

REPO_DIR="${REPO_DIR:-$HOME/stage_vla}"
PY_BIN="${PY_BIN:-$HOME/env_isaaclab/bin/python}"
SEED="${SEED:-69171}"
EPISODES="${EPISODES:-500}"
NUM_ENVS="${NUM_ENVS:-32}"
OUT_DIR="${REPO_DIR}/output/yaw_multivalue_s${SEED}_ep${EPISODES}"

export ISAACSIM_ASSET_ROOT="${ISAACSIM_ASSET_ROOT:-/home/xtu/isaac_local}"
export TMPDIR="${TMPDIR:-$HOME/.cache/isaac_assets}"
export OMNI_KIT_ACCEPT_EULA=YES
export STAGE_GRIP_INITIAL_FORCE=1.0
export STAGE_GRIP_MIN_FORCE=0.5
export STAGE_GRIP_MAX_COMP=0.0015
export STAGE_GRIP_COUPLE=1

cd "${REPO_DIR}"
mkdir -p "${OUT_DIR}"

echo "[0/6] 注入分阶段 yaw 缩放开关（未设 STAGE_YAW_OTHER_SCALE 时 100% 不生效）..."
${PY_BIN} patch_stage_yaw_limit.py || { echo "[FATAL] patch failed"; exit 1; }

run_one() {
    local tag="$1"
    local yaw_lim="$2"
    local oth_scale="$3"
    local out_json="${OUT_DIR}/eval_${tag}.json"
    local out_log="${OUT_DIR}/run_${tag}.log"

    if [[ -s "${out_json}" ]]; then
        echo "[SKIP] ${tag} 已有结果：${out_json}"
        return 0
    fi

    echo ""
    echo ">>> [RUN] ${tag} | seed=${SEED} ep=${EPISODES} | STAGE_YAW_LIMIT=${yaw_lim} OTHER_SCALE=${oth_scale}"

    if [[ "${oth_scale}" == "1.0" ]]; then
        STAGE_YAW_LIMIT="${yaw_lim}" timeout 3000 ${PY_BIN} eval_policy_500.py \
          --episodes "${EPISODES}" --num-envs "${NUM_ENVS}" --headless --seed "${SEED}" \
          --pd-radius 0 --output-json "${out_json}" 2>&1 | tee "${out_log}"
    else
        STAGE_YAW_LIMIT="${yaw_lim}" STAGE_YAW_OTHER_SCALE="${oth_scale}" \
        timeout 3000 ${PY_BIN} eval_policy_500.py \
          --episodes "${EPISODES}" --num-envs "${NUM_ENVS}" --headless --seed "${SEED}" \
          --pd-radius 0 --output-json "${out_json}" 2>&1 | tee "${out_log}"
    fi

    local rc=${PIPESTATUS[0]}
    if [[ ${rc} -ne 0 || ! -s "${out_json}" ]]; then
        echo "[WARN] ${tag} 失败 rc=${rc}（无 JSON），继续下一档"
        return 0
    fi
    ${PY_BIN} - "${out_json}" "${tag}" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
print("[DONE] %s overall=%.2f%% success=%d/%d align_steps=%.1f avg_steps=%.1f" % (
    sys.argv[2], d["overall_success_rate_pct"], d["full_successes"], d["episodes"],
    d["stages"]["ALIGN"].get("avg_pass_steps", 0.0), d.get("avg_steps_on_success", 0.0)))
EOF
}

run_one "Y001" "0.01" "1.0"
run_one "Y002" "0.02" "1.0"
run_one "Y004" "0.04" "1.0"
run_one "Y006" "0.06" "1.0"
run_one "Y008" "0.08" "1.0"
run_one "Y_TR10_OTH02" "0.10" "0.2"

echo ""
echo ">>> 生成多档位对比总结..."
${PY_BIN} summarize_yaw_sweep.py \
  --sweep-dir "${OUT_DIR}" \
  --baseline-json "${REPO_DIR}/output/verify_F10_3seed_ep500/eval_ms_${SEED}.json" \
  --baseline-log "${REPO_DIR}/output/verify_F10_3seed_ep500/run_${SEED}.log" \
  --seed "${SEED}" \
  --episodes "${EPISODES}" \
  --out-md "${OUT_DIR}/Yaw多档位对比实验总结.md"
