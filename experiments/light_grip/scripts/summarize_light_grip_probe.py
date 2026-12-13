"""Parse light-grip probe JSONs + logs and generate a structured Markdown summary report.

修正点（相对 stage_vla_5.md 原版）：
1. |wz| 正则 `\\|wz\\|\\s+med` 永远匹配不到真实日志（实际格式是 `|wz|med=0.964`），改为 `\\s*`，
   否则整张表最关键的"残余 |wz| 中位"一列全是 "—"。
2. avg_steps 原读 `avg_success_steps`/`mean_success_steps`，真实字段是 `avg_steps_on_success`。
3. 增加 95% 置信半宽列与"可判别阈值"判读，避免把 ±2 pp 的抽样噪声当成提分。
"""

from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any


TAG_META: dict[str, tuple[str, str, str, str]] = {
    "BASE_F15_C0018": ("1.5 N", "1.0 N", "1.8 mm", "对照基线（94.8% 档）"),
    "F15_C0015": ("1.5 N", "1.0 N", "1.5 mm", "纯降压缩 1.8→1.5 mm"),
    "F15_C0012": ("1.5 N", "1.0 N", "1.2 mm", "纯降压缩 1.8→1.2 mm"),
    "F15_C0010": ("1.5 N", "1.0 N", "1.0 mm", "纯降压缩探底 1.0 mm"),
    "F12_C0015": ("1.2 N", "0.5 N", "1.5 mm", "降力 + 降压缩（温和）"),
    "F10_C0015": ("1.0 N", "0.5 N", "1.5 mm", "纯降力探底 1.0 N"),
    "F10_C0012": ("1.0 N", "0.5 N", "1.2 mm", "力 + 压缩双探底"),
}

DISPLAY_ORDER = [
    "BASE_F15_C0018",
    "F15_C0015",
    "F15_C0012",
    "F15_C0010",
    "F12_C0015",
    "F10_C0015",
    "F10_C0012",
]


def ci_halfwidth_pct(p: float, n: int) -> float:
    """Normal-approximation 95% CI half width, in percentage points."""
    if n <= 0:
        return 0.0
    return 1.96 * math.sqrt(max(p * (100.0 - p), 0.0) / n)


def parse_to_diag(log_path: Path | None) -> dict[str, str]:
    """Extract median rel_xy, speed, ang, |wz| from [TO-DIAG] block in log if present."""
    res = {"ang_med": "—", "wz_med": "—", "rel_xy_med": "—"}
    if log_path is None or not log_path.exists():
        return res
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    m_ang = re.search(r"ang\s+med\s*=\s*([0-9.]+)", txt)
    # 真实日志：`|wx|med=0.351 rad/s |wy|med=0.412 rad/s |wz|med=0.964 rad/s`
    m_wz = re.search(r"\|wz\|\s*med\s*=\s*([0-9.]+)", txt)
    m_xy = re.search(r"rel_xy\s+med\s*=\s*([0-9.]+)", txt)
    if m_ang:
        res["ang_med"] = f"{float(m_ang.group(1)):.3f}"
    if m_wz:
        res["wz_med"] = f"{float(m_wz.group(1)):.3f}"
    if m_xy:
        res["rel_xy_med"] = f"{float(m_xy.group(1)) * 1000:.1f}mm"
    return res


def load_row(tag: str, json_path: Path, log_path: Path | None) -> dict[str, Any]:
    d = json.loads(json_path.read_text(encoding="utf-8"))
    st = d["stages"]
    lf = st["LIFT"]
    tr = st["TRANSPORT"]
    al = st["ALIGN"]
    diag = parse_to_diag(log_path)
    init_f, min_f, comp, note = TAG_META.get(tag, ("—", "—", "—", ""))
    n_ep = int(d.get("episodes", 0))
    overall = float(d["overall_success_rate_pct"])
    return {
        "tag": tag,
        "init_f": init_f,
        "min_f": min_f,
        "comp": comp,
        "note": note,
        "episodes": n_ep,
        "overall": overall,
        "ci": ci_halfwidth_pct(overall, n_ep),
        "lift_pct": float(lf["pass_rate_pct"]),
        "lift_fail": int(lf.get("failed", 0)) + int(lf.get("timed_out", 0)),
        "tr_pct": float(tr["pass_rate_pct"]),
        "tr_drop": int(tr.get("failed", 0)),
        "tr_to": int(tr.get("timed_out", 0)),
        "align_fail": int(al.get("failed", 0)) + int(al.get("timed_out", 0)),
        "avg_steps": float(d.get("avg_steps_on_success", 0.0)),
        "ang_med": diag["ang_med"],
        "wz_med": diag["wz_med"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize light-grip probe experiments into Markdown.")
    parser.add_argument("--probe-dir", required=True, type=Path)
    parser.add_argument("--baseline-json", type=Path, default=None)
    parser.add_argument("--baseline-log", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=69171)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--out-md", required=True, type=Path)
    args = parser.parse_args()

    rows_by_tag: dict[str, dict[str, Any]] = {}

    if args.baseline_json and args.baseline_json.exists() and args.episodes == 500:
        rows_by_tag["BASE_F15_C0018"] = load_row("BASE_F15_C0018", args.baseline_json, args.baseline_log)

    for jf in sorted(args.probe_dir.glob("eval_*.json")):
        tag = jf.stem.replace("eval_", "", 1)
        lf = args.probe_dir / f"run_{tag}.log"
        rows_by_tag[tag] = load_row(tag, jf, lf if lf.exists() else None)

    ordered_tags = [t for t in DISPLAY_ORDER if t in rows_by_tag]
    for t in sorted(rows_by_tag):
        if t not in ordered_tags:
            ordered_tags.append(t)
    rows = [rows_by_tag[t] for t in ordered_tags]

    base = rows_by_tag.get("BASE_F15_C0018")
    base_overall = base["overall"] if base else None
    # 可判别阈值：两组独立、各 n 回合时的 95% 显著差异门槛（合并标准误 * 1.96）
    if base is not None and base["episodes"] > 0:
        p = base["overall"]
        se = math.sqrt(max(p * (100.0 - p), 0.0) / base["episodes"])
        thresh = 1.96 * se * math.sqrt(2.0)
    else:
        thresh = None

    candidates = [r for r in rows if r["tag"] != "BASE_F15_C0018"]
    safe_candidates = [r for r in candidates if r["tr_drop"] == 0 and r["lift_pct"] >= 99.6]
    best_safe = max(safe_candidates, key=lambda r: (r["overall"], -r["tr_to"])) if safe_candidates else None
    best_any = max(candidates, key=lambda r: r["overall"]) if candidates else None

    lines: list[str] = []
    lines.append(f"# 轻夹参数探底对比实验总结（seed={args.seed}, episodes={args.episodes}）")
    lines.append("")
    lines.append(f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("> 固定条件：纯 r4 蒸馏权重（`--pd-radius 0`）、`STAGE_GRIP_COUPLE=1`、`STAGE_YAW_LIMIT=0.10`，不改动任何任务判据。")
    lines.append("> 注：`STAGE_GRIP_MIN_FORCE` 在 `franka_gripper_action.py` 里只是 `target = initial + closure*0.1` 的下界钳位，"
                 "`closure∈[0,1]` 使 target 永不低于 initial，故 0.5 N 与 1.0 N 完全等价，不构成变量。")
    lines.append("")

    lines.append("## 一、核心结论")
    lines.append("")
    if best_safe is not None:
        delta_str = ""
        if base_overall is not None:
            delta_str = f"（相对基线 {base_overall:.2f}% 变化 **{best_safe['overall'] - base_overall:+.2f} pp**）"
        lines.append(
            f"- **安全最优档位（0 掉块且 LIFT ≥ 99.6%）**：`{best_safe['tag']}`（{best_safe['init_f']} / {best_safe['comp']}），"
            f"整体成功率 **{best_safe['overall']:.2f}%**{delta_str}，TRANSPORT **{best_safe['tr_pct']:.2f}%**，"
            f"掉块 **{best_safe['tr_drop']}**，超时 **{best_safe['tr_to']}**，ALIGN 否决 **{best_safe['align_fail']}**，"
            f"超时回合残余 `|wz|` 中位 **{best_safe['wz_med']}**。"
        )
    elif best_any is not None:
        lines.append(
            f"- **未出现同时满足“0 掉块且 LIFT ≥ 99.6%”的探底档位**；最高成功率档为 `{best_any['tag']}`"
            f"（{best_any['overall']:.2f}%，LIFT {best_any['lift_pct']:.2f}%，掉块 {best_any['tr_drop']}），说明 `1.5 N / 1.8 mm` 已贴近物理下限。"
        )
    else:
        lines.append("- 尚未检测到有效实验 JSON 输出。")

    if thresh is not None:
        lines.append(
            f"- **统计可判别阈值**：单组 {args.episodes} 回合、基线 {base_overall:.2f}% 时，两组差异需 **≥ {thresh:.2f} pp** "
            f"才能过 95% 显著性（合并标准误 1.96×）。6 组里挑最高分还有约 +{thresh / 2:.1f} pp 的选择偏差。"
        )
        if best_safe is not None and base_overall is not None:
            g = best_safe["overall"] - base_overall
            if abs(g) < thresh:
                lines.append(
                    f"- **判读**：最优档相对基线的 {g:+.2f} pp 落在噪声带内，**不能认定为真实提分**；"
                    "要下结论需换 3 个以上种子复跑该档，或把该档的回合数提到 2000+。"
                )
            elif g >= thresh:
                lines.append(
                    f"- **判读**：{g:+.2f} pp 已超过单种子噪声带，可视为真实提分，但仅限 seed={args.seed}；"
                    "务必用同参数跑多种子（`60577 61966 62051 63969 68008 69171`）确认均值。"
                )
            else:
                lines.append(
                    f"- **判读**：{g:+.2f} pp 为负且超过噪声带，该档在难种子上确实退化。"
                )

    if base_overall is not None and best_safe is not None:
        gain = best_safe["overall"] - base_overall
        if gain >= 1.0 and thresh is not None and gain >= thresh:
            lines.append(
                f"- **下一步建议**：该档净提 **{gain:+.2f} pp** 且 0 掉块，建议立刻用同参数跑 6 种子复验（`60577 61966 62051 63969 68008 69171`），验证多种子均值能否突破 **96%+**。"
            )
        elif gain > 0:
            lines.append(
                f"- **下一步建议**：收益温和（{gain:+.2f} pp，未超噪声带），说明单纯降夹紧力/压缩量已接近边际上限；可保留该档，同时叠加**近区 `a_xyz` 死区消抖**或**门控 `yaw 0.12–0.15` + r5 难例聚焦蒸馏**冲 97.5%+。"
            )
        else:
            lines.append(
                "- **下一步建议**：探底未超越 `1.5 N / 1.8 mm` 基线，确认 `1.5 N / 1.8 mm` 已是当前夹爪物理最优点；后续提分转向**近区 `a_xyz` 死区消抖**与**r5 难例聚焦 DAgger 蒸馏**。"
            )

    lines.append("")
    lines.append("## 二、逐组对比数据")
    lines.append("")
    lines.append(
        "| 组别 Tag | 初始力 | 压缩量 | 整体成功率 | Δ基线 | 95%CI± | LIFT | TRANSPORT | 掉块 | 超时 | ALIGN否决 | 超时\\|wz\\|中位 | 均步 | 说明 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in rows:
        delta = f"{r['overall'] - base_overall:+.2f} pp" if base_overall is not None and r["tag"] != "BASE_F15_C0018" else "—"
        lines.append(
            f"| `{r['tag']}` | {r['init_f']} | {r['comp']} | "
            f"**{r['overall']:.2f}%** | {delta} | ±{r['ci']:.2f} | {r['lift_pct']:.2f}% | {r['tr_pct']:.2f}% | "
            f"{r['tr_drop']} | {r['tr_to']} | {r['align_fail']} | {r['wz_med']} | {r['avg_steps']:.1f} | {r['note']} |"
        )

    lines.append("")
    lines.append("## 三、安全边界观察")
    lines.append("")
    drop_rows = [r for r in candidates if r["tr_drop"] > 0 or r["lift_pct"] < 99.6]
    if drop_rows:
        drop_desc = "、".join(
            f"`{r['tag']}`（LIFT {r['lift_pct']:.2f}%, 掉块 {r['tr_drop']}）" for r in drop_rows
        )
        lines.append(f"- 触发抓取退化/掉块边界的档位：{drop_desc}。")
        lines.append("- 注意：500 回合下 0 掉块 vs 1 掉块仅差 0.2 pp，属于抽样噪声，"
                     "单次出现的 1 次掉块不足以判定该档不安全，需复跑或看掉块是否伴随 LIFT 退化。")
    else:
        lines.append("- 本轮所有探底档位均保持 **0 掉块且 LIFT ≥ 99.6%**，尚未触及掉块硬下限，若 `F10_C0012` 仍持续提分可继续试 `0.8 mm` 压缩或 `0.8 N`。")

    lines.append("")
    lines.append("## 四、判读注意事项")
    lines.append("")
    lines.append(f"- 本实验为**单种子**（seed={args.seed}）对照。同参数在 6 个种子上的实测极差为 93.60%–96.20%（2.60 pp），"
                 "与本次待测效应同量级，因此单种子结论**不可外推**为总体成功率。")
    lines.append(f"- seed={args.seed} 是 6 种子中的最低分，存在均值回归：新档位天然有向上偏移的倾向。")
    lines.append("- 基线本身含 1 次 TRANSPORT 掉块（`failed=1`）与 1 次 DESCEND 失败，"
                 "对外口径不应当写作“0 掉块”。")

    report = "\n".join(lines) + "\n"
    args.out_md.write_text(report, encoding="utf-8")
    print(report)
    print(f"[SAVED] 总结报告已写入：{args.out_md}")


if __name__ == "__main__":
    main()
