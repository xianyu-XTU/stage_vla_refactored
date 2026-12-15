"""Summarize multi-value STAGE_YAW_LIMIT sweep JSONs & logs into a Markdown report.

Differences from the draft in stage_vla_yaw.md:
  * reads avg_steps_on_success (the key eval_policy_500.py actually writes, not
    avg_success_steps / mean_success_steps, which silently produced 0.0);
  * parses the real TO-DIAG log format "[TO-DIAG] |wx|med=0.146 rad/s |wy|med=..."
    (the draft regex required whitespace before "med" and never matched);
  * adds an ALIGN cumulative-yaw column (avg pass steps x per-step yaw limit), which
    is the quantity that decides whether the arm really turns fewer turns or just
    turns slower per step.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

META: dict[str, tuple[str, str, str]] = {
    "Y001": ("0.01", "0.01", "全局 0.5×（极小偏航）"),
    "Y002": ("0.02", "0.02", "全局 1×（原版默认）"),
    "Y004": ("0.04", "0.04", "全局 2×"),
    "Y006": ("0.06", "0.06", "全局 3×"),
    "Y008": ("0.08", "0.08", "全局 4×"),
    "BASE_Y010": ("0.10", "0.10", "锁定基线 5×"),
    "Y_TR10_OTH02": ("0.10", "0.02", "分阶段：仅 TRANSPORT 5×，其余 1×"),
}

ORDER = ["Y001", "Y002", "Y004", "Y006", "Y008", "BASE_Y010", "Y_TR10_OTH02"]


def parse_diag(log_path: Path | None) -> dict[str, str]:
    out = {"wx": "—", "wy": "—", "wz": "—"}
    if log_path is None or not log_path.exists():
        return out
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    for k in ("wx", "wy", "wz"):
        m = re.search(r"\|\s*%s\s*\|\s*med\s*=\s*([0-9.]+)" % k, txt)
        if m:
            out[k] = "%.3f" % float(m.group(1))
    return out


def avg_stage_steps(stage_dict: dict[str, Any]) -> float:
    passed = int(stage_dict.get("passed", 0))
    if "avg_pass_steps" in stage_dict:
        return float(stage_dict["avg_pass_steps"])
    if passed > 0 and "pass_steps_sum" in stage_dict:
        return float(stage_dict["pass_steps_sum"]) / passed
    return 0.0


def load_row(tag: str, jf: Path, lf: Path | None) -> dict[str, Any]:
    d = json.loads(jf.read_text(encoding="utf-8"))
    ep = int(d.get("episodes", d.get("total_episodes", 500)))
    pct = float(d["overall_success_rate_pct"])
    p = pct / 100.0
    ci = 1.96 * math.sqrt(max(p * (1.0 - p), 0.0) / max(ep, 1)) * 100.0
    st = d["stages"]
    tr, al, lf_st = st["TRANSPORT"], st["ALIGN"], st["LIFT"]
    diag = parse_diag(lf)
    tr_y, oth_y, desc = META.get(tag, ("—", "—", ""))
    align_steps = avg_stage_steps(al)
    try:
        align_yaw = align_steps * float(oth_y)
    except ValueError:
        align_yaw = 0.0
    return {
        "tag": tag,
        "tr_y": tr_y,
        "oth_y": oth_y,
        "desc": desc,
        "overall": pct,
        "ci": ci,
        "lift": float(lf_st["pass_rate_pct"]),
        "tr": float(tr["pass_rate_pct"]),
        "drop": int(tr.get("failed", 0)),
        "to": int(tr.get("timed_out", 0)),
        "align_bad": int(al.get("failed", 0)) + int(al.get("timed_out", 0)),
        "align_steps": align_steps,
        "align_yaw": align_yaw,
        "avg_steps": float(d.get("avg_steps_on_success", 0.0)),
        **diag,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize multi-value yaw sweep.")
    parser.add_argument("--sweep-dir", required=True, type=Path)
    parser.add_argument("--baseline-json", type=Path, default=None)
    parser.add_argument("--baseline-log", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=69171)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--out-md", required=True, type=Path)
    args = parser.parse_args()

    by_tag: dict[str, dict[str, Any]] = {}
    if args.baseline_json and args.baseline_json.exists() and args.episodes == 500:
        by_tag["BASE_Y010"] = load_row("BASE_Y010", args.baseline_json, args.baseline_log)

    for jf in sorted(args.sweep_dir.glob("eval_*.json")):
        tag = jf.stem.replace("eval_", "", 1)
        lf = args.sweep_dir / f"run_{tag}.log"
        by_tag[tag] = load_row(tag, jf, lf if lf.exists() else None)

    ordered = [t for t in ORDER if t in by_tag] + [t for t in sorted(by_tag) if t not in ORDER]
    rows = [by_tag[t] for t in ordered]
    base_pct = by_tag["BASE_Y010"]["overall"] if "BASE_Y010" in by_tag else None

    cands = [r for r in rows if r["tag"] != "BASE_Y010" and r["drop"] == 0]
    top2 = sorted(cands, key=lambda r: (-r["overall"], r["align_yaw"]))[:2]

    lines = [
        f"# `STAGE_YAW_LIMIT` 多档位对比实验总结（seed={args.seed}, episodes={args.episodes}）",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | 固定物理：`F10_C0015`"
        "（`1.0 N / 1.5 mm / couple=1`），纯 `r4` 权重 `--pd-radius 0`。",
        "",
        "## 一、逐档位对比表",
        "",
        "| 组别 | TR yaw | 其余7段 | 整体 | Δ基线 | 95%CI± | LIFT | TR | 掉块 | 超时 | ALIGN否决 | ALIGN均步 | ALIGN累计偏航 | 总均步 | 超时\\|wz\\| | 说明 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        delta = (
            f"{r['overall'] - base_pct:+.2f} pp"
            if base_pct is not None and r["tag"] != "BASE_Y010"
            else "—"
        )
        lines.append(
            f"| `{r['tag']}` | {r['tr_y']} | {r['oth_y']} | **{r['overall']:.2f}%** | {delta} | ±{r['ci']:.2f} | "
            f"{r['lift']:.2f}% | {r['tr']:.2f}% | {r['drop']} | {r['to']} | {r['align_bad']} | "
            f"{r['align_steps']:.1f} | {r['align_yaw']:.2f} rad | {r['avg_steps']:.1f} | {r['wz']} | {r['desc']} |"
        )

    lines.extend(["", "## 二、推荐进入 Phase 2（3 种子 × 500 局）的候选", ""])
    if top2:
        for idx, r in enumerate(top2, 1):
            lines.append(
                f"{idx}. **`{r['tag']}`**（TR={r['tr_y']} / 其余={r['oth_y']}）：整体 **{r['overall']:.2f}%**，"
                f"0 掉块，超时 {r['to']}，ALIGN 均步 {r['align_steps']:.1f}（累计偏航 {r['align_yaw']:.2f} rad），"
                f"总均步 {r['avg_steps']:.1f}，超时 |wz| {r['wz']}。"
            )
    else:
        lines.append("- 暂无满足 0 掉块条件的候选档位。")

    report = "\n".join(lines) + "\n"
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(report, encoding="utf-8")
    print(report)
    print(f"[SAVED] 总结报告已写入：{args.out_md}")


if __name__ == "__main__":
    main()
