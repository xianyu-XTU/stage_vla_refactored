"""AST-safe patcher for action/franka/controller/franka_controller.py to support
stage-scoped yaw scaling (keep 0.10 for TRANSPORT, restore 0.02 for ALIGN and the
other seven stages).

When STAGE_YAW_LIMIT=0.10 and STAGE_YAW_OTHER_SCALE=0.2 are both set, every stage
whose action_name != 'TRANSPORT' gets its 7D yaw slot (index 5) multiplied by 0.2,
so its effective limit is 0.10 * 0.2 = 0.02 rad/step. With STAGE_YAW_OTHER_SCALE
unset or equal to 1.0 the wrapper is a pure pass-through.

Usage on server (inside ~/stage_vla):
  ~/env_isaaclab/bin/python patch_stage_yaw_limit.py          # apply + py_compile
  ~/env_isaaclab/bin/python patch_stage_yaw_limit.py --revert # restore backup
"""

from __future__ import annotations

import argparse
import ast
import py_compile
import re
import shutil
from pathlib import Path

TARGET = Path("action/franka/controller/franka_controller.py")
BACKUP = Path("action/franka/controller/franka_controller.py.bak_prestageyaw")
MARKER = "# [STAGE_SCOPED_YAW_HOOK]"


def _ensure_import(src: str, module_name: str) -> str:
    if re.search(rf"^\s*import\s+{re.escape(module_name)}\b", src, flags=re.MULTILINE):
        return src
    lines = src.splitlines()
    insert_at = 0
    for idx, ln in enumerate(lines):
        if ln.strip().startswith("from __future__ import"):
            insert_at = idx + 1
    lines.insert(insert_at, f"import {module_name}")
    return "\n".join(lines) + ("\n" if src.endswith("\n") else "")


def _find_to_isaac_action_bounds(src: str) -> tuple[int, int, str]:
    tree = ast.parse(src)
    lines = src.splitlines()
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and "Controller" in node.name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "to_isaac_action":
                    first_line = lines[item.lineno - 1]
                    indent = first_line[: len(first_line) - len(first_line.lstrip(" \t"))]
                    end_lineno = getattr(item, "end_lineno", item.body[-1].lineno)
                    return item.lineno, end_lineno, indent
    raise RuntimeError("未在 FrankaController 中找到 to_isaac_action 方法。")


def apply_patch(target: Path = TARGET, backup: Path = BACKUP) -> None:
    if not target.exists():
        raise FileNotFoundError(f"未找到 {target}")
    src = target.read_text(encoding="utf-8")
    if MARKER in src:
        print(f"[SKIP] {target} 已含分阶段 yaw 缩放补丁。")
        return

    if not backup.exists():
        shutil.copy2(target, backup)
        print(f"[BACKUP] {target} -> {backup}")

    src = _ensure_import(src, "os")
    start_ln, end_ln, indent = _find_to_isaac_action_bounds(src)
    lines = src.splitlines()
    orig_def = lines[start_ln - 1]
    assert "def to_isaac_action(" in orig_def, f"意外的方法定义行：{orig_def}"
    lines[start_ln - 1] = orig_def.replace("def to_isaac_action(", "def _sy_orig_to_isaac_action(", 1)

    b = indent + "    "
    wrapper = [
        "",
        f"{indent}{MARKER}",
        f"{indent}def to_isaac_action(self, action_name, raw_action, state=None, *args, **kwargs):",
        f"{b}out = self._sy_orig_to_isaac_action(",
        f"{b}    action_name, raw_action, state=state, *args, **kwargs",
        f"{b})",
        f"{b}_oth_scale_str = os.environ.get('STAGE_YAW_OTHER_SCALE')",
        f"{b}if _oth_scale_str and action_name != 'TRANSPORT' and out.shape[-1] >= 7:",
        f"{b}    _s = float(_oth_scale_str)",
        f"{b}    if _s != 1.0:",
        f"{b}        out = out.clone()",
        f"{b}        out[..., 5] = out[..., 5] * _s",
        f"{b}return out",
    ]

    new_lines = lines[:end_ln] + wrapper + lines[end_ln:]
    target.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    try:
        py_compile.compile(str(target), doraise=True)
    except Exception:
        shutil.copy2(backup, target)
        raise
    print(f"[OK] 已注入分阶段 yaw 缩放开关并通过语法自检：{target}")


def revert_patch(target: Path = TARGET, backup: Path = BACKUP) -> None:
    if not backup.exists():
        raise FileNotFoundError(f"未找到备份文件 {backup}")
    shutil.copy2(backup, target)
    print(f"[REVERT] 已还原 {backup} -> {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Patch/revert stage-scoped yaw scaling hook.")
    parser.add_argument("--revert", action="store_true", help="Restore original franka_controller.py")
    args = parser.parse_args()
    if args.revert:
        revert_patch()
    else:
        apply_patch()


if __name__ == "__main__":
    main()
