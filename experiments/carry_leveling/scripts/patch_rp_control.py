"""Wrap FrankaController.to_isaac_action with two env-gated Roll/Pitch controls.

  A1  STAGE_CARRY_LEVELING=1
        Native upright.py leveling, but with the quaternion reordered wxyz -> xyzw.
        The repo's built-in carry_leveling path reads state["object_quaternion"]
        (Isaac root_quat_w, wxyz) as if it were xyzw, so it has never worked.
        Bounded by STAGE_CARRY_LEVELING_MAX_RAD (default 0.35), applied only where
        physical_grasp is true, in HOLDING_ACTIONS.

  A2  STAGE_RP_DAMP_K=0.03
        Counter-rotation on isaac_action[:, 3:5] proportional to the object's
        world angular velocity wx/wy, only in TRANSPORT and only within
        STAGE_RP_DAMP_RADIUS (default 0.060 m) of the support.

Both default OFF. The wrapper never touches out[:, :3] (a_xyz), out[:, 5] (dyaw)
or out[:, 6] (gripper).

Usage:
  python patch_rp_control.py            # apply + py_compile self-check
  python patch_rp_control.py --revert   # restore backup
"""

from __future__ import annotations

import argparse
import ast
import py_compile
import shutil
from pathlib import Path

TARGET = Path("action/franka/controller/franka_controller.py")
BACKUP = Path("action/franka/controller/franka_controller.py.bak_prerp")
MARKER = "# [STAGE_RP_HOOK]"

WRAPPER_TEMPLATE = '''
{indent}{marker}
{indent}def to_isaac_action(self, action_name, raw_action, state=None, *args, **kwargs):
{b}out = self._rp_orig_to_isaac_action(action_name, raw_action, state=state, *args, **kwargs)
{b}_rp_name = str(action_name).upper()
{b}if state is None or out.ndim != 2 or out.shape[-1] < 7:
{b}    return out
{b}_rp_lvl_on = os.environ.get('STAGE_CARRY_LEVELING', '0') == '1'
{b}_rp_k_str = os.environ.get('STAGE_RP_DAMP_K', '0.0') or '0.0'
{b}try:
{b}    _rp_k = float(_rp_k_str)
{b}except ValueError:
{b}    _rp_k = 0.0
{b}if not _rp_lvl_on and _rp_k <= 0.0:
{b}    return out
{b}_rp_pg = state.get('physical_grasp')
{b}if _rp_pg is None:
{b}    return out
{b}_rp_lvl_max = float(os.environ.get('STAGE_CARRY_LEVELING_MAX_RAD', '0.35'))
{b}_rp_pg = _rp_pg.to(device=out.device, dtype=torch.bool)
{b}out = out.clone()
{b}_rp_stages = os.environ.get('STAGE_CARRY_STAGES', '').upper()
{b}_rp_stage_ok = (not _rp_stages) or (_rp_name in _rp_stages.split(','))
{b}if _rp_lvl_on and _rp_stage_ok and _rp_name in self.HOLDING_ACTIONS:
{b}    _rp_q_wxyz = state['object_quaternion'].to(device=out.device, dtype=out.dtype)
{b}    _rp_q_xyzw = _rp_q_wxyz[:, [1, 2, 3, 0]]
{b}    _rp_axis = os.environ.get('STAGE_CARRY_LOCAL_UP', 'z')
{b}    if _rp_axis not in ('y', '-y', 'z'):
{b}        raise ValueError("STAGE_CARRY_LOCAL_UP must be 'y', '-y' or 'z'")
{b}    _rp_corr = object_upright_axis_angle_xyzw(
{b}        _rp_q_xyzw, local_up_axis=_rp_axis, max_angle_rad=_rp_lvl_max
{b}    )
{b}    out[_rp_pg, 3:5] = _rp_corr[_rp_pg]
{b}    if not getattr(self, '_rp_dbg_lvl', False):
{b}        self._rp_dbg_lvl = True
{b}        print('[RP-HOOK/A1] quat_wxyz0=%s corr0=%s' % (
{b}            _rp_q_wxyz[0].detach().cpu().numpy().round(3),
{b}            _rp_corr[0].detach().cpu().numpy().round(4)), flush=True)
{b}if _rp_k > 0.0 and _rp_name == 'TRANSPORT':
{b}    _rp_ang = state.get('object_angular_velocity')
{b}    _rp_op = state.get('object_position')
{b}    _rp_sp = state.get('support_position')
{b}    if _rp_ang is not None:
{b}        _rp_ang = _rp_ang.to(device=out.device, dtype=out.dtype)
{b}        _rp_lim = float(os.environ.get('STAGE_RP_DAMP_LIMIT', '0.02'))
{b}        _rp_rad = float(os.environ.get('STAGE_RP_DAMP_RADIUS', '0.060'))
{b}        _rp_sgn = float(os.environ.get('STAGE_RP_DAMP_SIGN', '-1.0'))
{b}        if _rp_op is not None and _rp_sp is not None:
{b}            _rp_rel = _rp_op[:, :2] - _rp_sp[:, :2]
{b}            _rp_mask = _rp_rel.norm(dim=-1) <= _rp_rad
{b}        else:
{b}            _rp_mask = torch.ones(out.shape[0], dtype=torch.bool, device=out.device)
{b}        if bool(_rp_mask.any()):
{b}            _rp_delta = (_rp_sgn * _rp_k * _rp_ang[_rp_mask, :2]).clamp(-_rp_lim, _rp_lim)
{b}            _rp_bound = max(_rp_lim, _rp_lvl_max) if _rp_lvl_on else _rp_lim
{b}            out[_rp_mask, 3:5] = (out[_rp_mask, 3:5] + _rp_delta).clamp(-_rp_bound, _rp_bound)
{b}return out
'''


def _find_to_isaac_action_bounds(src: str) -> tuple[int, int, str]:
    tree = ast.parse(src)
    lines = src.splitlines()
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and "Controller" in node.name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "to_isaac_action":
                    first = lines[item.lineno - 1]
                    indent = first[: len(first) - len(first.lstrip(" \t"))]
                    end_lineno = getattr(item, "end_lineno", item.body[-1].lineno)
                    return item.lineno, end_lineno, indent
    raise RuntimeError("to_isaac_action not found in the controller class")


def apply_patch() -> None:
    if not TARGET.exists():
        raise FileNotFoundError(TARGET)
    src = TARGET.read_text(encoding="utf-8")
    if MARKER in src:
        print("[SKIP] already patched")
        return
    if "import os" not in src.splitlines()[0:12]:
        lines = src.splitlines()
        pos = 0
        for i, ln in enumerate(lines):
            if ln.strip().startswith("from __future__ import"):
                pos = i + 1
        lines.insert(pos, "import os")
        src = "\n".join(lines) + "\n"
    if BACKUP.exists() is False:
        shutil.copy2(TARGET, BACKUP)
        print("[BACKUP] %s" % BACKUP)

    start, end, indent = _find_to_isaac_action_bounds(src)
    lines = src.splitlines()
    def_line = lines[start - 1]
    if "def to_isaac_action(" not in def_line:
        raise RuntimeError("unexpected def line: %r" % def_line)
    lines[start - 1] = def_line.replace("def to_isaac_action(", "def _rp_orig_to_isaac_action(", 1)

    wrapper = WRAPPER_TEMPLATE.format(indent=indent, b=indent + "    ", marker=MARKER).rstrip("\n").splitlines()
    new_lines = lines[:end] + wrapper + lines[end:]
    TARGET.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    try:
        py_compile.compile(str(TARGET), doraise=True)
    except Exception:
        shutil.copy2(BACKUP, TARGET)
        raise
    print("[OK] hook injected and py_compile passed: %s" % TARGET)


def revert() -> None:
    if BACKUP.exists():
        shutil.copy2(BACKUP, TARGET)
        print("[REVERT] %s -> %s" % (BACKUP, TARGET))
    else:
        print("[WARN] no backup %s" % BACKUP)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()
    revert() if args.revert else apply_patch()


if __name__ == "__main__":
    main()
