"""Per-episode finger-force recorder for eval_policy_500.py (env-gated).

Records, for every episode, the finger force imbalance |f_left - f_right| during
LIFT and TRANSPORT, plus that episode's terminal outcome. Nothing about the
control loop or the success criteria changes.

Enable with:
    STAGE_FORCE_DIAG=1
    STAGE_FORCE_DIAG_OUT=output/force_diag_s69171.jsonl

Usage:
    python patch_force_diag.py            # apply + py_compile
    python patch_force_diag.py --revert   # restore backup
"""

from __future__ import annotations

import argparse
import py_compile
import shutil
from pathlib import Path

TARGET = Path("eval_policy_500.py")
BACKUP = Path("eval_policy_500.py.bak_preforcediag")
MARK = "# [FORCE-DIAG]"

INIT_BLOCK = '''{mark}
        _FDIAG = None
        if os.environ.get("STAGE_FORCE_DIAG", "0") == "1":
            _FDIAG = {{
                "outcome": torch.full((num_envs,), -1, dtype=torch.long, device=device),
                "df_tr": torch.zeros(num_envs, dtype=torch.float64, device=device),
                "fl_tr": torch.zeros(num_envs, dtype=torch.float64, device=device),
                "fr_tr": torch.zeros(num_envs, dtype=torch.float64, device=device),
                "max_df_tr": torch.zeros(num_envs, dtype=torch.float64, device=device),
                "n_tr": torch.zeros(num_envs, dtype=torch.long, device=device),
                "first_df_tr": torch.full((num_envs,), -1.0, dtype=torch.float64, device=device),
                "df_lift": torch.zeros(num_envs, dtype=torch.float64, device=device),
                "n_lift": torch.zeros(num_envs, dtype=torch.long, device=device),
                "batch": int(batch_idx),
                "seed": int(os.environ.get("STAGE_FORCE_DIAG_SEED", "0")),
            }}
'''

ACC_BLOCK = '''{mark} accumulate finger force per env for the stage just executed
            if _FDIAG is not None:
                _tr_i = STAGE_SEQUENCE.index("TRANSPORT")
                _lf_i = STAGE_SEQUENCE.index("LIFT")
                _f_live = (~done) & ((stage_idx == _tr_i) | (stage_idx == _lf_i))
                if bool(_f_live.any()):
                    _f = state["force"].to(torch.float64)
                    _df = (_f[:, 0] - _f[:, 1]).abs()
                    _in_tr = _f_live & (stage_idx == _tr_i)
                    if bool(_in_tr.any()):
                        _FDIAG["df_tr"][_in_tr] += _df[_in_tr]
                        _FDIAG["fl_tr"][_in_tr] += _f[_in_tr, 0]
                        _FDIAG["fr_tr"][_in_tr] += _f[_in_tr, 1]
                        _FDIAG["max_df_tr"][_in_tr] = torch.maximum(
                            _FDIAG["max_df_tr"][_in_tr], _df[_in_tr]
                        )
                        _new = _in_tr & (_FDIAG["first_df_tr"] < 0.0)
                        if bool(_new.any()):
                            _FDIAG["first_df_tr"][_new] = _df[_new]
                        _FDIAG["n_tr"][_in_tr] += 1
                    _in_lf = _f_live & (stage_idx == _lf_i)
                    if bool(_in_lf.any()):
                        _FDIAG["df_lift"][_in_lf] += _df[_in_lf]
                        _FDIAG["n_lift"][_in_lf] += 1
'''

DUMP_BLOCK = '''{mark} dump one JSONL record per finished episode
        if _FDIAG is not None:
            _out = os.environ.get("STAGE_FORCE_DIAG_OUT", "output/force_diag.jsonl")
            Path(_out).parent.mkdir(parents=True, exist_ok=True)
            _rows = []
            for _i in range(active_count):
                _ntr = int(_FDIAG["n_tr"][_i].item())
                _nlf = int(_FDIAG["n_lift"][_i].item())
                _fl = float(_FDIAG["fl_tr"][_i].item()) / _ntr if _ntr else 0.0
                _fr = float(_FDIAG["fr_tr"][_i].item()) / _ntr if _ntr else 0.0
                _s = _fl + _fr
                _rows.append({{
                    "seed": _FDIAG["seed"],
                    "batch": _FDIAG["batch"],
                    "env": _i,
                    "outcome": int(_FDIAG["outcome"][_i].item()),
                    "n_tr": _ntr,
                    "n_lift": _nlf,
                    "df_tr": (float(_FDIAG["df_tr"][_i].item()) / _ntr) if _ntr else 0.0,
                    "df_lift": (float(_FDIAG["df_lift"][_i].item()) / _nlf) if _nlf else 0.0,
                    "max_df_tr": float(_FDIAG["max_df_tr"][_i].item()),
                    "first_df_tr": float(_FDIAG["first_df_tr"][_i].item()),
                    "fl_tr": _fl,
                    "fr_tr": _fr,
                    "ratio_tr": (abs(_fl - _fr) / _s) if _s > 0.0 else 0.0,
                    "lopsided": (1 if _fl > _fr else 0),
                }})
            with open(_out, "a", encoding="utf-8") as _fh:
                for _r in _rows:
                    _fh.write(json.dumps(_r) + "\\n")
'''

ANCHOR_INIT = '        prev_action = torch.zeros((num_envs, 5), dtype=torch.float32, device=device)\n        done = ~active_mask\n'
ANCHOR_ACC = ('            state = state_reader.read_state()\n\n'
              '            # Evaluate stage transitions, failures, and timeouts\n')
ANCHOR_FAIL = '                    stats[s_name]["failed"] += n_fail\n                    done |= failed\n'
ANCHOR_TO = '                    done |= timed_out\n                if n_pass > 0:\n'
ANCHOR_OK = '                        total_steps_on_success += int(total_ep_steps[passed].sum().item())\n                        done |= passed\n'
ANCHOR_DUMP = '        total_episodes += active_count\n'


def apply_patch() -> None:
    if not TARGET.exists():
        raise FileNotFoundError(TARGET)
    src = TARGET.read_text(encoding="utf-8")
    if MARK in src:
        print("[SKIP] already patched")
        return
    if not BACKUP.exists():
        shutil.copy2(TARGET, BACKUP)
        print("[BACKUP] %s" % BACKUP)

    def sub(old: str, new: str, tag: str) -> None:
        nonlocal src
        n = src.count(old)
        if n != 1:
            raise RuntimeError("anchor %s matched %d times (expected 1)" % (tag, n))
        src = src.replace(old, new, 1)

    sub(ANCHOR_INIT, ANCHOR_INIT + INIT_BLOCK.format(mark=MARK), "init")
    sub(ANCHOR_ACC, '            state = state_reader.read_state()\n\n'
                    + ACC_BLOCK.format(mark=MARK) + '\n'
                    + '            # Evaluate stage transitions, failures, and timeouts\n', "accumulate")
    sub(ANCHOR_FAIL,
        '                    stats[s_name]["failed"] += n_fail\n'
        + '                    if _FDIAG is not None:\n'
        + '                        _FDIAG["outcome"][failed & (~done)] = 1 + s_i * 2\n'
        + '                    done |= failed\n', "fail-outcome")
    sub(ANCHOR_TO,
        '                    if _FDIAG is not None:\n'
        '                        _FDIAG["outcome"][timed_out & (~done)] = 2 + s_i * 2\n'
        '                    done |= timed_out\n                if n_pass > 0:\n', "timeout-outcome")
    sub(ANCHOR_OK,
        '                        total_steps_on_success += int(total_ep_steps[passed].sum().item())\n'
        '                        if _FDIAG is not None:\n'
        '                            _FDIAG["outcome"][passed & (~done)] = 0\n'
        '                        done |= passed\n', "success-outcome")
    sub(ANCHOR_DUMP, DUMP_BLOCK.format(mark=MARK) + '\n' + ANCHOR_DUMP, "dump")

    for need in ("import json",):
        if need not in src:
            src = src.replace("import os", "import json\nimport os", 1)

    TARGET.write_text(src, encoding="utf-8")
    try:
        py_compile.compile(str(TARGET), doraise=True)
    except Exception:
        shutil.copy2(BACKUP, TARGET)
        raise
    print("[OK] force recorder injected, py_compile passed")


def revert() -> None:
    if BACKUP.exists():
        shutil.copy2(BACKUP, TARGET)
        print("[REVERT] restored %s" % TARGET)
    else:
        print("[WARN] no backup")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--revert", action="store_true")
    a = ap.parse_args()
    revert() if a.revert else apply_patch()


if __name__ == "__main__":
    main()
