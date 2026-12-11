"""诊断：把 TRANSPORT 的步数预算从 500 提到 700，看那 379 次超时里有多少能转成通过。
不改权重、不改仓库代码，只临时打一个 config 默认值的补丁。"""

import dataclasses
import os
import sys

sys.path.insert(0, "/home/xtu/stage_vla")

import task.two_cube_stack as tcs  # noqa: E402

_Base = tcs.TwoCubeStackConfig
_BUDGET = int(os.environ.get("TRANSPORT_BUDGET", "700"))


def _patched_config(*args, **kwargs):
    cfg = _Base(*args, **kwargs)
    return dataclasses.replace(cfg, transport_max_steps=_BUDGET)


tcs.TwoCubeStackConfig = _patched_config

import eval_policy_500 as ev  # noqa: E402

sys.argv = [
    "eval_policy_500.py",
    "--episodes",
    os.environ.get("EPS", "128"),
    "--num-envs",
    os.environ.get("NENV", "32"),
    "--headless",
    "--output-json",
    os.environ.get("OUT", "output/eval_budget700.json"),
]

print(f"[PROBE] transport_max_steps={_BUDGET}", flush=True)
ev.main()
