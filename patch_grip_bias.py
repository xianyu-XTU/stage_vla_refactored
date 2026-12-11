"""把训练好的 TRANSPORT 权重的夹爪输出维固定成饱和夹紧（最后一层第 5 维 row 置零、bias=-3）。"""

import sys

import torch


def main() -> int:
    path = sys.argv[1]
    sd = torch.load(path, map_location="cpu", weights_only=True)
    cands = [
        (k, v)
        for k, v in sd.items()
        if k.endswith("weight") and v.dim() == 2 and v.shape[0] == 5
    ]
    if not cands:
        print(f"[PATCH] no 5-output linear layer found in {list(sd.keys())}", flush=True)
        return 1

    def order(kv):
        head = kv[0].split(".")[0]
        return int(head) if head.isdigit() else -1

    key, value = max(cands, key=order)
    value = value.clone()
    value[4, :] = 0.0
    sd[key] = value
    bias_key = key.replace("weight", "bias")
    if bias_key in sd:
        b = sd[bias_key].clone()
        b[4] = -3.0
        sd[bias_key] = b
    torch.save(sd, path)
    print(f"[PATCH] gripper dim locked: {key} row4=0, {bias_key}[4]=-3.0", flush=True)
    return 0


print(f"PATCH_EXIT={main()}", flush=True)
