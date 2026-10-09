from importlib import import_module
import hashlib
import json
from pathlib import Path

import torch

from action import ACTION_LIST


PROJECT_ROOT = Path(__file__).resolve().parent
WEIGHT_MANIFEST_PATH = (
    PROJECT_ROOT / "action" / "franka" / "weight" / "manifest.json"
)


def load_weight_manifest() -> dict:
    payload = json.loads(WEIGHT_MANIFEST_PATH.read_text(encoding="utf-8"))
    if payload.get("schema") != "stage_vla.action_weights.v1":
        raise ValueError("Unsupported action weight manifest")
    return payload["weights"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_reference(reference: str):
    module_name, separator, object_name = reference.partition(":")
    if not separator:
        raise ValueError(f"Invalid Python reference: {reference!r}")
    return getattr(import_module(module_name), object_name)


def check_action(action_name, binding, manifest=None) -> dict:
    weight_path = PROJECT_ROOT / "action" / binding["weight"]
    if not weight_path.is_file():
        raise FileNotFoundError(f"Missing weight: {weight_path}")

    manifest = load_weight_manifest() if manifest is None else manifest
    record = manifest.get(action_name)
    if record is None:
        raise ValueError(f"Weight manifest has no {action_name} entry")
    if record["file"] != weight_path.name:
        raise ValueError(f"Weight filename mismatch for {action_name}")
    if int(record["size"]) != weight_path.stat().st_size:
        raise ValueError(f"Weight size mismatch for {action_name}")
    if str(record["sha256"]).upper() != sha256_file(weight_path):
        raise ValueError(f"Weight SHA256 mismatch for {action_name}")

    policy_class = load_reference(binding["policy"])
    policy = policy_class(weight_path=weight_path, device="cpu")
    policy.eval()
    observation = torch.zeros(
        (1, binding["observation_dim"]),
        dtype=torch.float32,
    )

    with torch.inference_mode():
        output = policy(observation)

    expected_shape = (1, binding["action_dim"])
    if tuple(output.shape) != expected_shape:
        raise ValueError(
            f"{action_name} output is {tuple(output.shape)}, "
            f"expected {expected_shape}"
        )
    if not torch.isfinite(output).all():
        raise ValueError(f"{action_name} output contains NaN or Inf")

    return {
        "action": action_name,
        "observation_dim": binding["observation_dim"],
        "action_dim": binding["action_dim"],
        "weight": str(weight_path),
        "parameters": sum(parameter.numel() for parameter in policy.parameters()),
    }


def main() -> None:
    print("Torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    manifest = load_weight_manifest()
    if set(manifest) != set(ACTION_LIST):
        raise ValueError("Weight manifest does not match the action registry")

    for action_name, binding in ACTION_LIST.items():
        result = check_action(action_name, binding, manifest=manifest)
        print(
            f"[OK] {result['action']}: "
            f"{result['observation_dim']} -> {result['action_dim']}, "
            f"parameters={result['parameters']}"
        )

    print(f"All {len(ACTION_LIST)} action policies passed.")


if __name__ == "__main__":
    main()

