"""Verify the copied YCB files against the pinned size and SHA-256 records."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

from simulation.ycb_assets import DEFAULT_ASSET_ROOT, YCB_ASSETS


PROJECT_ROOT = Path(__file__).resolve().parent
MANIFEST_PATHS = (
    PROJECT_ROOT
    / "config"
    / "simulation"
    / "assets"
    / "ycb_isaac_6.0.lock.json",
    PROJECT_ROOT
    / "config"
    / "simulation"
    / "assets"
    / "ycb_isaac_6.0_extended.lock.json",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_relative_path(value: object, field: str) -> PurePosixPath:
    path = PurePosixPath(str(value))
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"{field} must be a safe relative path")
    return path


def load_manifest(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "stage_vla_v7.external_asset_lock.v1":
        raise ValueError(f"Unsupported YCB manifest schema: {path}")
    if not isinstance(payload.get("files"), list):
        raise ValueError(f"Manifest has no file list: {path}")
    safe_relative_path(payload.get("install_subdirectory"), "install_subdirectory")
    return payload


def expected_files() -> dict[Path, dict]:
    expected = {}
    for manifest_path in MANIFEST_PATHS:
        manifest = load_manifest(manifest_path)
        install = safe_relative_path(
            manifest["install_subdirectory"], "install_subdirectory"
        )
        for record in manifest["files"]:
            relative = safe_relative_path(record.get("path"), "files.path")
            project_relative = Path(*install.parts, *relative.parts)
            previous = expected.get(project_relative)
            if previous is not None and previous != record:
                raise ValueError(f"Conflicting manifest records: {project_relative}")
            expected[project_relative] = record
    return expected


def validate_files(asset_root: Path) -> dict:
    failures = []
    expected = expected_files()
    for relative, record in expected.items():
        path = asset_root / relative
        if not path.is_file():
            failures.append(f"missing: {relative.as_posix()}")
            continue
        if path.stat().st_size != int(record["size"]):
            failures.append(f"wrong size: {relative.as_posix()}")
            continue
        if sha256_file(path).lower() != str(record["sha256"]).lower():
            failures.append(f"wrong SHA-256: {relative.as_posix()}")

    for asset in YCB_ASSETS.values():
        if not asset.visual_path(asset_root).is_file():
            failures.append(f"registry visual missing: {asset.name}")
        if (
            asset.physics_ready
            and not asset.generated_physics
            and not asset.physics_path(asset_root).is_file()
        ):
            failures.append(f"registry physics missing: {asset.name}")

    return {
        "asset_root": str(asset_root),
        "files_checked": len(expected),
        "objects": len(YCB_ASSETS),
        "physics_ready": sum(asset.physics_ready for asset in YCB_ASSETS.values()),
        "failures": failures,
        "verified": not failures,
    }


def validate_usd(asset_root: Path) -> dict[str, str]:
    try:
        from pxr import Usd
    except ImportError as exc:
        raise RuntimeError(
            "USD validation must run with E:\\work\\IsaacLab\\_isaac_sim\\python.bat"
        ) from exc

    result = {}
    for asset in YCB_ASSETS.values():
        path = asset.visual_path(asset_root)
        stage = Usd.Stage.Open(str(path))
        if stage is None or not stage.GetDefaultPrim().IsValid():
            raise RuntimeError(f"YCB USD failed to open: {path}")
        result[asset.name] = str(stage.GetDefaultPrim().GetPath())
    return result


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, default=DEFAULT_ASSET_ROOT)
    parser.add_argument("--validate-usd", action="store_true")
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    asset_root = arguments.asset_root.expanduser().resolve()
    report = validate_files(asset_root)
    if arguments.validate_usd and report["verified"]:
        report["usd_entrypoints"] = validate_usd(asset_root)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
