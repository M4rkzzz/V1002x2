"""Shared library and build-artifact loader for V1002x2 compiled sm_70 extensions."""

import ctypes
import os
from pathlib import Path


def resolve_build_dir() -> Path:
    env = os.environ.get("V1002X2_BUILD_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "build"


def resolve_artifact(name: str, *, required: bool = True) -> Path:
    candidates = [resolve_build_dir() / name, Path(__file__).resolve().parent / name]
    for path in candidates:
        if path.is_file():
            return path
    if required:
        raise FileNotFoundError(
            f"V1002x2 artifact {name!r} not found in {[str(p) for p in candidates]}. "
            "Run scripts/build_all.sh (or set V1002X2_BUILD_DIR)."
        )
    return candidates[0]


def load_lib(name: str) -> ctypes.CDLL:
    return ctypes.CDLL(str(resolve_artifact(name, required=True)))
