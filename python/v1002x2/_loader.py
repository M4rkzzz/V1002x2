"""Shared library loader for V1002x2 compiled sm_70 CUDA extensions."""

import ctypes
import os
from pathlib import Path


def resolve_build_dir() -> Path:
    env = os.environ.get("V1002X2_BUILD_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "build"


def load_lib(name: str) -> ctypes.CDLL:
    path = resolve_build_dir() / name
    if not path.is_file():
        raise FileNotFoundError(
            f"V1002x2 library {name!r} not found at {path}. "
            "Run scripts/build_all.sh or set V1002X2_BUILD_DIR."
        )
    return ctypes.CDLL(str(path))
