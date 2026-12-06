"""Loader for the Pi0 A100 SM80 MegaKernel DSO."""
from __future__ import annotations

import importlib.machinery
import importlib.util
from pathlib import Path
from types import ModuleType


UNIFIED_MODULE_NAME = "qimeng_pi0_a100_kernel"


def kernel_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "kernel"


def load_kernel(
    name: str = UNIFIED_MODULE_NAME,
    directory: str | Path | None = None,
) -> ModuleType:
    if name != UNIFIED_MODULE_NAME:
        raise ValueError(
            f"unknown Pi0 kernel {name!r}; expected unified {UNIFIED_MODULE_NAME!r}"
        )
    root = kernel_dir() if directory is None else Path(directory).expanduser().resolve()
    candidates = [
        root / f"{name}{suffix}"
        for suffix in importlib.machinery.EXTENSION_SUFFIXES
        if (root / f"{name}{suffix}").is_file()
    ]
    if len(candidates) != 1:
        raise ImportError(
            f"expected one extension for this Python ABI named {name} in {root}; "
            f"run `make QIMENG_PYTHON=${{QIMENG_PYTHON}}` there"
        )
    dso = candidates[0].resolve()
    spec = importlib.util.spec_from_file_location(name, dso)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create an import spec for {dso}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if (
        Path(module.__file__ or "").resolve() != dso
        or not callable(getattr(module, "mk", None))
        or not callable(getattr(module, "build_tensor_table", None))
    ):
        raise ImportError(f"{dso} does not expose expected mk/build_tensor_table entrypoints")
    return module


__all__ = ["UNIFIED_MODULE_NAME", "kernel_dir", "load_kernel"]
