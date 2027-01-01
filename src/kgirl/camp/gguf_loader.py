"""Small import seam for the existing read-only GGUF inspector."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def read_gguf_tensor_slice(
    path: str | Path,
    tensor_name: str,
    *,
    start_elem: int = 0,
    count: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    from kgirl.flash1214.gguf_inspect import read_gguf_tensor_slice as reader

    return reader(path, tensor_name, start_elem=start_elem, count=count)
