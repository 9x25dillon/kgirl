"""kgirl package.

The older packages (core, quantum, cognitive, neural, llm, utils, embeddings, api) were moved to
`legacy/src/kgirl/` on 2026-12-04 so the maintained code, the default Atlas index and CI stay focused.
No maintained package imports them; this path entry keeps `kgirl.<legacy name>` importable for the
legacy tests and scripts under `legacy/`.
"""

from pathlib import Path as _Path

_LEGACY = _Path(__file__).resolve().parents[2] / "legacy" / "src" / "kgirl"
if _LEGACY.is_dir():
    __path__.append(str(_LEGACY))  # noqa: F821 - __path__ is set by the import system for packages
del _Path, _LEGACY
