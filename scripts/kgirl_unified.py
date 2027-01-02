"""Run the unified CLI from this checkout without installing or exporting PYTHONPATH."""
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from kgirl.unified.__main__ import main

    raise SystemExit(main())
