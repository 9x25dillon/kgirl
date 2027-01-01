"""Child-process entry point for one kgirl job: `python -m kgirl.harness.agent_service.jobrun JOB_DIR`.

Reads JOB_DIR/request.json ({"tool", "args"}), runs that tool exactly as the MCP server would, and writes
JOB_DIR/result.json ({"ok": true, "text": ...} or {"ok": false, "error": ...}). Progress goes to stdout, which the
JobManager captures in JOB_DIR/log.txt.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path


def main(job_dir: str) -> int:
    jdir = Path(job_dir)
    req = json.loads((jdir / "request.json").read_text())
    result: dict
    try:
        from ..assistant import Assistant
        from .engine import CodingService
        from .tools import mcp_tools

        a = Assistant(home=Path(req["home"])) if req.get("home") else Assistant()
        service = CodingService(a, mode="job")
        try:
            tools, _ = mcp_tools(service)
            print(f"job: running {req['tool']}", flush=True)
            text = tools[req["tool"]][1](req["args"])
            result = {"ok": True, "text": text}
        finally:
            service.close()
    except Exception as exc:  # noqa: BLE001 - the parent reports the failure
        traceback.print_exc()
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    tmp = jdir / "result.json.tmp"
    tmp.write_text(json.dumps(result, ensure_ascii=False))
    tmp.replace(jdir / "result.json")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
