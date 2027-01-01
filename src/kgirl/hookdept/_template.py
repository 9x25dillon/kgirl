#!/usr/bin/env python3
"""Hook written by kgirl.hookdept. Exit 2 blocks, exit 0 allows; on an internal error it allows. Stdlib only."""

import json
import re
import sys

SPEC = json.loads("__SPEC__")
SHELL = {"bash", "shell", "command", "exec_command", "local_shell"}
EDIT = {"edit", "write", "multiedit", "notebookedit", "apply_patch"}


def targets(tool, data):
    """(field, path, text) for everything this tool call would run or write."""
    tool = tool.lower()
    if tool in SHELL:
        return [("command", "", str(data.get("command") or data.get("cmd") or ""))]
    if tool not in EDIT:
        return []
    patch = data.get("patch") or data.get("command") if tool == "apply_patch" else None
    if isinstance(patch, str):
        files = []
        for line in patch.splitlines():
            head = re.match(r"\*\*\* (?:Add File|Update File|Delete File|Move to): (.+)", line)
            if head:
                files.append((head.group(1).strip(), []))
            elif line.startswith("+") and files:
                files[-1][1].append(line[1:])
        pairs = [(path, "\n".join(added)) for path, added in files]
    else:
        path = str(data.get("file_path") or data.get("notebook_path") or data.get("path") or "")
        texts = [data.get(k) for k in ("content", "new_string", "new_source")]
        texts += [e.get("new_string") for e in data.get("edits") or [] if isinstance(e, dict)]
        pairs = [(path, "\n".join(t for t in texts if isinstance(t, str)))]
    return [(field, p, p if field == "path" else t) for p, t in pairs for field in ("path", "content")]


def main():
    try:
        payload = json.loads(sys.stdin.read() or "{}")
        found = {"block": [], "warn": []}
        for field, path, text in targets(str(payload.get("tool_name") or ""), payload.get("tool_input") or {}):
            for rule in SPEC["rules"]:
                if rule["field"] == field and re.search(rule.get("only_paths") or "", path) \
                        and re.search(rule["pattern"], text) and rule["message"] not in found[rule["action"]]:
                    found[rule["action"]].append(rule["message"])
    except Exception as exc:
        print(f"{SPEC['name']}: hook error, allowed: {exc}", file=sys.stderr)
        return 0
    if found["block"]:
        print(f"{SPEC['name']}: " + " ".join(found["block"]), file=sys.stderr)
        return 2
    if found["warn"]:
        print(json.dumps({"systemMessage": f"{SPEC['name']}: " + " ".join(found["warn"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
