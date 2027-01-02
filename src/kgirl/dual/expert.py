"""The coding expert: a 1.5B model that trains every night, sits an exam, and swaps adapters without a restart.

    python -m kgirl.dual expert night      train, examine, judge; the result waits for you
    python -m kgirl.dual expert status     every adapter with its exam score
    python -m kgirl.dual expert use NAME   answer with that adapter from the next question ("base" for none)
    python -m kgirl.dual expert serve      run it on the processor, beside whatever has the graphics card

The base weights never change; each night adds one small adapter. An adapter must beat the one in use on the
held-out TEMPER exam and be accepted by the large model. Then it is marked "passed". Going live takes `use`.
Failures are kept with their reasons.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

from kgirl.harness.llm.base import BackendError, Completion, Message
from kgirl.temper import gate as temper
from kgirl.temper.run import artifact_sha, build_jev_shadow_goals, run_shadow, run_suite
from kgirl.temper.suite import build_stage2_suite

from . import journal_edits, practice, vram
from .config import DualConfig
from .judge import JUDGE_SYSTEM_EXPERT as JUDGE_SYSTEM
from .ledger import DualLedger
from .lora_train import BASE_GGUF_NAME, LLAMA_CPP, QLORA_PY, REPO_ROOT, evict_ollama

TRAINER = REPO_ROOT / "scripts/dual/train_expert.py"
LARGE, LARGE_PORT, UNIT, EXAM_PORT = "kgirl-qwen4", 8082, "kgirl-expert", 8194
SUITE_SEED = 0.4123


def _http(port: int, path: str, body: Any = None, timeout: float = 120) -> Any:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", None if body is None else json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as r:
        return json.load(r)


def healthy(port: int) -> bool:
    try:
        return _http(port, "/health", timeout=2).get("status") == "ok"
    except (OSError, ValueError):
        return False


def _wait(ready: Callable[[], bool], seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if ready():
            return True
        time.sleep(0.5)
    return False


def _systemctl(*words: str) -> subprocess.CompletedProcess:
    return subprocess.run(["systemctl", "--user", *words], capture_output=True, text=True, timeout=120, check=False)


class Arm:
    """The expert with one adapter, or none. The adapter is chosen per request, so two arms share one server."""

    name = "expert"

    def __init__(self, port: int, loras: int, use: int | None):
        self.port, self.model = port, "expert"
        self.lora = [{"id": i, "scale": 1.0 if i == use else 0.0} for i in range(loras)]

    def available(self) -> bool:
        return healthy(self.port)

    def complete(self, system: str, messages: list[Message], max_tokens: int = 128, temperature: float = 0.0,
                 stop: list[str] | None = None, **_: Any) -> Completion:
        body = {"messages": [{"role": "system", "content": system}, *({"role": m.role, "content": m.content} for m in messages)],
                "max_tokens": max_tokens, "temperature": temperature, "stop": stop or [], "lora": self.lora}
        try:
            got = _http(self.port, "/v1/chat/completions", body)
        except (OSError, ValueError, urllib.error.URLError) as exc:
            raise BackendError(f"expert: {exc}") from exc
        return Completion(text=got["choices"][0]["message"].get("content") or "", model=self.model, backend=self.name)


class Expert:
    def __init__(self, cfg: DualConfig, ledger: DualLedger | None = None):
        self.cfg, self.ledger = cfg, ledger
        self.dir = cfg.home / "expert"
        self.f16 = cfg.adapters_dir / "gguf" / BASE_GGUF_NAME
        self.q8 = self.dir / "base-q8.gguf"

    # ---------------------------------------------------------------- what there is
    def state(self) -> dict[str, Any]:
        try:
            return json.loads((self.dir / "state.json").read_text())
        except (OSError, ValueError):
            return {"active": "", "adapters": {}}

    def _save(self, state: dict[str, Any]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / "state.json.new"
        tmp.write_text(json.dumps(state, indent=2) + "\n")
        os.replace(tmp, self.dir / "state.json")

    def gguf(self, name: str) -> Path:
        return self.dir / "adapters" / name / "lora.gguf"

    def _note(self, event: str, **what: Any) -> None:
        if self.ledger is not None:
            self.ledger.record(event, what)

    # ---------------------------------------------------------------- serving and swapping
    def served(self, state: dict[str, Any]) -> list[str]:
        """Adapters the server holds: the one in use and the newest that passed. Each costs about 20 MB."""
        passed = [n for n, a in state["adapters"].items() if a["result"] == "passed" and self.gguf(n).is_file()]
        names = passed[-5:]
        if state["active"] and state["active"] not in names:
            names.append(state["active"])
        return names

    def command(self, *, port: int, names: list[str], gpu: bool, slots: int = 2) -> list[str]:
        cmd = [str(self.cfg.llama_server), "--model", str(self.f16 if gpu else self.q8), "--host", "127.0.0.1", "--port", str(port),
               "--ctx-size", str(4096 * slots), "-np", str(slots), "--threads", "6", "--alias", "kgirl-expert"]
        cmd += ["-ngl", "99"] if gpu else ["--device", "none", "-ngl", "0"]
        if names:
            cmd += ["--lora", ",".join(str(self.gguf(n)) for n in names), "--lora-init-without-apply"]
        return cmd

    def serve(self) -> dict[str, Any]:
        """Start it as a service on the processor, with the adapter in use switched on."""
        if not healthy(self.cfg.coder_port):
            if not self.q8.is_file():
                return {"ok": False, "error": f"{self.q8} is missing; run `kgirl-dual expert prepare`"}
            _systemctl("reset-failed", UNIT)
            done = subprocess.run(["systemd-run", "--user", f"--unit={UNIT}", "--collect", "--quiet", "--nice=5",
                                   "--description=kgirl's coding expert (1.5B, on the processor)",
                                   *self.command(port=self.cfg.coder_port, names=self.served(self.state()), gpu=False)],
                                  capture_output=True, text=True, check=False)
            if done.returncode:
                return {"ok": False, "error": done.stderr.strip()}
            if not _wait(lambda: healthy(self.cfg.coder_port), 60):
                return {"ok": False, "error": f"not ready after a minute; journalctl --user -u {UNIT}"}
        return self._apply(self.state()["active"])

    def _apply(self, name: str) -> dict[str, Any]:
        """Switch the running server to one adapter. Nothing is reloaded."""
        held = _http(self.cfg.coder_port, "/lora-adapters")
        ids = {Path(a["path"]).parent.name: a["id"] for a in held}
        if name and name not in ids:
            return {"ok": False, "missing": True, "error": f"{name} isn't loaded"}
        if held:
            _http(self.cfg.coder_port, "/lora-adapters", [{"id": i, "scale": 1.0 if n == name else 0.0} for n, i in ids.items()])
        now = [Path(a["path"]).parent.name for a in _http(self.cfg.coder_port, "/lora-adapters") if a["scale"] > 0] if held else []
        return {"ok": now == ([name] if name else []), "active": name or "base", "port": self.cfg.coder_port}

    def use(self, name: str, *, force: bool = False) -> dict[str, Any]:
        """Your word: answer with this adapter. Only ones that passed, unless you insist."""
        state = self.state()
        name = "" if name in ("base", "none", "") else name
        if name == "newest":
            name = next((n for n in reversed(state["adapters"]) if state["adapters"][n]["result"] == "passed"), "?")
        if name and name not in state["adapters"]:
            return {"ok": False, "error": f"no adapter called {name}", "known": list(state["adapters"])}
        if name and state["adapters"][name]["result"] != "passed" and not force:
            return {"ok": False, "error": f"{name} didn't pass: {state['adapters'][name]['why']}"}
        before = state["active"]
        state["active"] = name
        self._save(state)
        self._note("expert_use", now=name or "base", before=before or "base", forced=force)
        began, done = time.monotonic(), {"ok": True, "active": name or "base", "note": "used when the expert is started"}
        if healthy(self.cfg.coder_port):
            done = self._apply(name)
            if done.get("missing"):                         # newer than the running server
                _systemctl("stop", UNIT)
                done = self.serve()
        return done | {"before": before or "base", "seconds": round(time.monotonic() - began, 2)}

    # ---------------------------------------------------------------- one night
    def collect(self, out: Path, *, rows: int, seed: float) -> dict[str, Any]:
        """Fresh practice, different every night, plus your accepted edits. Stops if any exam question is in it."""
        found = [r.jsonl() for r in practice.generate(rows, seed)]
        made = len(found)
        journal = Path(os.environ.get("KGIRL_HOME") or Path.home() / ".kgirl") / "agent_service/journal.db"
        if journal.is_file():
            found += list(journal_edits.rows(journal))
        suite = {it.item: it.text for it in build_stage2_suite(SUITE_SEED)}
        leaked = temper.leaks(suite, [temper.train_text(r) for r in found])
        if leaked:
            raise ValueError(f"{len(leaked)} exam questions are in the training data, so nothing was trained")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in found))
        return {"practice": made, "edits": len(found) - made, "leaks": 0}

    def train(self, data: Path, out: Path, *, start: Path | None, minutes: float, steps: int, seed: float) -> dict[str, Any]:
        cmd = [str(QLORA_PY), str(TRAINER), "--base-dir", str(self.cfg.coder_base_dir), "--data", str(data), "--out", str(out),
               "--minutes", str(minutes), "--steps", str(steps), "--seed-float", str(seed)]
        if start:
            cmd += ["--start", str(start)]
        out.mkdir(parents=True, exist_ok=True)
        with (out / "train.log").open("w") as log:
            done = subprocess.run(cmd, stdout=log, stderr=log, timeout=minutes * 60 + 900, check=False,
                                  env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")})
        if done.returncode:
            raise RuntimeError(f"training stopped with {done.returncode}; see {out / 'train.log'}")
        done = subprocess.run([str(QLORA_PY), str(LLAMA_CPP / "convert_lora_to_gguf.py"), str(out), "--base", str(self.cfg.coder_base_dir),
                               "--outfile", str(out / "lora.gguf"), "--outtype", "f16"], capture_output=True, text=True, timeout=600, check=False)
        if done.returncode:
            raise RuntimeError("converting the adapter failed: " + done.stderr[-400:])
        return json.loads((out / "train_report.json").read_text())

    def exam(self, name: str, data: Path, *, limit: int = 0) -> dict[str, Any]:
        """The new adapter against the one in use, same questions, on the graphics card."""
        active = self.state()["active"]
        names = ([active] if active else []) + [name]
        log = (self.dir / "exam.log").open("w")
        server = subprocess.Popen(self.command(port=EXAM_PORT, names=names, gpu=True, slots=1), stdout=log, stderr=log)
        try:
            if not _wait(lambda: healthy(EXAM_PORT) or server.poll() is not None, 90) or server.poll() is not None:
                raise RuntimeError(f"the exam server didn't start; see {self.dir / 'exam.log'}")
            base, tuned = Arm(EXAM_PORT, len(names), 0 if active else None), Arm(EXAM_PORT, len(names), len(names) - 1)
            sha = artifact_sha(self.gguf(name))
            how = dict(temps=(0.0,), seeds=(SUITE_SEED,), suite_seed=SUITE_SEED, limit=limit, log=lambda *a: None)
            rows = run_suite(base, arm="base", artifact=active or "base", **how) + run_suite(tuned, arm="tuned", artifact=sha, **how)
            shadow = run_shadow(base, tuned, build_jev_shadow_goals(), temperature=0.0, canonicalize=True)
        finally:
            server.terminate()
            server.wait(20)
            log.close()
        suite = {it.item: it.text for it in build_stage2_suite(SUITE_SEED)}
        verdict = temper.evaluate(rows, artifact=sha, suite=suite, shadow=shadow,
                                  train=[temper.train_text(json.loads(x)) for x in data.read_text().splitlines()])
        (self.dir / "adapters" / name / "exam.json").write_text(json.dumps({"verdict": verdict, "shadow": shadow, "rows": rows}) + "\n")
        return verdict

    def judge(self, evidence: dict[str, Any]) -> tuple[bool, str]:
        if not healthy(LARGE_PORT):
            _systemctl("start", LARGE)
            if not _wait(lambda: healthy(LARGE_PORT), 180):
                return False, "the judge didn't start"
        body = {"messages": [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": json.dumps(evidence, sort_keys=True)}],
                "max_tokens": 2000, "temperature": 0}
        try:
            said = _http(LARGE_PORT, "/v1/chat/completions", body, 600)["choices"][0]["message"].get("content") or ""
        except (OSError, ValueError) as exc:
            return False, f"the judge couldn't answer: {exc}"
        return bool(re.match(r"\W*ACCEPT\b", said.strip())), said.strip()[:400]

    def learn_from(self, state: dict[str, Any]) -> str:
        """Lessons build on the best exam score so far, even one waiting for you. What is in use doesn't change."""
        good = [(a["exam"]["after"], n) for n, a in state["adapters"].items()
                if a.get("exam") and all(ok for g, ok in a["exam"]["gates"].items() if g != "G4") and self.gguf(n).is_file()]
        return max(good)[1] if good else state["active"]

    def night(self, *, minutes: float = 25, steps: int = 1000, rows: int = 6000, log: Callable[..., None] = print) -> dict[str, Any]:
        self.dir.mkdir(parents=True, exist_ok=True)
        with (self.dir / "night.lock").open("w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return {"ok": False, "error": "a run is already going"}
            state = self.state()
            count = len(state["adapters"]) + 1
            name, seed = f"night-{count:03d}", (0.1 + count * 0.6180339887498949) % 1    # a new seed each night, and repeatable
            learn_from = self.learn_from(state)
            out, data = self.dir / "adapters" / name, self.dir / "data" / f"{name}.jsonl"
            report: dict[str, Any] = {"made": time.strftime("%Y-%m-%d %H:%M"), "result": "failed", "why": "",
                                      "from": learn_from or "base", "compared_with": state["active"] or "base"}
            try:
                report["data"] = self.collect(data, rows=rows, seed=seed)
                log(f"{name}: {report['data']}")
                with self._card_free():
                    got = self.train(data, out, start=out.parent / learn_from if learn_from else None,
                                     minutes=minutes, steps=steps, seed=seed)
                    report["training"] = {k: got[k] for k in ("steps", "first_loss", "last_loss", "stops", "seconds", "peak_mib") if k in got}
                    log(f"{name}: {report['training']}")
                    self._decide(name, data, report, log)
            except Exception as exc:  # the night is recorded whatever happens
                report["why"] = f"{type(exc).__name__}: {exc}"
            self._record(name, report)
            return {"ok": report["result"] != "failed", "name": name, **report}

    def _decide(self, name: str, data: Path, report: dict[str, Any], log: Callable[..., None]) -> None:
        verdict = self.exam(name, data)
        gates = verdict["gates"]
        g2 = gates["G2"]
        report["exam"] = {"verdict": verdict["verdict"], "before": g2["base"], "after": g2["tuned"], "p": g2["p"],
                          "gates": {g: v["pass"] for g, v in gates.items()}, "changed_decisions": gates["G4"].get("rho"),
                          "families": {f: v["delta"] for f, v in gates["G3"]["families"].items()}}
        log(f"{name}: {report['exam']}")
        failed = [g for g, v in gates.items() if not v["pass"]]
        if failed:
            report.update(result="held", why=f"exam checks failed: {', '.join(failed)}")
            return
        report["judge_wanted"] = True

    def _record(self, name: str, report: dict[str, Any]) -> None:
        if report.pop("judge_wanted", False) and not report["why"]:
            ok, said = self.judge({"exam": report["exam"], "training": report.get("training"), "data": report.get("data")})
            report.update(judge=said, result="passed" if ok else "held", why="" if ok else "the judge did not accept it")
        state = self.state()
        state["adapters"][name] = report
        self._save(state)
        self._note("expert_night", name=name, **{k: report.get(k) for k in ("result", "why", "exam", "training", "from")})

    @contextmanager
    def _card_free(self) -> Iterator[None]:
        """Borrow the graphics card: pause the large model, and bring it back if it was on."""
        was_on = _systemctl("is-active", "-q", LARGE).returncode == 0
        if was_on:
            _systemctl("stop", LARGE)
        try:
            evict_ollama(self.cfg)
            free = lambda: float((vram.snapshot().get("gpu") or {}).get("vram_free_mib") or 0)
            if not _wait(lambda: free() >= 5000, 30):
                raise RuntimeError(f"only {free():.0f} MiB of graphics memory is free, and training needs 5000")
            yield
        finally:
            if was_on:
                _systemctl("start", LARGE)

    def prepare(self) -> dict[str, Any]:
        """Make the two base files from the downloaded model, once."""
        self.dir.mkdir(parents=True, exist_ok=True)
        self.f16.parent.mkdir(parents=True, exist_ok=True)
        for path, kind in ((self.f16, "f16"), (self.q8, "q8_0")):
            if not path.is_file():
                done = subprocess.run([str(QLORA_PY), str(LLAMA_CPP / "convert_hf_to_gguf.py"), str(self.cfg.coder_base_dir),
                                       "--outfile", str(path), "--outtype", kind], capture_output=True, text=True, check=False)
                if done.returncode:
                    return {"ok": False, "error": done.stderr[-400:]}
        return {"ok": True, "bases": [str(self.f16), str(self.q8)]}

    def lines(self) -> list[str]:
        """In words, for the overview and the voice."""
        state = self.state()
        out = [f"In use: {state['active'] or 'the base model'}, " + (f"running on port {self.cfg.coder_port}" if healthy(self.cfg.coder_port) else "not running")]
        for name, a in list(state["adapters"].items())[-5:]:
            e = a.get("exam")
            score = f", exam {e['before']:.0%} before and {e['after']:.0%} after" if e else ""
            out.append(f"{name} ({a['made']}): {a['result']}{score}" + (f". {a['why']}" if a["why"] else ""))
        return out


def main(cfg: DualConfig, ledger: DualLedger, argv: list[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="kgirl-dual expert", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="do", required=True)
    for word in ("status", "serve", "prepare"):
        sub.add_parser(word)
    night = sub.add_parser("night")
    night.add_argument("--minutes", type=float, default=25)
    night.add_argument("--rows", type=int, default=6000)
    use = sub.add_parser("use")
    use.add_argument("name")
    use.add_argument("--anyway", action="store_true", help="use one that didn't pass")
    args = ap.parse_args(argv)
    expert = Expert(cfg, ledger)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))       # so a stopped night still gives the graphics card back
    if args.do == "status":
        print("\n".join(expert.lines()))
        return 0
    done = expert.night(minutes=args.minutes, rows=args.rows) if args.do == "night" else \
        expert.use(args.name, force=args.anyway) if args.do == "use" else getattr(expert, args.do)()
    print(json.dumps(done, indent=2))
    return 0 if done["ok"] else 1
