"""Reads code before it runs: how each part moves, whether it can work, and where it can't.

Reading never runs anything. Running only happens when asked, in a sealed box: no
network, none of your files, a few seconds, a little memory.
"""
import ast, builtins, json, os, re, selectors, shutil, signal, subprocess, sys, tempfile, time
from pathlib import Path

# what a line does decides how its letters move
LINE = [
    ("still",   r"#(?!!)|//|/\*|\*"),
    ("slide",   r"(import|from|source|use|using|include|require|cd|cp|mv|git|curl|wget)\b|#!|#include"),
    ("spin",    r"(async\s+)?(def|class|function|fn|func|lambda|@\w+|\w+\s*\(\)\s*\{)"),
    ("flip",    r"(async\s+)?for\b|do\b|done\b|foreach\b|xargs\b"),
    ("whirl",   r"(while|until|loop)\b"),
    ("sway",    r"(if|elif|else|elseif|case|match|switch|then|fi|esac|test|\[\[?)\b|\[\[? "),
    ("pull",    r"(return|yield|break|continue|exit)\b"),
    ("shiver",  r"(try|except|finally|raise|assert|throw|catch|trap)\b"),
    ("open",    r"(with|open|cat|less|head|tail|ls|find|grep|mkdir|touch)\b"),
    ("rise",    r"(print|echo|printf|console\.log|puts|write)\b"),
    ("fall",    r"(del|rm|rmdir|kill|pkill|unset|drop)\b"),
    ("breathe", r"(sleep|wait|await|time\.sleep|input|read)\b"),
    ("drop",    r"[\w.\[\]'\", ]+\s*(:\s*[\w\[\], .]+)?\s*([-+*/|&]|\*\*|//)?=(?!=)|(set|let|const|var|export|local)\b"),
]
WORD = {"print": "rise", "echo": "rise", "len": "swell", "sum": "swell", "max": "swell", "min": "swell", "sorted": "flip", "sort": "flip", "reversed": "flip", "range": "flip",
        "open": "open", "sleep": "breathe", "input": "breathe", "append": "drop", "join": "slide", "split": "open", "remove": "fall", "pop": "fall", "round": "swell", "abs": "swell"}
u16 = lambda s, i: len(s[:i].encode("utf-16-le")) // 2


def language(code):
    s = code.strip()
    if re.match(r"#!.*\b(ba|z|)sh\b", s): return "bash"
    if re.match(r"#!.*\bfish\b", s) or re.search(r"^\s*(set -[a-z]+ \w+ |end\s*$)", s, re.M) and not re.search(r"^\s*(def|import) ", s, re.M): return "fish"
    if re.search(r"^\s*(def \w+\(|import \w|from [\w.]+ import|class \w+.*:|print\(|for \w.* in .*:|while .*:|if .*:\s*$|elif |return\b|pass\s*$|try:|else:|except\b.*:|\w+ = [^;{]*$)", s, re.M): return "python"
    if re.search(r"^\s*(\$ |sudo |echo |cd |ls\b|cat |grep |git |mkdir |rm |cp |mv |for \w+ in .*; do|if \[|fi$|done$)", s, re.M): return "bash"
    if re.search(r"[{};]\s*$|\b(const|let|var|function|=>)\b", s, re.M): return "other"
    try: ast.parse(s); return "python"
    except (SyntaxError, ValueError): return "other"


def moves(code):
    out, at = [], 0
    for line in code.split("\n"):
        s = line.strip(); start = at + len(line) - len(line.lstrip())
        if s:
            how = next((m for m, r in LINE if re.match(r, s)), "hop" if re.match(r"[\w.]+\(", s) else "swell" if re.search(r"[-+*/%<>]", s) else "hop")
            out.append([u16(code, start), u16(code, at + len(line)), how])
            if how != "still":
                for m in re.finditer(r"\b(\w+)(?=\()", line):
                    if m[1] in WORD and WORD[m[1]] != how: out.append([u16(code, at + m.start()), u16(code, at + m.end()), WORD[m[1]]])
        at += len(line) + 1
    return out


def _missing(tree):
    """Names something still leans on that nothing here makes."""
    made, used = set(dir(builtins)) | {"__file__", "__name__", "__doc__"}, []
    for n in ast.walk(tree):
        if isinstance(n, ast.Name): used.append(n) if isinstance(n.ctx, ast.Load) else made.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): made.add(n.name)
        elif isinstance(n, ast.arg): made.add(n.arg)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                if a.name == "*": return []
                made.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, ast.ExceptHandler) and n.name: made.add(n.name)
        elif isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name: made.add(n.name)
        elif isinstance(n, ast.MatchMapping) and n.rest: made.add(n.rest)
        elif isinstance(n, (ast.Global, ast.Nonlocal)): made.update(n.names)
    return sorted((n for n in used if n.id not in made), key=lambda n: (n.lineno, n.col_offset))


def makes(code):
    """Names a loose piece would bring with it, even if it can't stand on its own."""
    return sorted(set(re.findall(r"^\s*(?:async\s+)?(?:def|class)\s+(\w+)", code, re.M)) | set(re.findall(r"^\s*(\w+)\s*(?::[^=\n]+)?=(?!=)", code, re.M))
                  | {(a or b.split(".")[0]) for l in re.findall(r"^\s*(?:from\s+\S+\s+)?import\s+(.+)", code, re.M) for b, a in re.findall(r"([\w.]+)(?:\s+as\s+(\w+))?", l)}
                  | {n for l in re.findall(r"^\s*(?:async\s+)?for\s+(.+?)\s+in\b", code, re.M) for n in re.findall(r"\w+", l)})


def _place(code, line, col=0):
    lines = code.split("\n"); line = max(1, min(line, len(lines))); return sum(len(x) + 1 for x in lines[:line - 1]) + max(0, min(col, len(lines[line - 1])))


def read(code):
    """{lang, moves, ok: True/False/None, why, at}. None means it can't tell."""
    lang = language(code); r = {"lang": lang, "moves": moves(code), "ok": None, "why": "", "at": -1, "needs": ""}
    if not code.strip(): return r
    if lang == "python":
        try: tree = ast.parse(code); compile(tree, "<piece>", "exec")
        except (SyntaxError, ValueError) as e:
            n = getattr(e, "lineno", 1) or 1; r.update(ok=False, why=f"Line {n}: {getattr(e, 'msg', e)}.", at=u16(code, _place(code, n, (getattr(e, "offset", 1) or 1) - 1))); return r
        gone = _missing(tree)
        if gone:
            n = gone[0]; col = len(code.split("\n")[n.lineno - 1].encode()[:n.col_offset].decode(errors="ignore"))
            r.update(ok=False, needs=n.id, why=f"Line {n.lineno} still needs “{n.id}”, and nothing here makes it.", at=u16(code, _place(code, n.lineno, col))); return r
        r["ok"] = True
    elif lang in ("bash", "fish") and shutil.which(lang):
        try: p = subprocess.run([lang, "-n"], input=code, capture_output=True, text=True, timeout=5)
        except subprocess.TimeoutExpired: return r
        if p.returncode:
            m = re.search(r"line (\d+)", p.stderr); n = int(m[1]) if m else 1
            first = (p.stderr.strip().splitlines() or ["it doesn't read as " + lang])[0]
            r.update(ok=False, why=f"Line {n}: {first.split(': ', 2)[-1]}.", at=u16(code, _place(code, n)))
        else: r["ok"] = True
    return r


def mend(code):
    """After a cut: put right what cutting breaks, only if the result reads as whole. Returns (code, what was done)."""
    if language(code) != "python": return code, ""
    def reads(c):
        try: ast.parse(c); return None
        except (SyntaxError, ValueError) as e: return e
    if reads(code) is None: return code, ""
    c, did = code, []
    for _ in range(8):
        e = reads(c)
        if e is None: return c, "; ".join(dict.fromkeys(did))
        lines, n, msg = c.split("\n"), (getattr(e, "lineno", 1) or 1), str(getattr(e, "msg", e)); n = max(1, min(n, len(lines)))
        if "expected an indented block" in msg:
            i = n - 1
            head = next((k for k in range(min(i, len(lines) - 1), -1, -1) if lines[k].rstrip().endswith(":")), None)
            if head is None: break
            pad = re.match(r"\s*", lines[head])[0] + "    "; lines.insert(head + 1, pad + "pass"); did.append(f"line {head + 2} has “pass” where the cut left nothing")
        elif "unexpected indent" in msg or "unindent does not match" in msg:
            i = n - 1; mine = len(lines[i]) - len(lines[i].lstrip())
            above = next((lines[k] for k in range(i - 1, -1, -1) if lines[k].strip()), ""); want = len(above) - len(above.lstrip()) + (4 if above.rstrip().endswith(":") else 0)
            if mine <= want: break
            while i < len(lines) and (not lines[i].strip() or len(lines[i]) - len(lines[i].lstrip()) >= mine):
                if lines[i].strip(): lines[i] = lines[i][mine - want:]
                i += 1
            did.append(f"moved the lines from {n} back into place")
        elif "was never closed" in msg:
            i = n - 1; opened = {"(": ")", "[": "]", "{": "}"}; stack = [opened[ch] for ch in re.sub(r"(['\"]).*?\1", "", lines[i]) if ch in opened]
            for ch in re.sub(r"(['\"]).*?\1", "", lines[i]):
                if ch in stack: stack.remove(ch)
            if not stack: break
            colon = lines[i].rstrip().endswith(":"); body = re.sub(r"[\s,:+\-*/]+$", "", lines[i]); lines[i] = body + "".join(reversed(stack)) + (":" if colon else ""); did.append(f"closed the bracket on line {n}")
        elif re.search(r"([+\-*/%,=]|\b(and|or|not|in))\s*$", lines[n - 1]) and not re.search(r"=\s*$", lines[n - 1]):
            lines[n - 1] = re.sub(r"\s*([+\-*/%,]|\b(and|or|not|in))\s*$", "", lines[n - 1]); did.append(f"trimmed the loose end on line {n}")
        elif re.match(r"\s*(else|elif|except|finally)\b", lines[n - 1]):
            pad = len(lines[n - 1]) - len(lines[n - 1].lstrip()); j = n
            while j < len(lines) and (not lines[j].strip() or len(lines[j]) - len(lines[j].lstrip()) > pad): j += 1
            break                                     # its other half was cut away: that's for you to decide, not me
        else: break
        c = "\n".join(lines)
    return code, ""


BOX = r'''
import json, os, sys, io, linecache
code = open("/box/piece.py").read(); _ctrl = os.fdopen(int(os.environ.pop("SECOND_CTRL_FD")), "w", encoding="utf-8"); ran = set(); left = [60000]
def send(**k): _ctrl.write(json.dumps(k) + "\n"); _ctrl.flush()
def here():
    f, n = sys._getframe(2), 0
    while f:
        if f.f_code.co_filename == "<piece>": return f.f_lineno
        f = f.f_back
    return 0
class Out(io.TextIOBase):
    def writable(self): return True
    def write(self, s):
        if left[0] > 0: send(line=here(), text=s[:left[0]]); left[0] -= len(s)
        return len(s)
def trace(f, e, a):
    if f.f_code.co_filename != "<piece>": return None
    if e == "line" and f.f_lineno not in ran: ran.add(f.f_lineno); send(ran=f.f_lineno)
    return trace
sys.stdout = sys.stderr = Out(); sys.argv = ["piece"]
try:
    c = compile(code, "<piece>", "exec"); sys.settrace(trace); exec(c, {"__name__": "__main__"}); sys.settrace(None); send(end="ok")
except SystemExit: sys.settrace(None); send(end="ok")
except BaseException as e:
    sys.settrace(None); t, n = e.__traceback__, 0
    while t:
        if t.tb_frame.f_code.co_filename == "<piece>": n = t.tb_lineno
        t = t.tb_next
    send(end="bad", line=n, why=("It wanted someone to type, and I can't pass that in yet" if isinstance(e, EOFError) else f"{type(e).__name__}: {e}"))
'''


MAX_PIPE_BYTES = 131072
MAX_CTRL_BYTES = 262144


def _run_bounded(cmd, *, seconds, max_bytes=MAX_PIPE_BYTES, ctrl_bytes=MAX_CTRL_BYTES, with_ctrl=False):
    """Run cmd capturing stdout/stderr (and optional control fd) with hard byte caps and deadline."""
    ctrl_r = ctrl_w = None
    pass_fds = ()
    if with_ctrl:
        ctrl_r, ctrl_w = os.pipe()
        os.set_inheritable(ctrl_w, True)
        pass_fds = (ctrl_w,)
        cmd = [*cmd[:-4], "--setenv", "SECOND_CTRL_FD", str(ctrl_w), *cmd[-4:]]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        pass_fds=pass_fds,
    )
    if ctrl_w is not None:
        os.close(ctrl_w)
    sel = selectors.DefaultSelector()
    bufs = {"out": bytearray(), "err": bytearray()}
    caps = {"out": max_bytes, "err": max_bytes}
    sel.register(proc.stdout, selectors.EVENT_READ, "out")
    sel.register(proc.stderr, selectors.EVENT_READ, "err")
    if ctrl_r is not None:
        os.set_blocking(ctrl_r, False)
        bufs["ctrl"] = bytearray()
        caps["ctrl"] = ctrl_bytes
        sel.register(ctrl_r, selectors.EVENT_READ, "ctrl")
    late = overflow = False
    deadline = time.monotonic() + seconds + 2
    try:
        while sel.get_map():
            wait = deadline - time.monotonic()
            if wait <= 0:
                late = True
                break
            for key, _ in sel.select(timeout=min(wait, 0.2)):
                chunk = os.read(key.fd, 8192)
                if not chunk:
                    sel.unregister(key.fileobj)
                    continue
                name = key.data
                room = caps[name] - len(bufs[name])
                if len(chunk) > room:
                    bufs[name] += chunk[:max(0, room)]
                    overflow = True
                    break
                bufs[name] += chunk
            if overflow:
                break
        if late or overflow:
            try: os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            rc = proc.wait(timeout=2)
        else:
            rc = proc.wait(timeout=max(0.1, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        late = True
        try: os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError: pass
        rc = proc.wait(timeout=2)
    finally:
        sel.close()
        proc.stdout.close()
        proc.stderr.close()
        if ctrl_r is not None:
            os.close(ctrl_r)
    return (
        rc,
        bufs["out"].decode(errors="replace"),
        bufs["err"].decode(errors="replace"),
        bufs.get("ctrl", b"").decode(errors="replace"),
        late,
        overflow,
    )


def run(code, seconds=8):
    """Run it in a sealed box. {ok, out: [[line, text]], ran: [lines], why, at}"""
    lang = language(code); r = {"ok": False, "out": [], "ran": [], "why": "", "at": -1}
    if lang not in ("python", "bash", "fish"): return {**r, "why": "I can only run Python and shell so far."}
    if not shutil.which("bwrap"): return {**r, "why": "I won't run code here without a sealed box, and bubblewrap isn't installed."}
    with tempfile.TemporaryDirectory(prefix="second-") as td:
        name = "piece.py" if lang == "python" else "piece.sh"; Path(td, name).write_text(code); Path(td, "box.py").write_text(BOX)
        links = [a for d in ("bin", "sbin", "lib", "lib64") if Path("/" + d).is_symlink() for a in ("--symlink", "usr/" + d if d != "lib64" else "usr/lib", "/" + d)]
        # --nofile=64 caps open descriptors; --nproc is intentionally omitted because Linux counts RLIMIT_NPROC per real host UID.
        cmd = ["prlimit", "--as=2147483648", "--fsize=20000000", "--nofile=64", f"--cpu={seconds}", "--core=0", "--", "bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
               "--setenv", "PATH", "/usr/bin", "--setenv", "HOME", "/tmp", "--setenv", "LANG", "C.UTF-8", "--ro-bind", "/usr", "/usr", *links, "--proc", "/proc", "--dev", "/dev",
               "--tmpfs", "/tmp", "--ro-bind", td, "/box", "--chdir", "/tmp"]
        if lang == "python":
            cmd += ["/usr/bin/python3", "-I", "-B", "/box/box.py"]
            rc, so, se, ctrl_txt, late, overflow = _run_bounded(cmd, seconds=seconds, with_ctrl=True)
        else:
            cmd += ["/usr/bin/" + lang, "/box/piece.sh"]
            rc, so, se, ctrl_txt, late, overflow = _run_bounded(cmd, seconds=seconds, with_ctrl=False)
    if overflow:
        return {**r, "out": ([[0, (so + se)[:60000]]] if (so or se) else []), "why": "It printed too much at once, so I stopped it."}
    if lang != "python":
        if so or se: r["out"] = [[0, (so + se)[:60000]]]
        m = re.search(r"line (\d+)", se) if rc else None; r.update(ok=rc == 0 and not late, why="" if rc == 0 and not late else f"It was still going after {seconds} seconds, so I stopped it." if late else (se.strip().splitlines() or [f"It stopped with code {rc}."])[-1])
        if m: r["at"] = u16(code, _place(code, int(m[1])))
        return r
    end = None
    for l in ctrl_txt.splitlines():
        try: d = json.loads(l)
        except ValueError: continue
        if "text" in d:
            if r["out"] and r["out"][-1][0] == d["line"]: r["out"][-1][1] += d["text"]
            else: r["out"].append([d["line"], d["text"]])
        elif "ran" in d: r["ran"].append(d["ran"])
        elif "end" in d: end = d
    if end and end.get("end") == "ok" and rc == 0 and not late: r["ok"] = True
    elif end and end.get("end") != "ok": r["why"] = (f"Line {end['line']}. " if end["line"] else "") + end["why"] + "."; r["at"] = u16(code, _place(code, end["line"])) if end["line"] else -1
    elif end and rc != 0: r["why"] = f"It stopped with code {rc}."
    elif rc == 0 and not late: r["why"] = "It stopped without reporting how it finished."
    else: r["why"] = f"It was still going after {seconds} seconds, so I stopped it." if late or rc in (-9, 137, -24, 152) else "The box wouldn't start: " + (se.strip().splitlines() or ["no reason given"])[-1]
    return r
