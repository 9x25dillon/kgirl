"""Cutting and joining. Works on text only; nothing here can touch a file.

Positions come from the screen, counted the way Qt counts (UTF-16).
"""
import re

OP = r"\*\*|[+\-*/×÷^]|\bof\b|\bplus\b|\bminus\b|\btimes\b|\bdivided by\b|(?<=[\d\s)])x(?=[\d\s(])"


def _at(text, pos): return len(text.encode("utf-16-le")[:max(0, pos) * 2].decode("utf-16-le", "ignore"))


def _word(text, i, forward):
    """The nearest edge of a word, so a careless line doesn't leave half of one."""
    if not (0 < i < len(text)) or not (text[i - 1].isalnum() and text[i].isalnum()): return i
    a = b = i
    while a > 0 and text[a - 1].isalnum(): a -= 1
    while b < len(text) and text[b].isalnum(): b += 1
    return a if i - a < b - i or (i - a == b - i and not forward) else b


def _ops(text):
    """Places a sum can be cut: between its terms, outside brackets if it can."""
    out = [[], []]
    for m in re.finditer(OP, text):
        before = text[:m.start()].rstrip()
        if not before or before[-1] in "+-*/×÷^(": continue                 # a sign, not an operation
        out[1 if before.count("(") != before.count(")") else 0].append(m.start())
    return out[0]


def halves(text, pos, kind):
    """Cut from top to bottom through one line, or from side to side between lines."""
    i = _at(text, pos)
    if kind == "reckon":
        ops = _ops(text)
        if not ops: return None
        i = min(ops, key=lambda o: abs(o - i))
    elif kind != "code": i = _word(text, i, True)
    a, b = text[:i].rstrip(), text[i:].strip("\n") if kind == "code" else text[i:].strip()
    return [a, b] if a.strip() and b.strip() else None


def columns(text, rows, kind):
    """Cut downwards through many lines: rows are [start, where the blade crossed, end]."""
    if len(rows) == 1: return halves(text, rows[0][1], kind)
    left, right = [], []
    for s, c, e in rows:
        s, c, e = _at(text, s), _at(text, c), _at(text, e); c = c if kind == "code" else max(s, min(e, _word(text, c, True)))
        left.append(text[s:c].rstrip()); right.append(text[c:e].strip("\n") if kind == "code" else text[c:e].strip())
    a, b = "\n".join(left).strip("\n"), "\n".join(right).strip("\n")
    return [a, b] if a.strip() and b.strip() else None


def lift(text, ranges, kind):
    """Take out what was drawn around. Returns what stays, what came out, and where it was."""
    spans = []
    for a, b in ranges:
        a, b = sorted((_at(text, a), _at(text, b)))
        if kind not in ("code", "reckon"): a, b = _word(text, a, False), _word(text, b, True)
        if kind != "code":
            while a < b and text[a].isspace(): a += 1
            while b > a and text[b - 1].isspace(): b -= 1
        else:                                         # whole lines leave whole, not as an empty line
            head = text.rfind("\n", 0, a) + 1
            if not text[head:a].strip(): a = head
        if b > a: spans.append([a, b])
    joined = []
    for a, b in sorted(spans):
        if joined and not text[joined[-1][1]:a].strip(): joined[-1][1] = max(b, joined[-1][1])
        else: joined.append([a, b])
    cut = "\n".join(text[a:b].strip("\n") if kind == "code" else text[a:b].strip() for a, b in joined)
    if not cut.strip(): return None
    rest, last = "", 0
    for a, b in joined:
        before, after = text[last:a], text[b:]
        rest += before
        if kind == "code" and (a == 0 or text[a - 1] == "\n") and text[b:b + 1] == "\n": b += 1
        if kind != "code" and rest.endswith((" ", "\n")) and after[:1] == " ": b += 1
        last = b
    rest += text[last:]
    if kind == "reckon":
        rest = re.sub(rf"(?:{OP})\s*(?=(?:{OP})\s)", "", rest); rest = re.sub(rf"^\s*(?:\*\*|[+*/×÷^])\s*|\s*(?:{OP})\s*$", "", rest).strip()
    else: rest = re.sub(r"\n{3,}", "\n\n", rest).strip("\n") if kind == "code" else re.sub(r"\n{3,}", "\n\n", rest).strip()
    return [rest, cut, len(text[:joined[0][0]].encode("utf-16-le")) // 2]


def back(text, piece, pos, kind):
    """Slot a cut piece in where it came from."""
    i = _at(text, pos)
    if kind == "code":
        if i and text[i - 1:i] != "\n": i = text.rfind("\n", 0, i) + 1 if not text[text.rfind("\n", 0, i) + 1:i].strip() else (text.find("\n", i) + 1 or len(text))
        a, b = text[:i], text[i:]; return (a.rstrip("\n") + "\n" if a else "") + piece.strip("\n") + ("\n" + b if b else "")
    a, b = text[:i], text[i:]
    if "\n" in piece: return "\n".join(x for x in (a.rstrip(), piece, b.strip()) if x)
    return a + (" " if a and not a[-1].isspace() else "") + piece + (" " if b and not b[0].isspace() and b[0] not in ",.;:!?)" else "") + b


def join(a, b, ka, kb):
    """Put two pieces together. Sums join as sums; anything else, one under the other."""
    if ka == kb == "reckon":
        if re.match(rf"\s*(?:{OP})", a) and not re.match(rf"\s*(?:{OP})", b): a, b = b, a           # the half that starts with a sign goes second
        return [f"{a.strip()} {'' if re.match(rf'\s*(?:{OP})', b) else '+ '}{b.strip()}", "reckon"]
    return [a.rstrip() + ("\n" if ka == kb == "code" else "\n\n") + b.strip("\n"), ka if ka == kb else "talk" if "code" not in (ka, kb) else "code"]
