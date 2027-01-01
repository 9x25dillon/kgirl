"""Replace one named definition (function, method, class) in a source file, by qualified name.

`kgirl_patch` needs search text that matches exactly once, so whitespace or context drift makes small models retry.
Here the caller names the symbol (`func`, `Class.method`, `Outer.Inner.method`) and gives its new full text:

    replace_symbol(text, "pkg/m.py", "Cart.total", "def total(self):\n    return 0\n") -> new text

Rules (pinned by the phase-2 fixture of 30 cases):
- the replaced span is whole lines: from the first decorator / `export` / modifier line of the definition to its
  last line (for a `const` arrow function, through its `;` when there is one);
- the replacement is dedented, then re-indented to the original definition's indentation;
- everything outside the span is byte-identical;
- a missing or ambiguous name is refused (SymbolError), never guessed; a Python result must still parse, and a
  JS/TS result must keep its braces balanced.

Python uses `ast` for exact spans. JS/TS use a scanner that first blanks strings, comments, template-literal text
and regex literals (keeping newlines and `${...}` code), so braces inside them never count.
"""

from __future__ import annotations

import ast
import re
import textwrap
from dataclasses import dataclass

PY_EXT = (".py", ".pyi")
JS_EXT = (".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".mts", ".cts")


class SymbolError(ValueError):
    pass


@dataclass(frozen=True)
class Span:
    qualname: str
    start: int      # 1-based first line
    end: int        # 1-based last line (inclusive)
    kind: str


# ------------------------------------------------------------------------------------------------ public API
def find_symbols(text: str, path: str) -> list[Span]:
    if path.endswith(PY_EXT):
        return _py_spans(text)
    if path.endswith(JS_EXT):
        return _js_spans(text)
    raise SymbolError(f"symbol patching supports Python and JS/TS files, not {path!r}")


def locate(text: str, path: str, symbol: str) -> Span:
    symbol = (symbol or "").strip()
    if not symbol:
        raise SymbolError("a symbol name is required, e.g. 'func' or 'Class.method'")
    hits = [s for s in find_symbols(text, path) if s.qualname == symbol]
    if not hits:
        near = sorted({s.qualname for s in find_symbols(text, path)
                       if s.qualname.split(".")[-1] == symbol.split(".")[-1]})
        hint = f"; did you mean {', '.join(near[:5])}?" if near else ""
        raise SymbolError(f"symbol {symbol!r} not found in {path}{hint}")
    if len(hits) > 1:
        lines = ", ".join(f"lines {h.start}-{h.end}" for h in hits)
        raise SymbolError(f"symbol {symbol!r} is ambiguous in {path} ({len(hits)} definitions: {lines}); "
                          "edit it with an exact search/replace instead")
    return hits[0]


def replace_symbol(text: str, path: str, symbol: str, replacement: str) -> str:
    span = locate(text, path, symbol)
    lines = text.splitlines(keepends=True)
    first = lines[span.start - 1]
    indent = first[:len(first) - len(first.lstrip(" \t"))]
    body = textwrap.dedent((replacement or "").expandtabs(4) if "\t" in (replacement or "") and " " in indent
                           else (replacement or "")).strip("\n")
    if not body.strip():
        raise SymbolError("the replacement is empty; to delete a symbol use an exact search/replace")
    new_lines = [(indent + ln if ln.strip() else "") + "\n" for ln in body.split("\n")]
    out = "".join(lines[:span.start - 1] + new_lines + lines[span.end:])
    if path.endswith(PY_EXT):
        try:
            ast.parse(out)
        except SyntaxError as exc:
            raise SymbolError(f"the result does not parse as Python (line {exc.lineno}: {exc.msg}); "
                              "nothing was changed") from None
    elif path.endswith(JS_EXT) and not _balanced(_mask(out)):
        raise SymbolError("the result has unbalanced brackets; nothing was changed")
    return out


# ------------------------------------------------------------------------------------------------ Python
def _py_spans(text: str) -> list[Span]:
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        raise SymbolError(f"the file does not parse as Python (line {exc.lineno}: {exc.msg})") from None
    out: list[Span] = []

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                q = f"{prefix}{child.name}"
                start = min([d.lineno for d in child.decorator_list] + [child.lineno])
                kind = "class" if isinstance(child, ast.ClassDef) else "function"
                out.append(Span(q, start, child.end_lineno or child.lineno, kind))
                walk(child, q + ".")
            elif not isinstance(child, (ast.Lambda,)):
                walk(child, prefix)       # defs inside if/try blocks keep their container's prefix
    walk(tree, "")
    return out


# ------------------------------------------------------------------------------------------------ JS / TS
_REGEX_PREV = set("(,=:[!&|?{};+-*%<>~^")
_REGEX_KW = {"return", "typeof", "case", "do", "else", "in", "of", "new", "delete", "void", "throw", "yield",
             "await", "instanceof"}


def _mask(text: str) -> str:
    """`text` with string, comment, template-text and regex contents replaced by spaces (newlines kept)."""
    out = list(text)
    n = len(text)
    i = 0
    stack: list[list] = []          # template-expression frames: [brace depth]

    def blank(a: int, b: int) -> None:
        for k in range(a, b):
            if out[k] != "\n":
                out[k] = " "

    def prev_sig(k: int) -> tuple[str, str]:
        j = k - 1
        while j >= 0 and out[j] in " \t\r\n":
            j -= 1
        if j < 0:
            return "", ""
        if out[j].isalnum() or out[j] in "_$":
            m = j
            while m >= 0 and (out[m].isalnum() or out[m] in "_$"):
                m -= 1
            return out[j], "".join(out[m + 1:j + 1])
        return out[j], ""

    def template(k: int) -> int:
        """Scan template text from k (just after a backtick or a closing `}` of ${...}); return index after it."""
        while k < n:
            c = text[k]
            if c == "\\":
                blank(k, min(n, k + 2)); k += 2; continue
            if c == "`":
                return k + 1
            if c == "$" and k + 1 < n and text[k + 1] == "{":
                blank(k, k + 2)
                stack.append([0])
                return -(k + 2)           # negative: resume code scanning inside ${ at this index
            blank(k, k + 1); k += 1
        return n

    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            j = text.find("\n", i)
            j = n if j < 0 else j
            blank(i, j); i = j; continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            blank(i, j); i = j; continue
        if c in "'\"":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            blank(i + 1, min(j, n)); i = min(j + 1, n); continue
        if c == "`":
            r = template(i + 1)
            if r < 0:
                i = -r; continue
            i = r; continue
        if c == "/":
            ch, word = prev_sig(i)
            if ch == "" or ch in _REGEX_PREV or word in _REGEX_KW:
                j, in_cls = i + 1, False
                while j < n and text[j] != "\n":
                    if text[j] == "\\":
                        j += 2; continue
                    if text[j] == "[":
                        in_cls = True
                    elif text[j] == "]":
                        in_cls = False
                    elif text[j] == "/" and not in_cls:
                        break
                    j += 1
                blank(i + 1, min(j, n)); i = min(j + 1, n); continue
        if stack:
            if c == "{":
                stack[-1][0] += 1
            elif c == "}":
                if stack[-1][0] == 0:
                    stack.pop()
                    blank(i, i + 1)
                    r = template(i + 1)
                    if r < 0:
                        i = -r; continue
                    i = r; continue
                stack[-1][0] -= 1
        i += 1
    return "".join(out)


def _balanced(masked: str) -> bool:
    pairs, st = {")": "(", "]": "[", "}": "{"}, []
    for c in masked:
        if c in "([{":
            st.append(c)
        elif c in ")]}":
            if not st or st.pop() != pairs[c]:
                return False
    return not st


def _match(masked: str, at: int) -> int:
    """Index of the bracket closing the one at `at`."""
    open_c = masked[at]
    close_c = {"(": ")", "[": "]", "{": "}"}[open_c]
    depth = 0
    for k in range(at, len(masked)):
        if masked[k] == open_c:
            depth += 1
        elif masked[k] == close_c:
            depth -= 1
            if depth == 0:
                return k
    raise SymbolError("unbalanced brackets in the file")


def _skip_ws(s: str, k: int) -> int:
    while k < len(s) and s[k] in " \t\r\n":
        k += 1
    return k


def _body_brace(m: str, k: int) -> int:
    """From just after a parameter list's `)`: skip a return type (object types too) and find the body `{`."""
    k = _skip_ws(m, k)
    if k < len(m) and m[k] == ":":
        k = _skip_ws(m, k + 1)
        if k < len(m) and m[k] == "{":
            k = _match(m, k) + 1
    depth = 0
    while k < len(m):
        c = m[k]
        if c in "(<[":
            depth += 1
        elif c in ")>]":
            depth -= 1
        elif c == "{" and depth <= 0:
            return k
        elif c in ";" and depth <= 0:
            break
        k += 1
    raise SymbolError("could not find the body of the definition")


_MODS = r"(?:(?:export|default|declare|abstract|public|private|protected|static|readonly|override|async|get|set)\s+)*"
_TOP_FN = re.compile(r"(?m)^([ \t]*)" + _MODS + r"function\s*\*?\s*([A-Za-z_$][\w$]*)\s*(?:<[^>{}]*>)?\s*\(")
_TOP_BLOCK = re.compile(r"(?m)^([ \t]*)" + _MODS + r"(class|interface|enum)\s+([A-Za-z_$][\w$]*)[^{;]*\{")
_TOP_CONST = re.compile(r"(?m)^([ \t]*)" + _MODS + r"(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=")
_METHOD = re.compile(r"(?m)^([ \t]*)" + _MODS + r"\*?\s*([A-Za-z_$#][\w$]*)\s*(?:<[^>{}]*>)?\s*\(")
_NOT_METHODS = {"if", "for", "while", "switch", "catch", "return", "function", "with", "super"}


def _line_of(text: str, idx: int) -> int:
    return text.count("\n", 0, idx) + 1


def _const_end(m: str, k: int) -> int:
    """End index (inclusive) of a `const x = ...` statement whose `=` is at k-1."""
    depth, seen = 0, False
    last = k
    while k < len(m):
        c = m[k]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == ";" and depth == 0:
            return k
        elif c == "\n" and depth == 0 and seen:
            tail = m[last:k].rstrip()
            if not tail.endswith(("=>", "=", ",", "+", "-", "*", "/", "?", ":", "&&", "||", "(")):
                nxt = _skip_ws(m, k)
                if nxt >= len(m) or m[nxt] not in ".?:)]}":
                    return k - 1
        if not c.isspace():
            seen = True
            last = k
        k += 1
    return len(m) - 1


def _js_spans(text: str) -> list[Span]:
    m = _mask(text)
    if not _balanced(m):
        raise SymbolError("the file's brackets do not balance, so its symbols cannot be located safely")
    depth_at = []
    d = 0
    for c in m:
        depth_at.append(d)
        if c == "{":
            d += 1
        elif c == "}":
            d -= 1
    spans: list[Span] = []

    def at_depth(idx: int, want: int) -> bool:
        return depth_at[idx] == want

    for mo in _TOP_FN.finditer(m):
        if not at_depth(mo.start(2), 0):
            continue
        close = _match(m, mo.end() - 1)
        body = _body_brace(m, close + 1)
        end = _match(m, body)
        spans.append(Span(mo.group(2), _line_of(m, mo.start()) + (1 if m[mo.start()] == "\n" else 0),
                          _line_of(m, end), "function"))
    classes = []
    for mo in _TOP_BLOCK.finditer(m):
        if not at_depth(mo.start(3), 0):
            continue
        open_b = mo.end() - 1
        end = _match(m, open_b)
        spans.append(Span(mo.group(3), _line_of(m, mo.start(1)) + (1 if m[mo.start()] == "\n" else 0),
                          _line_of(m, end), mo.group(2)))
        if mo.group(2) == "class":
            classes.append((mo.group(3), open_b, end))
    for mo in _TOP_CONST.finditer(m):
        if not at_depth(mo.start(2), 0):
            continue
        end = _const_end(m, mo.end())
        spans.append(Span(mo.group(2), _line_of(m, mo.start(1)) + (1 if m[mo.start()] == "\n" else 0),
                          _line_of(m, end), "const"))
    for cname, open_b, close_b in classes:
        inner = depth_at[open_b] + 1
        for mo in _METHOD.finditer(m, open_b + 1, close_b):
            name = mo.group(2)
            if name in _NOT_METHODS or not at_depth(mo.start(2), inner):
                continue
            pclose = _match(m, mo.end() - 1)
            try:
                body = _body_brace(m, pclose + 1)
            except SymbolError:
                continue                      # an abstract / overload signature without a body
            if body > close_b:
                continue
            end = _match(m, body)
            spans.append(Span(f"{cname}.{name}", _line_of(m, mo.start(1)) + (1 if m[mo.start()] == "\n" else 0),
                              _line_of(m, end), "method"))
    return spans
