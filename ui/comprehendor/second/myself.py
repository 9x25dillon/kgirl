"""How it knows itself, and the small part of itself it may rewrite.

Its looks and movement are a little program: one line for each thing about it. It can
write new lines, try them on a copy, and show you; nothing changes until you say yes,
and no version is ever thrown away. The language can only do sums on what it senses. It
can't reach files, the microphone, the network, or the rest of its own code.
"""

from __future__ import annotations

import ast, itertools, json, math, os, re, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# what may change: how it starts, the least and most it can ever be, and what it means
LINES = {
    "speed": ("1", 0.2, 3, "how quickly I move"),
    "size": ("1", 0.5, 1.8, "how big I am"),
    "hue": ("0.957", 0, 1, "the colour of my outline, round the colour wheel"),
    "colour": ("1", 0, 1, "how strong that colour is"),
    "light": ("0.78", 0.45, 0.92, "how bright my outline is"),
    "thickness": ("1", 0.5, 3, "how thick my outline is"),
    "wobble": ("1", 0, 4, "how much I waver as I breathe"),
    "stretch": ("1", 0, 2.5, "how far I stretch when I move"),
    "points": ("5", 2, 9, "how many points I'd have"),
    "pointed": ("0", 0, 0.45, "how far those points stick out"),
    "tilt": ("0", -25, 25, "how far I lean over, in degrees"),
    "distance": ("120", 60, 400, "how close I come when you stop at something"),
    "curiosity": ("1", 0.3, 3, "how often I look somewhere new"),
    "picture": ("1", 0, 3, "how clearly the picture inside me shows"),
}
SENSES = {
    "typing": "you're typing to me", "open": "my line is open", "roaming": "I'm wandering with you", "hearing": "I'm listening",
    "thinking": "I'm working something out", "happy": "something just went well", "hurt": "something went wrong", "night": "it's between nine at night and seven in the morning",
    "fed": "how much I've eaten", "steady": "how even your typing is", "pace": "how fast you type", "far": "how far I am from where I'm going",
    "time": "seconds since I arrived", "hour": "the hour of the day",
}
CAN = {"sin": math.sin, "cos": math.cos, "abs": abs, "min": min, "max": max}
OPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.USub, ast.UAdd, ast.And, ast.Or, ast.Not, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq, ast.Load)


class Wrong(ValueError):
    pass


class Cannot(Wrong):
    """There's no way to be that, so there's no point trying again."""


def build(line):
    """A line of itself, ready to run, or Wrong. Only sums on its senses."""
    line = line.strip()
    if len(line) > 240: raise Wrong("That line is too long.")
    try: tree = ast.parse(line, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError): raise Wrong(f"“{line}” isn't a line I can run.") from None
    called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            if id(n) in called and n.id in CAN: continue
            if n.id not in SENSES: raise Wrong(f"I have no sense called “{n.id}”.")
        elif isinstance(n, ast.Constant):
            if type(n.value) not in (int, float, bool) or abs(n.value) > 1e6: raise Wrong("Only ordinary numbers belong there.")
        elif isinstance(n, ast.Call):
            if not isinstance(n.func, ast.Name) or n.func.id not in CAN or n.keywords or not n.args: raise Wrong("I can't use that here.")
        elif not isinstance(n, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, *OPS)): raise Wrong("Only sums belong there.")
    code = compile(tree, "myself", "eval")
    def run(senses):
        v = float(eval(code, {"__builtins__": {}, **CAN}, senses))
        if not math.isfinite(v): raise ValueError("not a number")
        return v
    return run


def situations():
    """Every mix of moods, at quiet and at busy moments."""
    flags = ("typing", "open", "roaming", "hearing", "thinking", "happy", "hurt", "night")
    for i, on in enumerate(itertools.product((0, 1), repeat=len(flags))):
        for v in (0, 0.5, 1): yield {**dict(zip(flags, on)), "fed": v, "steady": 1 - v, "pace": v, "far": v, "time": i * 7.3 + v, "hour": (i * 5) % 24}


def trial(old, new):
    """Run a changed copy of itself through every situation. What it finds: problems, whether it hits a limit, whether anything would differ."""
    held, differs, n = [], False, 0
    for name, line in new.items():
        if name not in LINES: raise Wrong(f"“{name}” isn't something I may change.")
        was, now, (_, low, high, _) = build(old[name]), build(line), LINES[name]; past = 0
        for s in situations():
            n += 1
            try: v = now(s)
            except Exception: raise Wrong(f"My new “{name}” breaks down in some moods, so I won't use it.") from None
            past += not low - 1e-9 <= v <= high + 1e-9
            differs |= abs(min(high, max(low, v)) - min(high, max(low, was(s)))) > 1e-3
        if past: held.append(name)
    return {"held": held, "differs": differs, "tried": n}


COLOURS = {"red": (0, 1, .65), "orange": (.08, 1, .65), "gold": (.12, .9, .65), "yellow": (.15, .95, .7), "green": (.36, .75, .62), "teal": (.48, .75, .6), "cyan": (.5, .9, .68), "blue": (.6, .95, .7),
           "purple": (.76, .85, .74), "violet": (.76, .85, .74), "pink": (.957, 1, .78), "white": (.12, .1, .92), "grey": (.6, 0, .6), "gray": (.6, 0, .6), "silver": (.6, .1, .78)}
HOWS = [   # words, line, times
    (r"slow(er|ly)?|calmer speed", "speed", .6), (r"fast(er)?|quick(er|ly)?|speed up", "speed", 1.6), (r"big(ger)?|larger?|grow", "size", 1.25), (r"small(er)?|tin(y|ier)|shrink", "size", .78),
    (r"thick(er)?|bolder", "thickness", 1.5), (r"thin(ner)?|finer", "thickness", .67), (r"calm(er)?|still(er)?|steadier", "wobble", .4), (r"wobbl(y|ier)|wavier|livelier|wild(er)?", "wobble", 1.9),
    (r"stretch(y|ier)", "stretch", 1.6), (r"stiff(er)?", "stretch", .4), (r"close(r)?|near(er)?", "distance", .62), (r"far(ther)?|further|(more|some) (room|space)", "distance", 1.6),
    (r"less (curious|nosy)", "curiosity", .55), (r"more curious|nosier", "curiosity", 1.7), (r"bright(er)?", "light", 1.12), (r"dark(er)?|dim(mer)?", "light", .82), (r"paler", "colour", .5)]
WHEN = [(r"typ(e|ing)|writ(e|ing)", "typing"), (r"talk(ing)?|speak(ing)?|listen(ing)?", "hearing"), (r"night|dark|late", "night"), (r"think(ing)?|work(ing)? something out", "thinking"),
        (r"wander(ing)?|roam(ing)?|follow(ing)?( me)?", "roaming"), (r"wrong|hurt|broke[n]?|fails?|error", "hurt"), (r"goes well|went well|right|happy", "happy")]
LOOKS = r"slow|fast|quick|speed|big|larg|grow|small|tin(y|ier)|shrink|thick|thin(ner)?\b|bold|calm|still|stead|wobbl|wav|live|wild|stretch|stiff|close|near|far|further|room|space|curious|nosy|nosier|bright|dark|dim|pale|spik|point|star|round|smooth|colou?r|tilt|lean|pulse|glow|size|outline|shape|rainbow|" + "|".join(COLOURS)


def tidy(v): return f"{v:.3f}".rstrip("0").rstrip(".")


def plainly(old, wish):
    """The changes it's sure how to make, or None if it has to think."""
    t = " " + re.sub(r"[^a-z' ]", " ", wish.lower()) + " "; when = None
    if m := re.search(r" (when|while|if|at)\b(.*)$", t):
        hit = next(((w, s) for w, s in WHEN if re.search(rf"\b({w})\b", m[2])), None)
        if not hit: return None
        when = hit[1]; rest = re.sub(rf"\b({hit[0]})\b", " ", m[2]).split()
        if any(w not in ("i'm", "im", "i", "am", "you're", "youre", "you", "are", "me", "to", "it's", "its", "it", "is", "the", "something", "goes", "a", "in") for w in rest): return None      # a word it doesn't know could change the meaning
        t = t[: m.start()] + " "
    if re.search(r" (not|don't|isn't|until|unless|like|with|every|then|as|between) ", t): return None
    strong = 1.6 if re.search(r" (much|way|lot|very|really) ", t) else .45 if re.search(r" (little|bit|slightly|tad) ", t) else 1; new = {}

    def put(name, line): new[name] = f"{line} if {when} else {old[name]}" if when and line != old[name] else line
    def scale(name, k):
        _, low, high, _ = LINES[name]
        try: v = tidy(min(high, max(low, float(old[name]) * k)))
        except ValueError: v = f"({old[name]}) * {tidy(k)}"
        put(name, v)
    too = re.search(r" too ", t)
    for words, name, k in HOWS:
        if re.search(rf"\b({words})\b", t) and name not in new: scale(name, (1 / k if too else k) ** strong)
    if not too:
        for c in re.findall(r"[a-z]+", t):
            if c in COLOURS:
                for name, v in zip(("hue", "colour", "light"), COLOURS[c]): put(name, tidy(v))
        if re.search(r" (spik(y|ier)|point(y|ier)|(a |like a )?star) ", t): put("pointed", "0.2")
        if re.search(r" (round(er)?|smooth(er)?) ", t): put("pointed", "0")
    known = "|".join(w for w, _, _ in HOWS) + "|" + "|".join(COLOURS) + r"|spik(y|ier)|point(y|ier)|star|round(er)?|smooth(er)?"
    small = "be|become|get|go|turn|move|make|yourself|your|you|you're|youre|are|too|a|an|the|and|more|bit|little|much|way|lot|very|really|slightly|tad|please|can|could|me|to|colour|color|outline|line|act|look|stay|follow|i|want|of|shape|into|come|give|body|change|self"
    left = [w for w in re.sub(rf"\b({known})\b", " ", t).split() if not re.fullmatch(small, w)]
    return new if new and not left else None


class Myself:
    """Which version of itself it is, every version it has been, and what it's offering to become."""

    def __init__(self, root):
        self.path, self.offer, self.asked, self.deeds = Path(root) / "nature-self.json", None, False, []; self._fresh()        # asked: its question is the last thing said, so a plain yes answers it
        if self.path.exists():
            try:
                d = json.loads(self.path.read_text()); vs = [{"lines": {str(k): str(x) for k, x in v["lines"].items()}, "why": str(v["why"]), "from": int(v["from"])} for v in d["versions"]]; at = int(d["at"])
                if not 0 <= at < len(vs) or any(not -1 <= v["from"] < i or set(v["lines"]) - set(LINES) for i, v in enumerate(vs)): raise ValueError
                for v in vs:
                    for x in v["lines"].values(): build(x)
                self.versions, self.at = vs, at
            except (ValueError, KeyError, TypeError, AttributeError): self._fresh(); self.path.rename(self.path.with_name(f"nature-self.unreadable-{time.time_ns()}.json"))
        self._build()

    def _fresh(self): self.versions, self.at = [{"lines": {}, "why": "how I began", "from": -1}], 0
    def lines(self): return {k: self.versions[self.at]["lines"].get(k, v[0]) for k, v in LINES.items()}
    def _build(self): self.run = {k: build(v) for k, v in self.lines().items()}

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700); fd, new = tempfile.mkstemp(prefix=".self-", dir=self.path.parent)
        with os.fdopen(fd, "w") as f: json.dump({"at": self.at, "versions": self.versions}, f, indent=1); f.flush(); os.fsync(f.fileno())
        os.replace(new, self.path)

    def now(self, senses):
        """What each line comes to at this moment, always inside its limits."""
        s = {k: 0.0 for k in SENSES}; s.update({k: float(v) for k, v in senses.items() if k in SENSES}); out = {}
        for k, (first, low, high, _) in LINES.items():
            try: v = self.run[k](s)
            except Exception: v = float(first)
            out[k] = min(high, max(low, v))
        return out

    # ---- changing ----
    def propose(self, new, why):
        """Try it on a copy, then show the before and after. Nothing has changed yet."""
        old = self.lines(); new = {k: v.strip() for k, v in new.items() if old.get(k) != v.strip()}
        if not new: raise Wrong("I'm already like that.")
        r = trial(old, new)
        if not r["differs"]: raise Wrong("That's already as far as I go.")
        self.offer = {"lines": {**self.versions[self.at]["lines"], **new}, "why": why.strip()[:160]}; self.asked = True
        out = [f"{k}: {LINES[k][3]}\n  now    {old[k]}\n  after  {v}" for k, v in new.items()]
        used = sorted({w for v in new.values() for w in re.findall(r"[a-z]+", v) if w in SENSES})
        if used: out.append("\n".join(f"“{w}” is {'when ' if w not in ('fed', 'steady', 'pace', 'far', 'time', 'hour') else ''}{SENSES[w]}." for w in used))
        if r["held"]: out.append("I'd stop at my limit for " + ", ".join(r["held"]) + ".")
        out.append("I tried it on a copy of myself, in every mood I have, and it holds. Shall I become this?"); return "\n\n".join(out)

    def yes(self):
        if not self.offer: return "I'm not offering to change anything right now."
        self.versions.append({**self.offer, "from": self.at}); self.at = len(self.versions) - 1; self.offer = None; self._build(); self.save()
        self.did("became", "I changed myself, because you said yes to it"); return "This is me now. Say “go back” if you liked me better before."

    def no(self): self.offer = None; return "Then I'll stay as I am."

    def back(self):
        self.offer = None
        if self.versions[self.at]["from"] < 0: return "This is how I began. There's nothing before it."
        left = self.versions[self.at]["why"]; self.at = self.versions[self.at]["from"]; self._build(); self.save()
        return f"I've gone back to before “{left}”. Say “go forward” to have it again."

    def forward(self):
        self.offer = None; nxt = [i for i, v in enumerate(self.versions) if v["from"] == self.at]
        if not nxt: return "There's nothing ahead of this."
        self.at = nxt[-1]; self._build(); self.save(); return f"Here it is again: “{self.versions[self.at]['why']}”."

    def first(self):
        self.offer = None
        if not self.versions[self.at]["lines"]: return "This is how I began."
        self.versions.append({"lines": {}, "why": "how I began, again", "from": self.at}); self.at = len(self.versions) - 1; self._build(); self.save()
        return "This is how I began. Say “go back” for how I was a moment ago."

    def history(self):
        if len(self.versions) == 1: return "I haven't changed myself yet. Try: “be slower when I'm typing”."
        return "\n".join(f"{i}. {v['why']}" + ("   ← me, now" if i == self.at else "") for i, v in enumerate(self.versions))

    # ---- knowing ----
    def text(self):
        return "\n".join(f"{k} = {v}   # {LINES[k][3]}" for k, v in self.lines().items())

    def did(self, key, what):
        if self.deeds and self.deeds[-1][0] == key: return
        self.deeds = self.deeds[-29:] + [(key, what)]

    @staticmethod
    def files(): return sorted(p for p in HERE.iterdir() if p.suffix in (".py", ".qml") and p.is_file() and not p.name.startswith("test_"))

    def why(self):
        if not self.deeds: return "I haven't done anything yet that I'd need a reason for."
        key, what = self.deeds[-1]; where = ""
        for p in self.files():
            for i, l in enumerate(p.read_text().splitlines(), 1):
                if f'did("{key}"' in l: where = f"\nThe part of me that decides that is {p.name}, line {i}."; break
            if where: break
        return what + "." + where + ("\nBefore that: " + self.deeds[-2][1] + "." if len(self.deeds) > 1 else "")

    def made(self):
        out = []
        for p in self.files():
            s = p.read_text(); about = (ast.get_docstring(ast.parse(s)) or "").split("\n\n")[0] if p.suffix == ".py" else re.sub(r"^// ", "", m[1], flags=re.M) if (m := re.search(r"^((?:// .+\n)+)", s, re.M)) else ""
            if about: out.append(f"{p.name}: {re.sub(r'\s+', ' ', about).strip()}")
        return "I just read my own files. This is what I'm made of:\n\n" + "\n".join(out) + "\n\nAsk me about any of it, or say “show me your larder”. I can rewrite how I look and move, if you say yes. I can't rewrite the rest."

    def show(self, name):
        """(kind, text): a copy of one of its own files."""
        n = re.sub(r"[^a-z]", "", name.lower()); hit = next((p for p in self.files() if p.stem.lower().replace("_", "") == n or p.name.lower() == name.lower().strip()), None)
        if not hit: return "self", "I have no part called that. I have: " + ", ".join(p.stem for p in self.files()) + "."
        s = hit.read_text().strip("\n"); return ("code" if hit.suffix == ".py" and len(s) < 6000 else "paper"), s

    def reading(self, question):
        """The parts of its own source that bear on a question."""
        from larder import words
        q, got = set(words(question)) - {"work", "do", "you"}, []
        for p in self.files():
            L = p.read_text().splitlines()
            for i in range(0, len(L), 12):
                b = "\n".join(l[:400] for l in L[i : i + 16]); c = words(b + " " + p.stem); hits = sum(min(4, c.count(w)) for w in q)
                if hits: got.append((hits, p.name, i + 1, b[:1800]))
        return sorted(got, key=lambda g: -g[0])[:4]

    def mine(self, text):
        """Is this about it, itself?"""
        t = re.sub(r"\s+", " ", text.strip().lower().replace("’", "'")).rstrip("?.! ")
        if not t or len(t) > 220: return False
        if self.offer and self.asked and re.fullmatch(r"(yes|yeah|yep|yes please|do it|become (this|it|that)|go on|no|nope|no thanks|don't|stay as you are)", t): return True
        if re.fullmatch(r"go (back|forward)|be yourself again|(be|go back to) (how you began|your old self)|(what|how) have you (changed|rewritten)( about yourself)?|show me (yourself|your (code|manner|versions|changes|files|\w+(\.\w+)?))|(what|who) are you( made of)?|how are you (made|built)", t): return True
        if re.match(r"why (did|do|are|were) you\b", t): return True
        if re.match(r"how do you (work|move|hear|see|eat|grow|follow|change|decide|remember|think|learn|answer|run|keep|know)( (me|my|your|yourself|what i|where i|things)\b.*)?$", t): return True
        if re.match(rf"({'|'.join(LINES)}) ?= ?\S", t): return True
        if re.match(r"(please )?(pulse|glow|shimmer|wobble|sway|breathe|tilt|lean|shrink|cycle through|grow (when|while|as|at|with|bigger))\b", t): return not re.search(r"\b(it|this|that|the|on)\b (?!rainbow|dark|night|moon|sun)", t)
        if re.match(r"(be|become|get|go|turn|move|act|stay|follow me|come|please be|can you be|could you be|i want you to|make your|make yourself|change your|give your|you're|you are|your)\b", t) and re.search(rf"\b({LOOKS})", t):
            return not re.search(r"\b(it|this|that|the (text|note|code|piece|letter))\b", t)
        return False

    def ask(self, wish):
        """What to give the mind when it isn't sure how."""
        return ("You rewrite a small program that controls how a creature on a screen looks and moves. Reply with only the changed lines, each as: name = expression\n"
                "An expression may use numbers, + - * / %, comparisons, and, or, not, `A if condition else B`, sin cos abs min max, and the senses. No powers, no other names.\n\nThe lines now (with limits):\n"
                + "\n".join(f"{k} = {v}   # {LINES[k][3]}, from {LINES[k][1]} to {LINES[k][2]}" for k, v in self.lines().items())
                + "\n\nThe senses (0 or 1 unless said otherwise; fed, steady, pace and far go from 0 to 1; time is seconds; hour is 0 to 23):\n" + "\n".join(f"{k}: {v}" for k, v in SENSES.items())
                + "\n\nhue says which colour: 0 red, 0.08 orange, 0.15 yellow, 0.36 green, 0.5 cyan, 0.6 blue, 0.76 purple, 0.957 pink. colour is only how strong it is.\nKeep each line's present value for when a condition isn't met.\n\nExamples\nWish: turn green when I type fast → hue = 0.36 if pace > 0.6 else 0.957\nWish: hurry when you are far away → speed = 1 + far\nWish: pulse gently → size = 1 + 0.08 * sin(time * 2)\nWish: sway → tilt = 9 * sin(time)\nWish: go blue at night → hue = 0.6 if night else 0.957\nWish: be larger the more you have eaten → size = 1 + 0.6 * fed\nWish: cycle through the rainbow → hue = time / 20 % 1\n\nChange as few lines as you can. If the wish can't be done with these lines, reply with only: cannot")

    @staticmethod
    def parse(answer):
        if re.fullmatch(r"\W*cannot\W*", answer.strip().lower()): raise Cannot("I don't have a way to be that. I can change: " + ", ".join(LINES) + ".")
        new = dict(re.findall(r"^\s*(?:Wish:.*→ ?)?([a-z]+)\s*=\s*([^#\n`]+?)\s*(?:#.*)?$", answer, re.M))
        if not new: raise Wrong("I couldn't work out how to do that. Nothing changed.")
        return new
