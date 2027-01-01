"""What it has eaten: only text you fed it on purpose, kept on this computer, to answer from later."""
import json, math, os, re, tempfile, time
from collections import Counter
from pathlib import Path

SECRET = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY|\b(?:sk|rk|pk)[-_](?:live|test|ant|proj)?[-_]?[A-Za-z0-9_-]{16,}|\bwhsec_\w{16,}|\bgh[pousr]_\w{20,}|\bgithub_pat_\w{20,}|\bglpat-[A-Za-z0-9_-]{20,}|\bhf_[A-Za-z0-9]{20,}|\bAKIA[0-9A-Z]{16}|\bAIza[\w-]{30,}|\bxox[abprs]-[\w-]{10,}|https://hooks\.slack\.com/services/[A-Za-z0-9_/-]{10,}|\beyJ[\w-]{15,}\.[\w-]{15,}\.|(?i:\bauthorization\s*:\s*(?:bearer|basic)\s+[^\s\"']{8,})|\b[a-z][a-z0-9+.-]*://[^\s:/@]+:[^\s/@]+@[^\s]+|(?i:(?:^|[^a-z0-9])(?:[a-z0-9_]*_)?(?:password|passwd|secret|api[_-]?key|token)\b\s*[:=]\s*[\"']?[^\s\"']{8,})")
DULL = set("the a an and or but of to in on at for with is are was were be been it its this that these those i you he she they we me my your our their what which who how why when where do does did can could would will should have has had not no so if as by from about into than then there here just tell know".split())


def words(s): return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in re.findall(r"[a-z0-9_']+", s.lower()) if w not in DULL and len(w) > 1]


def bites(text, size=700):
    """Pieces small enough to hold at once, broken between paragraphs, lines or sentences."""
    out, cur = [], ""
    for part in re.split(r"(?<=\n)\n+|(?<=\n)|(?<=[.!?]) ", text):
        while len(part) > size:
            if cur.strip(): out.append(cur); cur = ""
            out.append(part[:size]); part = part[size:]
        if len(cur) + len(part) > size: out.append(cur.strip()); cur = ""
        cur += part if part.endswith("\n") else part + " "
    return [b for b in [*(o.strip() for o in out), cur.strip()] if b]


class Larder:
    def __init__(self, root):
        self.path, self.meals, self.gone, self.fed = Path(root) / "nature-larder.json", [], [], 0
        if self.path.exists():
            try: d = json.loads(self.path.read_text()); self.meals, self.gone, self.fed = [{"name": str(m["name"]), "text": str(m["text"])} for m in d["meals"]], [dict(m) for m in d["gone"]], max(0, int(d["fed"]))
            except (ValueError, KeyError, TypeError): self.meals, self.gone, self.fed = [], [], 0; self.path.rename(self.path.with_name(f"nature-larder.unreadable-{time.time_ns()}.json"))

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700); fd, new = tempfile.mkstemp(prefix=".larder-", dir=self.path.parent)
        with os.fdopen(fd, "w") as f: json.dump({"fed": self.fed, "meals": self.meals, "gone": self.gone}, f); f.flush(); os.fsync(f.fileno())
        os.replace(new, self.path)

    def taste(self, n): self.fed += max(0, int(n)); self.save()          # it grows a little from everything you say; only the amount is kept

    def eat(self, text):
        """(kept?, what to say)"""
        t = text.strip()
        if not t: return False, "There's nothing there to eat."
        if SECRET.search(t): return False, "That looks like it has a password or a key in it, so I won't swallow it."
        if any(m["text"] == t for m in self.meals): return False, "I've already eaten that one."
        name = re.sub(r"\s+", " ", t.split("\n")[0])[:48]; self.meals.append({"name": name, "text": t}); self.fed += len(t); self.save()
        return True, "Eaten. Ask me about it any time."

    def size(self): return round(1 - math.exp(-.8 * math.sqrt(self.fed / 9000)), 4)          # the first mouthfuls show; it never quite finishes

    def find(self, question, most=3):
        """The bites that bear on a question, best first: [(name, text)]. Empty if nothing really does."""
        q = set(words(question)); all_ = [(m["name"], b, Counter(words(b))) for m in self.meals for b in bites(m["text"])]
        if not q or not all_: return []
        rare = {w: math.log(1 + len(all_) / (1 + sum(w in c for _, _, c in all_))) + .3 for w in q}; total = sum(rare.values()); got = []
        for n, b, c in all_:
            hit = [w for w in q if w in c]; share = sum(rare[w] for w in hit) / total
            if share >= .34 and (len(hit) >= 2 or len(q) <= 2): got.append((share + .02 * sum(min(3, c[w]) for w in hit), n, b))
        return [(n, b) for _, n, b in sorted(got, key=lambda x: -x[0])[:most]]

    def command(self, text):
        t = text.strip().lower().rstrip("?.!")
        if re.fullmatch(r"what (have|did) you (eaten|eat)|what('s| is) in your (belly|stomach)|what do you know from me", t):
            return "\n".join(f"{i}. {m['name']}" for i, m in enumerate(self.meals, 1)) or "Nothing yet. Drop a piece of paper on me, or touch “feed it”."
        if m := re.fullmatch(r"spit out (\d+)", t):
            i = int(m[1]) - 1
            if not 0 <= i < len(self.meals): return "There's nothing with that number."
            self.gone.append(self.meals.pop(i)); self.save(); return f"Out it comes: {self.gone[-1]['name']}\nSay “swallow it again” if you didn't mean that."
        if t == "swallow it again":
            if not self.gone: return "There's nothing to swallow again."
            self.meals.append(self.gone.pop()); self.save(); return f"Back in: {self.meals[-1]['name']}"
        return None
