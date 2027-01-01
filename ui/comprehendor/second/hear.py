"""Turns sound into words, on this computer. second.py runs it with the network cut off.
In: 4-byte length, then 16 kHz 16-bit sound. Out: one line of JSON each. Keeps nothing."""
import json, re, struct, sys
import numpy as np
from pywhispercpp.model import Model

ear = Model(sys.argv[1], n_threads=8, print_progress=False, print_realtime=False, redirect_whispercpp_logs_to=None)
print(json.dumps({"ready": True}), flush=True)
while len(head := sys.stdin.buffer.read(4)) == 4:
    raw = sys.stdin.buffer.read(struct.unpack("<I", head)[0])
    try:
        parts = ear.transcribe(np.frombuffer(raw, "<i2").astype("f4") / 32768, initial_prompt="Talking with kgirl, the Nexus and Porter.")
        words = re.sub(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*", "", " ".join(p.text.strip() for p in parts)).strip()
    except Exception as e:
        print(json.dumps({"trouble": str(e)[:200]}), flush=True); continue
    print(json.dumps({"words": words if re.search(r"\w", words) else ""}), flush=True)
