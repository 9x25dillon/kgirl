"""Find out which parts of a model matter, and make a copy with the least needed ones switched off.

    PYTHONPATH=src ~/Qwen4/.venv_qlora/bin/python scripts/dual/ablate_expert.py --base-dir MODEL --out DIR
    ... --drop 4        also write DIR/model, a copy with the 4 least needed parts zeroed
    ... --data FILE     measure on your own {system, prompt, completion} rows instead of fresh practice tasks

Each layer has two parts: attention and the feed-forward block. Each is zeroed in memory on its own, the loss on
held-out answers is measured, and it is put back. The model given is only read, and its hash is checked at the end.
The copy can then be trained with train_expert.py --base-dir DIR/model. DIR/receipt.json records all of it.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from train_expert import sha256_file


def main() -> int:
    ap = argparse.ArgumentParser(prog="ablate-expert", description=__doc__.splitlines()[0])
    ap.add_argument("--base-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--rows", type=int, default=48)
    ap.add_argument("--drop", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed-float", type=float, default=0.7321)
    args = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.data:
        rows = [json.loads(x) for x in args.data.read_text().splitlines()][:args.rows]
    else:
        from kgirl.dual import practice
        rows = [r.jsonl() for r in practice.generate(args.rows, args.seed_float)]
    weights = sorted(args.base_dir.glob("*.safetensors"))
    before = {p.name: sha256_file(p) for p in weights}
    tok = AutoTokenizer.from_pretrained(str(args.base_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(args.base_dir), local_files_only=True, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa", use_kernels=False).to(args.device).eval()
    ready = []
    for r in rows:
        ask = tok.apply_chat_template([{"role": "system", "content": r.get("system") or ""}, {"role": "user", "content": r["prompt"]}],
                                      tokenize=False, add_generation_prompt=True)
        p = tok(ask, add_special_tokens=False)["input_ids"]
        c = tok(r["completion"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
        if len(p) + len(c) <= 1024:
            ready.append((torch.tensor([p + c], device=args.device), len(p)))

    @torch.no_grad()
    def loss() -> float:
        total, words = 0.0, 0
        for ids, asked in ready:
            hidden = model.model(input_ids=ids).last_hidden_state[0, asked - 1:-1]
            want = ids[0, asked:]
            total += torch.nn.functional.cross_entropy(model.lm_head(hidden).float(), want, reduction="sum").item()
            words += len(want)
        return total / words

    parts = {f"layer {i} {kind}": getattr(getattr(layer, holder), out).weight
             for i, layer in enumerate(model.model.layers)
             for kind, holder, out in (("attention", "self_attn", "o_proj"), ("feed-forward", "mlp", "down_proj"))}
    began, whole, cost = time.monotonic(), loss(), {}
    with torch.no_grad():
        for name, w in parts.items():
            kept = w.detach().clone()
            w.zero_()
            cost[name] = loss() - whole
            w.copy_(kept)
        if abs(loss() - whole) > 1e-6:
            raise SystemExit("putting the parts back didn't restore the model")
        ranked = sorted(cost, key=cost.get)
        receipt = {"model": str(args.base_dir), "hashes": before, "rows": len(ready), "data": str(args.data or f"practice, seed {args.seed_float}"),
                   "loss": whole, "cost_of_removing": {n: round(cost[n], 4) for n in ranked}, "seconds": round(time.monotonic() - began)}
        args.out.mkdir(parents=True, exist_ok=True)
        if args.drop:
            for name in ranked[:args.drop]:
                parts[name].zero_()
            receipt |= {"dropped": ranked[:args.drop], "loss_after_dropping": loss(), "copy": str(args.out / "model")}
            model.save_pretrained(str(args.out / "model"))
            tok.save_pretrained(str(args.out / "model"))
    if {p.name: sha256_file(p) for p in weights} != before:
        raise SystemExit("the original weights changed")
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k not in ("hashes", "cost_of_removing")}, indent=2))
    print("least needed:", ", ".join(f"{n} ({cost[n]:+.3f})" for n in ranked[:6]))
    print("most needed: ", ", ".join(f"{n} ({cost[n]:+.3f})" for n in ranked[:-7:-1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
