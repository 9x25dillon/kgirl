"""Nightly LoRA trainer for the 1.5B coding expert. Runs in the qlora venv; called by kgirl.dual.expert.

Rows are {system, prompt, completion} and are rendered with the model's own chat template, which is how they are
served. Only the last blocks learn, so the rest runs without gradients: that keeps it inside 8 GB and makes it quick.
`--start` continues from an earlier adapter. The base weights are hashed before and after. Seeds come from ChaosRNG.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

PARTS = ("self_attn.q_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(prog="train-expert")
    ap.add_argument("--base-dir", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", type=Path, help="adapter to continue from")
    ap.add_argument("--minutes", type=float, default=20.0, help="stop after this long, whatever the step count")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--seq", type=int, default=640)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--last-blocks", type=int, default=6)
    ap.add_argument("--seed-float", type=float, default=0.4123)
    args = ap.parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # rows differ in length; without this memory splinters
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from kgirl.tauls.chaos import Sampler

    weights = sorted(args.base_dir.glob("*.safetensors"))
    before = {p.name: sha256_file(p) for p in weights}
    seed = int(Sampler(args.seed_float).uniform(1)[0] * (2**31))
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(str(args.base_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(args.base_dir), local_files_only=True, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa", use_kernels=False)
    model.config.use_cache = False
    n = int(model.config.num_hidden_layers)
    layers = list(range(n - args.last_blocks, n))
    if args.start:
        model = PeftModel.from_pretrained(model, str(args.start), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
            target_modules=[f"model.layers.{i}.{s}" for i in layers for s in PARTS]))
    learn = [p for p in model.parameters() if p.requires_grad]
    for p in learn:
        p.data = p.data.float()
    model.to("cuda").train()

    rows, skipped = [], 0
    for line in args.data.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        ask = tok.apply_chat_template([{"role": "system", "content": r.get("system") or ""}, {"role": "user", "content": r["prompt"]}],
                                      tokenize=False, add_generation_prompt=True)
        p = tok(ask, add_special_tokens=False)["input_ids"]
        # The base model's own end token. It never learned <|im_end|>, and the output layer is frozen, so it can't.
        c = tok(r["completion"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        if len(p) + len(c) > args.seq:          # a cut-off answer teaches stopping early
            skipped += 1
            continue
        rows.append((p + c, [-100] * len(p) + c))
    if not rows:
        raise SystemExit("no usable rows")

    def batches():
        gen = torch.Generator().manual_seed(seed)
        while True:
            order = torch.randperm(len(rows), generator=gen).tolist()
            for i in range(0, len(order) - args.bs + 1, args.bs):
                some = [rows[j] for j in order[i:i + args.bs]]
                width = max(len(x) for x, _ in some)
                pad = lambda x, v: x + [v] * (width - len(x))
                yield (torch.tensor([pad(x, tok.eos_token_id) for x, _ in some]).cuda(),
                       torch.tensor([pad(y, -100) for _, y in some]).cuda(),
                       torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x, _ in some]).cuda())

    opt = torch.optim.AdamW(learn, lr=args.lr, weight_decay=0.01)
    warm = 20
    began = time.monotonic()

    def pace() -> float:
        """How far along, by steps or by the clock, whichever is further, so learning always winds down in time."""
        return min(1.0, max(step / args.steps, (time.monotonic() - began) / (args.minutes * 60)))

    feed, losses, step = batches(), [], 0
    while step < args.steps and time.monotonic() - began < args.minutes * 60:
        total = 0.0
        for _ in range(args.accum):
            ids, labels, mask = next(feed)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = model.base_model.model.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, :-1]
                want = labels[:, 1:]
                keep = want != -100                       # only the answer's words need the big output layer
                logits = model.base_model.model.lm_head(hidden[keep])
            loss = torch.nn.functional.cross_entropy(logits.float(), want[keep]) / args.accum
            loss.backward()
            total += loss.item()
        if not math.isfinite(total):
            raise SystemExit(f"loss stopped being a number at step {step}")
        torch.nn.utils.clip_grad_norm_(learn, 1.0)
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, (step + 1) / warm) * max(0.05, 0.5 * (1 + math.cos(math.pi * pace())))
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(total)
        step += 1
        if step % 20 == 0:
            print(f"step {step} loss {sum(losses[-20:]) / 20:.4f} {time.monotonic() - began:.0f}s", flush=True)
    model.eval()
    stops = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, _ in rows[:32]:                            # does it know when to stop?
            hidden = model.base_model.model.model(input_ids=torch.tensor([x[:-1]]).cuda()).last_hidden_state[:, -1]
            stops.append(model.base_model.model.lm_head(hidden).float().softmax(-1)[0, x[-1]].item())
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.out))
    if {p.name: sha256_file(p) for p in weights} != before:
        raise SystemExit("the base weights changed during training")
    report = {"ok": True, "steps": step, "rows": len(rows), "skipped": skipped, "first_loss": sum(losses[:20]) / len(losses[:20]),
              "last_loss": sum(losses[-20:]) / len(losses[-20:]), "seconds": round(time.monotonic() - began), "layers": layers,
              "stops": round(sum(stops) / len(stops), 3), "seed_float": args.seed_float, "started_from": str(args.start or "the base model"),
              "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20)}
    (args.out / "train_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
