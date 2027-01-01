"""TA-ULS v2: a causal Two-level Trans-Algorithmic Universal Learning System language model,
trained on your own repositories. See docs/tauls/README.md and docs/tauls/LIFECYCLE.md.

Modules: chaos (no-PRNG streams), tokenizer (byte-level BPE), data (corpus → shards, sampler),
model (TAULS), train (loop, checkpoints), lgd_lr (Levy-Graft objective), plan (VRAM estimate),
weight_bank (MatrixDB + quantization), morph (grow/shrink), session_evolve (end-of-session lifecycle),
cli (`python -m kgirl.tauls`).
torch and numpy are imported by the modules that need them, not here.
"""

__version__ = "2.0.0"

_EXPORTS = {
    "MatrixLinear": ".weight_bank",
    "QuantPolicy": ".weight_bank",
    "WeightBank": ".weight_bank",
    "WeightProfile": ".weight_bank",
    "quantize_model": ".weight_bank",
    "dequantize_model": ".weight_bank",
    "save_packed": ".weight_bank",
    "load_packed": ".weight_bank",
    "MorphPolicy": ".morph",
    "diagnose_capacity": ".morph",
    "grow_width": ".morph",
    "shrink_width": ".morph",
    "grow_depth": ".morph",
    "shrink_depth": ".morph",
    "shrink_ranks": ".morph",
    "SessionEvolveConfig": ".session_evolve",
    "SessionEvolveReport": ".session_evolve",
    "run_session_evolve": ".session_evolve",
    "LGDLRConfig": ".lgd_lr",
    "LevyGraftCorruptor": ".lgd_lr",
    "LossParts": ".lgd_lr",
    "PairBatch": ".lgd_lr",
    "WaistCore": ".lgd_lr",
    "forward_pair": ".lgd_lr",
    "forward_hidden_pair": ".lgd_lr",
    "forward_loss": ".lgd_lr",
    "lgd_lr_loss": ".lgd_lr",
    "linear_schedule": ".lgd_lr",
    "mixed_waist_hidden": ".lgd_lr",
    "stack_pairs": ".lgd_lr",
}


def __getattr__(name: str):
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    mod = import_module(mod_name, __name__)
    return getattr(mod, name)
