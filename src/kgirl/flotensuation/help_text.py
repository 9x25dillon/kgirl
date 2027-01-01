"""Beginner hover help: one tooltip per widget, plus a glossary for the Explain action."""

from __future__ import annotations

TOOLTIPS = {
    "prompt": "Type a message to kgirl and press Enter. Multi-line pastes open the editor.",
    "chatlog": "kgirl's answers stream here. Drag with the mouse to select; letting go copies. Right-click for more.",
    "minds": "The two minds: A learns and evolves, B drives and gates. Switch tabs to inspect each.",
    "mind-a": "Mind A — the evolving learner: generations, validation loss trend, and the audit ledger tail.",
    "mind-b": "Mind B — the agentic harness: nightly cycle status, evidence gates, judge verdicts, promotions.",
    "captures": "Enshittification: texts you selected and saved. Click an entry to preview, open, or copy it.",
    "statusline": "Live host health: daemon ports, free VRAM, and the hash-chained ledger head.",
    "title": "FLoTENSUATION — kgirl's dual-mind console. F1 help · F2 beginner help · F5 next wallpaper.",
}

GLOSSARY = {
    "gate": "A gate is a measured check a change must pass before it becomes active. Red or incomplete evidence means no promotion.",
    "promotion": "Promotion makes a new model generation the active one. It is atomic (symlink swap) and always reversible.",
    "rollback": "Rollback atomically restores the previous generation or adapter when evidence is red.",
    "nll": "NLL (negative log-likelihood) measures prediction error on held-out text — lower is better.",
    "ledger": "The hash-chained audit ledger records every cycle, gate, verdict, promotion and rollback. Each entry links to the previous one, so tampering is detectable.",
    "judge": "The Qwen4-35B judge reviews the evidence and answers ACCEPT or REJECT. It runs on demand to save VRAM.",
    "temper": "TEMPER is the paired evidence suite: G0 item power, G1 validity, G2 improvement significance, G3 family non-regression, G4 shadow decisions.",
    "lora": "A LoRA adapter is a small trained delta applied on top of a frozen base model; hotswappable without reloading the base.",
    "vram": "VRAM is GPU memory (8 GB here). The judge, coder and training lanes arbitrate it so nothing starves the desktop.",
    "generation": "A generation is one promoted snapshot of Mind A's weights, tokenizer and memory.",
    "enshitification": "Enshittification is your capture folder: selected text saved as files with an index, for later retrieval.",
    "chaos": "All randomness comes from deterministic logistic-map chaos streams, never from random/np.random.",
}


def explain(text: str) -> str:
    low = text.lower()
    hits = [f"{k}: {v}" for k, v in GLOSSARY.items() if k in low]
    if hits:
        return "\n\n".join(hits[:3])
    return ("Beginner mode: hover any panel for context. Key ideas — Mind A evolves from verified data; "
            "Mind B gates every change with measured evidence; nothing promotes without a green gate; "
            "every decision is recorded in a hash-chained ledger you can verify.")
