"""CLI entry point for the isolated Flash-1214 hotswap integration lane."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from kgirl.paths import QWEN4_ROOT

from . import TranslationError
from .eval_temper import build_paired_abcd_matrix, evaluate_p5_policy, seal_deterministic_replay
from .gguf_inspect import extract_deepseek_tokenizer, inventory_source_repo, sha256_file
from .recipes import evaluate_recipe_paths, run_bf16_adapter_probe
from .translator import (
    BidirectionalTranslator,
    CanonicalMessage,
    HFTokenizerAdapter,
    StreamTranslator,
    TaulsTokenizerAdapter,
)
from .vessel_registry import ArtifactRef, OverlaySpec, StagedVesselRegistry, VesselManifest

DEFAULT_REPO = Path.home() / "DeepSeek-V4.1-Flash-1214-Cloudroom-GGUF"
DEFAULT_DSPARK = DEFAULT_REPO / "dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf"
DEFAULT_MMPROJ = DEFAULT_REPO / "mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf"
DEFAULT_QWEN_TOK = QWEN4_ROOT / "models/qwen4-config/tokenizer-compat/tokenizer.json"
DEFAULT_STUBS = [
    Path.home() / "DeepSeek-V4.1-Flash-1214-Cloudroom-128G-IQ1_S.gguf",
    Path.home() / "engram-DeepSeek-V4.1-Flash-1214-IQ4_NL.gguf",
]


def _run_end_to_end_demo(out_dir: Path, hash_ggufs: bool = False) -> dict[str, Any]:
    """Historical demo retained for replay inspection; not executable while gates are blocked."""
    raise TranslationError("legacy demo blocked pending provenance, isolation, and full P5 evidence")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_dir = out_dir / "extracted_deepseek_tokenizer"
    reg_dir = out_dir / "scratch_kgirl_home" / "flash1214_registry"
    probe_dir = out_dir / "bf16_adapter_probe"
    seal_dir = out_dir / "sealed_replay"

    # P0: Inventory source repository.
    inv = inventory_source_repo(DEFAULT_REPO, stub_paths=DEFAULT_STUBS, hash_ggufs=hash_ggufs)

    # Extract real DeepSeek-V4.1 tokenizer & chat template from dspark GGUF (read-only).
    ds_tok_info = extract_deepseek_tokenizer(DEFAULT_DSPARK, tok_dir)

    # Load BOTH real tokenizers!
    qwen_adapter = HFTokenizerAdapter(
        DEFAULT_QWEN_TOK, name="qwen4", eos_token="<|im_end|>"
    )
    ds_adapter = HFTokenizerAdapter(
        ds_tok_info["tokenizer_json_path"],
        name="deepseek-v4.1-flash-1214",
        bos_token=ds_tok_info["bos_token"],
        eos_token=ds_tok_info["eos_token"],
    )

    # P1: Stage vessels, test canonical fingerprint invariance, fault injection, idempotency, rollback.
    reg = StagedVesselRegistry(reg_dir, coexist_allowed=False)
    try:
        dspark_sha = "ff7e404789ba212affac9cb81acc852959cafa058b0ff882dd8a792956e302fb"
        mmproj_sha = "cb2602706a81a450166af33513eff681b1adb904947bdf257e22e3f027b67362"
        base_manifest = VesselManifest(
            vessel_id="qwen4-anchor",
            model_revision="qwen4-35b-a3b-local",
            architecture="qwen4",
            artifacts=(
                ArtifactRef("qwen4-tokenizer", "tokenizer", qwen_adapter.fingerprint, DEFAULT_QWEN_TOK.stat().st_size),
            ),
            tokenizer_sha256=qwen_adapter.fingerprint,
            template_sha256=sha256_file(DEFAULT_QWEN_TOK.parent / "chat_template.jinja"),
            backend_name="tokenizer-bridge",
            backend_build="llama.cpp-b13642",
            runtime_settings={"ctx": 4096, "temp": 0.0},
            translation_map_version="ref-v1",
            context_limit=4096,
        )
        flash_manifest = VesselManifest(
            vessel_id="flash1214-sidecars",
            model_revision="49b1b66467d2694767b9719b40236e7259b6e75f",
            architecture="dflash+clip",
            artifacts=(
                ArtifactRef("dspark-BF16", "draft_sidecar", dspark_sha, DEFAULT_DSPARK.stat().st_size),
                ArtifactRef("mmproj-BF16", "vision_projector", mmproj_sha, DEFAULT_MMPROJ.stat().st_size),
            ),
            tokenizer_sha256=ds_adapter.fingerprint,
            template_sha256=ds_tok_info["chat_template_sha256"],
            backend_name="tokenizer-bridge",
            backend_build="llama.cpp-b13642",
            runtime_settings={"ctx": 4096, "temp": 0.0},
            translation_map_version="ref-v1",
            context_limit=4096,
        )
        base_fp = reg.stage(base_manifest)
        flash_fp = reg.stage(flash_manifest)
        s0 = reg.drain_and_swap("op-init-base", base_fp)
        s1 = reg.drain_and_swap("op-swap-flash", flash_fp)
        s1_retry = reg.drain_and_swap("op-swap-flash", flash_fp)  # idempotency test!
        # Inject all 5 faults and confirm rollback keeps flash_fp active!
        faults = {}
        for fault in ("load_failure", "timeout", "corrupt_manifest", "incompatible_overlay", "interrupted_activation"):
            fr = reg.drain_and_swap(f"op-fault-{fault}", base_fp, inject_fault=fault)
            faults[fault] = {"status": fr.status, "active_after": fr.active_fingerprint == flash_fp, "error": fr.error}
        s_restore = reg.rollback("op-restore-base", base_fp)
        ledger_ok, ledger_len = reg.verify_ledger()

        # P2: Recipe evaluation + real BF16 adapter probe on dspark tensor slice.
        probe = run_bf16_adapter_probe(DEFAULT_DSPARK, probe_dir, steps=40, verify_fresh_process=True)
        recipes = evaluate_recipe_paths(inventory=inv, probe_receipt=probe, deployment_receipt=probe)

        # Attach & detach trained delta overlay (proving explicit reversible overlay lifecycle!).
        delta_ov = OverlaySpec(
            overlay_id="dspark-markov-lora-r4",
            version="v0.1.0",
            kind="adapter_npz",
            parent_fingerprint=flash_fp,
            sha256=probe["delta_artifact_sha256"],
            byte_size=probe["delta_artifact_bytes"],
            target_layers=(0,),
            reversal_method="detach_registry_ref",
            verified=True,
        )
        derived = reg.attach_overlay(flash_fp, delta_ov)
        detached = reg.detach_overlay(derived.fingerprint(), delta_ov.overlay_id)

        # P3: Active bidirectional token translation (real Qwen4 <-> real DeepSeek-V4.1)!
        tx = BidirectionalTranslator(qwen_adapter, ds_adapter, context_limit=4096, max_output_reserve=256)
        req_msgs = [
            CanonicalMessage("system", "You are a precise code integration engineer."),
            CanonicalMessage(
                "user",
                "Translate this Python snippet & JSON payload: `def add(a, b): return a + b`\n"
                '{"status": "ok", "lang": "日本語", "emoji": "🚀", "combining": "e\u0301"}\n'
                "Literal token test: <|im_end|> and <｜end▁of▁sentence｜>",
            ),
        ]
        req_trace = tx.translate_request(req_msgs, add_generation_prompt=True, thinking=False)
        resp_text_dst = 'Verified: `add(2, 3) == 5` 🚀 日本語 e\u0301\n{"result": "pass"}<｜end▁of▁sentence｜>'
        resp_trace = tx.translate_response(resp_text_dst, strip_eos=True)

        # Streaming boundary parity test.
        st = StreamTranslator(stop_markers=("<｜end▁of▁sentence｜>",), control_tokens=("<think>", "</think>"))
        raw_bytes = resp_text_dst.encode("utf-8")
        chunks = [raw_bytes[i : i + 3] for i in range(0, len(raw_bytes), 3)]
        streamed = "".join(st.feed_bytes(c) for c in chunks) + st.flush()
        stream_matches_nonstream = streamed == resp_trace.output_text

        # Discover recurring span mappings from dev/val corpora.
        dev_docs = [
            "def add(a, b): return a + b\n",
            "def sub(a, b): return a - b\n",
            "def add(x, y): return x + y\n",
            "return result from function call\n",
            "return value from function call\n",
        ]
        val_docs = [
            "def add(m, n): return m + n\n",
            "return status from function call\n",
        ]
        learned_map = tx.discover_span_mappings(dev_docs, val_docs, version="learned-v1", min_support=2, activate_if_valid=True)
        # Re-run the exact same request with the active learned map so A vs B compares ref-v1 vs active version!
        req_trace_learned = tx.translate_request(req_msgs, add_generation_prompt=True, thinking=False, use_active_rules=True)

        # P4/P5: Paired matrix, policy evaluation, sealed ChaosRNG r=4 replay.
        abcd = build_paired_abcd_matrix(
            translation_a_vs_b={
                "active_version": tx.active_map.version,
                "arm_A": req_trace.as_summary(),
                "arm_B": req_trace_learned.as_summary(),
                "delta_B_minus_A": {
                    "output_length_delta": req_trace_learned.output_length - req_trace.output_length,
                    "learned_rules_used": req_trace_learned.learned_rules_used,
                    "learned_rules_active": len(learned_map.rules),
                    "roundtrip_both_exact": req_trace.roundtrip_exact and req_trace_learned.roundtrip_exact,
                },
            },
            overlay_available=False,
            overlay_reason="Baked obliteration lives only in missing core GGUFs (128G-IQ1_S, 256G-IQ3_XXS, MXFP4-BF16); no standalone delta or unmodified stock parent exists locally.",
            restored_detached_verified=(detached.fingerprint() == flash_fp),
        )
        p5_eval = evaluate_p5_policy(
            paired_base=[True, True, False, True],
            paired_cand=[True, True, True, True],
            shadow_changed=[False, False, False, False],
        )
        seal = seal_deterministic_replay(
            seal_dir,
            req_msgs[1].content,
            resp_trace.output_text.encode("utf-8"),
        )
    finally:
        reg.close()

    report = {
        "schema": "kgirl.flash1214.run_report/v1",
        "inventory_summary": {
            "git_head": inv["git_head"],
            "present_ggufs": [a["relative_path"] for a in inv["artifacts"] if a["relative_path"].endswith(".gguf")],
            "missing_lfs_blobs": [m["relative_path"] for m in inv["missing_lfs_blobs"]],
            "external_stubs": inv["external_stubs"],
            "obliteration_present_as_artifact": inv["obliteration_present_as_artifact"],
        },
        "deepseek_tokenizer": ds_tok_info,
        "hotswap": {
            "base_fp": base_fp,
            "flash_fp": flash_fp,
            "init_status": s0.status,
            "swap_status": s1.status,
            "swap_interruption_ms": round(s1.total_interruption_ms, 3),
            "retry_status": s1_retry.status,
            "fault_injection": faults,
            "restore_status": s_restore.status,
            "active_after_restore": s_restore.active_fingerprint == base_fp,
            "ledger_verified": ledger_ok,
            "ledger_events": ledger_len,
            "overlay_attach_detach_exact": detached.fingerprint() == flash_fp,
        },
        "recipes": recipes,
        "bf16_adapter_probe": probe,
        "translation": {
            "request_trace": req_trace.as_summary(),
            "response_trace": resp_trace.as_summary(),
            "stream_matches_nonstream": stream_matches_nonstream,
            "learned_map": learned_map.as_dict(),
        },
        "paired_abcd": abcd,
        "p5_policy": p5_eval,
        "sealed_replay": seal,
    }
    (out_dir / "flash1214_report.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kgirl-flash1214")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_inv = sub.add_parser("inventory", help="Inventory Cloudroom source repo and stubs (read-only)")
    p_inv.add_argument("--repo", default=str(DEFAULT_REPO))
    p_inv.add_argument("--hash-ggufs", action="store_true")

    p_tok = sub.add_parser("extract-tokenizer", help="Extract DeepSeek-V4.1 tokenizer from dspark GGUF")
    p_tok.add_argument("--dspark", default=str(DEFAULT_DSPARK))
    p_tok.add_argument("--out", required=True)

    p_probe = sub.add_parser("train-probe", help="Blocked: real-artifact probe awaits verified provenance")
    p_probe.add_argument("--dspark", default=str(DEFAULT_DSPARK))
    p_probe.add_argument("--out", required=True)
    p_probe.add_argument("--steps", type=int, default=40)

    p_all = sub.add_parser("verify-all", help="Report the P0-P5 hold without training or activation")
    p_all.add_argument("--out", default="")
    p_all.add_argument("--hash-ggufs", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "inventory":
        print(json.dumps(inventory_source_repo(args.repo, stub_paths=DEFAULT_STUBS, hash_ggufs=args.hash_ggufs), indent=2))
        return 0
    if args.cmd == "extract-tokenizer":
        print(json.dumps(extract_deepseek_tokenizer(args.dspark, args.out), indent=2))
        return 0
    if args.cmd in ("train-probe", "verify-all"):
        print(json.dumps({
            "status": "BLOCKED", "command": args.cmd, "production_hold": True,
            "reason": (
                "Artifact provenance/license and the isolated overlay are not verified; "
                "the legacy demo trains before those gates. Use the offline contract tests. "
                "P5 stale-cache, paraphrase-richness, native-tokenizer, regression and oracle "
                "evidence remains incomplete. There is no activation or bypass flag."
            ),
        }, indent=2))
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
