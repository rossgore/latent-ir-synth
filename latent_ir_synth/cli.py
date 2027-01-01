"""CLI for exporting capability profiles and running synthesis benchmarks."""
import argparse
import os
from pathlib import Path

from .capability import export_capability_profile
from .hf_providers import (
    HuggingFaceLocalProvider,
    build_provider_from_config,
    load_consortium_config,
)
from .live_verify import verify_program_live
from .pipeline import OpenAIProvider, ReplayProvider, synthesize_consortium, synthesize_task
from .retriever import ExemplarIndex
from .sft_export import export_sft_corpus


def main(argv=None):
    parser = argparse.ArgumentParser(description="Capability-aware Latent IR synthesis harness.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export-profile", help="Export capability_profile.json from verified entries.json.")
    p_exp.add_argument("--entries", required=True, help="Path to post-run entries.json.")
    p_exp.add_argument("--out", required=True, help="Output path for capability_profile.json.")
    p_exp.add_argument("--manifest", default=None, help="Companion run_manifest.json path.")

    p_syn = sub.add_parser("synth", help="Run verification-guided synthesis on one or more benchmarks.")
    p_syn.add_argument("--specs", nargs="+", required=True, help="Benchmark spec JSON paths.")
    p_syn.add_argument("--profiles", nargs="+", required=True, help="Target capability profile JSON paths.")
    p_syn.add_argument("--out-dir", required=True, help="Directory for synthesis run outputs.")
    p_syn.add_argument("--provider", choices=["replay", "openai", "hf-local", "consortium"], default="replay")
    p_syn.add_argument("--model", default="gpt_5_4_mini")
    p_syn.add_argument("--base-url", default="http://127.0.0.1:18080/v1")
    p_syn.add_argument("--adapter-path", default=None, help="PEFT LoRA adapter directory for hf-local.")
    p_syn.add_argument("--no-4bit", action="store_true", help="Disable 4-bit quantization for hf-local.")
    p_syn.add_argument("--consortium-config", default=None, help="Path to consortium JSON config.")
    p_syn.add_argument("--max-repairs", type=int, default=3)
    p_syn.add_argument("--candidates", type=int, default=1, help="Number of candidates to synthesize and rank by cost.")
    p_syn.add_argument("--verify-lowering", action="store_true", help="Check backend lowering inside the repair loop.")
    p_syn.add_argument("--raicl-index", default=None, help="Path to exemplar_index.json or recorded runs directory.")
    p_syn.add_argument("--raicl-k", type=int, default=0, help="Number of retrieved RAICL exemplars to inject.")
    p_syn.add_argument("--raicl-backend", choices=["auto", "tfidf", "sbert-faiss"], default="auto")
    p_syn.add_argument("--raicl-cross-target", action="store_true", help="Exclude same-target exemplars for cross-domain transfer.")

    p_idx = sub.add_parser("build-index", help="Build a RAICL exemplar_index.json from verified synthesis run directories.")
    p_idx.add_argument("--runs-dirs", nargs="+", required=True, help="One or more recorded synthesis run directories.")
    p_idx.add_argument("--benchmarks-dir", default="benchmarks", help="Benchmarks directory for task descriptions.")
    p_idx.add_argument("--profiles-dir", default="profiles", help="Capability profiles directory.")
    p_idx.add_argument("--out", required=True, help="Output path for exemplar_index.json.")

    p_sft = sub.add_parser("export-sft", help="Export verified synthesis and refusal runs to chat JSONL for QLoRA SFT.")
    p_sft.add_argument("--runs-dirs", nargs="+", required=True, help="One or more recorded synthesis run directories.")
    p_sft.add_argument("--benchmarks-dir", default="benchmarks", help="Benchmarks directory.")
    p_sft.add_argument("--profiles-dir", default="profiles", help="Capability profiles directory.")
    p_sft.add_argument("--out-dir", required=True, help="Output directory for train.jsonl, eval.jsonl, and corpus_manifest.json.")
    p_sft.add_argument("--holdout-target", default=None, help="Hold out one target_id into eval.jsonl for cross-target transfer.")
    p_sft.add_argument("--live-verified-only", action="store_true", help="Include only live_verified accepted programs.")
    p_sft.add_argument("--skip-reverify", action="store_true", help="Skip re-running check_program during export.")

    p_live = sub.add_parser("verify-live", help="Lower and verify a synthesized program.json on a live target.")
    p_live.add_argument("--program", required=True, help="Path to accepted program.json.")
    p_live.add_argument("--spec", required=True, help="Path to benchmark spec JSON.")
    p_live.add_argument("--target", required=True, choices=["redis", "mqtt"], help="Live target backend.")
    p_live.add_argument("--profile", default=None, help="Capability profile JSON for static cost comparison.")
    p_live.add_argument("--out", default=None, help="Output path for live_verification.json.")

    args = parser.parse_args(argv)
    if args.cmd == "export-profile":
        profile = export_capability_profile(
            Path(args.entries),
            Path(args.out),
            Path(args.manifest) if args.manifest else None,
        )
        print(
            f"Exported {profile['target_name']} ({profile['control_flow_mechanism']}) "
            f"ops={profile['supported_ir_ops']} -> {args.out}"
        )
        return 0

    if args.cmd == "synth":
        members = None
        reasoner = None
        provider = None
        if args.provider == "replay":
            provider = ReplayProvider()
        elif args.provider == "openai":
            api_key = os.environ.get("OPENAI_API_KEY", "local-bridge")
            provider = OpenAIProvider(args.model, args.base_url, api_key)
        elif args.provider == "hf-local":
            provider = HuggingFaceLocalProvider(
                model_id=args.model,
                adapter_path=args.adapter_path,
                load_in_4bit=not args.no_4bit,
            )
        elif args.provider == "consortium":
            if not args.consortium_config:
                raise SystemExit("--consortium-config is required when --provider consortium")
            cfg = load_consortium_config(Path(args.consortium_config))
            members = [build_provider_from_config(entry) for entry in cfg["members"]]
            reasoner = build_provider_from_config(cfg["reasoner"]) if cfg.get("reasoner") else None

        retriever = None
        if args.raicl_index and args.raicl_k > 0:
            idx_path = Path(args.raicl_index)
            if idx_path.is_file():
                retriever = ExemplarIndex.load(idx_path, backend=args.raicl_backend)
            else:
                retriever = ExemplarIndex.from_run_dirs([idx_path], backend=args.raicl_backend)

        out_root = Path(args.out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        rows = []
        for p_path in args.profiles:
            for s_path in args.specs:
                t_name = Path(p_path).stem
                s_name = Path(s_path).stem
                if args.provider == "consortium":
                    m = synthesize_consortium(
                        Path(s_path),
                        Path(p_path),
                        out_root / f"{t_name}__{s_name}",
                        members,
                        reasoner=reasoner,
                        max_repair_rounds=args.max_repairs,
                        verify_lowering=args.verify_lowering,
                        retriever=retriever,
                        raicl_k=args.raicl_k,
                        raicl_cross_target=args.raicl_cross_target,
                    )
                else:
                    m = synthesize_task(
                        Path(s_path),
                        Path(p_path),
                        out_root / f"{t_name}__{s_name}",
                        provider,
                        max_repair_rounds=args.max_repairs,
                        num_candidates=args.candidates,
                        verify_lowering=args.verify_lowering,
                        retriever=retriever,
                        raicl_k=args.raicl_k,
                        raicl_cross_target=args.raicl_cross_target,
                    )
                cost_str = (
                    f"{m['cost']['total_cost']} {m['cost']['unit']}"
                    if m["cost"] and m["cost"]["total_cost"] is not None
                    else "n/a"
                )
                rows.append((m["target_id"], m["task_id"], m["tier"], m["status"], m["rounds_used"], cost_str))
                print(f"[{m['target_id']}/{m['task_id']}] status={m['status']} rounds={m['rounds_used']} cost={cost_str}")

        lines = [
            "# Latent IR Synthesis Summary",
            "",
            "| Target | Task | Tier | Status | Rounds | Estimated Cost |",
            "|---|---|---:|---|---:|---|",
        ]
        for r in rows:
            lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} |")
        (out_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote synthesis summary to {out_root / 'summary.md'}")
        return 0

    if args.cmd == "build-index":
        index = ExemplarIndex.from_run_dirs(
            [Path(d) for d in args.runs_dirs],
            benchmarks_dir=Path(args.benchmarks_dir) if args.benchmarks_dir else None,
            profiles_dir=Path(args.profiles_dir) if args.profiles_dir else None,
            backend="tfidf",
        )
        out_path = index.save(Path(args.out))
        print(f"Built RAICL exemplar index ({len(index.exemplars)} exemplars) -> {out_path}")
        return 0

    if args.cmd == "export-sft":
        manifest = export_sft_corpus(
            [Path(d) for d in args.runs_dirs],
            benchmarks_dir=Path(args.benchmarks_dir),
            profiles_dir=Path(args.profiles_dir),
            out_dir=Path(args.out_dir),
            holdout_target=args.holdout_target,
            live_verified_only=args.live_verified_only,
            reverify=not args.skip_reverify,
        )
        print(
            f"Exported SFT corpus: total={manifest['total_records']} "
            f"(train={manifest['train_records']}, eval={manifest['eval_records']}, "
            f"live_verified={manifest['live_verified_records']}) -> {args.out_dir}"
        )
        return 0

    if args.cmd == "verify-live":
        out_path = Path(args.out) if args.out else Path(args.program).parent / "live_verification.json"
        report = verify_program_live(
            Path(args.program),
            Path(args.spec),
            args.target,
            Path(args.profile) if args.profile else None,
            out_path,
        )
        low = report.get("lowering") or {}
        prim = f"{low.get('primitive_count')} {low.get('unit')}" if low else report.get("reason", "n/a")
        print(f"[{report['target']}/{report['task_id']}] verdict={report['verdict']} lowering={prim} -> {out_path}")
        return 0 if report["verdict"] == "live_verified" else 1
    return 0
