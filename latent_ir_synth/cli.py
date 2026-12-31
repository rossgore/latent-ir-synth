"""CLI for exporting capability profiles and running synthesis benchmarks."""
import argparse
import os
from pathlib import Path

from .capability import export_capability_profile
from .live_verify import verify_program_live
from .pipeline import OpenAIProvider, ReplayProvider, synthesize_task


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
    p_syn.add_argument("--provider", choices=["replay", "openai"], default="replay")
    p_syn.add_argument("--model", default="gpt_5_4_mini")
    p_syn.add_argument("--base-url", default="http://127.0.0.1:18080/v1")
    p_syn.add_argument("--max-repairs", type=int, default=3)
    p_syn.add_argument("--candidates", type=int, default=1, help="Number of candidates to synthesize and rank by cost.")
    p_syn.add_argument("--verify-lowering", action="store_true", help="Check backend lowering inside the repair loop.")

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
        if args.provider == "replay":
            provider = ReplayProvider()
        else:
            api_key = os.environ.get("OPENAI_API_KEY", "local-bridge")
            provider = OpenAIProvider(args.model, args.base_url, api_key)

        out_root = Path(args.out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        rows = []
        for p_path in args.profiles:
            for s_path in args.specs:
                t_name = Path(p_path).stem
                s_name = Path(s_path).stem
                m = synthesize_task(
                    Path(s_path),
                    Path(p_path),
                    out_root / f"{t_name}__{s_name}",
                    provider,
                    max_repair_rounds=args.max_repairs,
                    num_candidates=args.candidates,
                    verify_lowering=args.verify_lowering,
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
