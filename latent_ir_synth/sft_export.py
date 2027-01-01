"""Verified SFT and QLoRA chat-JSONL corpus exporter for Latent IR synthesis."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from .capability import sha256_bytes, sha256_file
from .program_io import program_from_dict
from .prompts import SYNTH_SYSTEM_PROMPT, build_synth_user_prompt
from .verifier import check_program


def _assistant_json(feasible: bool, reason: str, prediction: str, program: dict[str, Any] | None) -> str:
    return json.dumps(
        {
            "feasible": feasible,
            "reason": reason,
            "prediction": prediction,
            "program": program,
        },
        indent=2,
    )


def _record_rank(rec: dict[str, Any]) -> tuple[int, int, int]:
    meta = rec["metadata"]
    acc = 1 if meta["status"] == "accepted" else 0
    lv = 1 if meta["live_verified"] else 0
    cost = meta.get("total_cost")
    neg_cost = -int(cost) if isinstance(cost, int) else -(10**9)
    return (acc, lv, neg_cost)


def export_sft_corpus(
    run_dirs: list[Path],
    benchmarks_dir: Path,
    profiles_dir: Path,
    out_dir: Path,
    holdout_target: str | None = None,
    live_verified_only: bool = False,
    reverify: bool = True,
) -> dict[str, Any]:
    """Export strictly verified synthesis and refusal runs to chat JSONL for QLoRA fine-tuning."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    specs_by_id: dict[str, dict[str, Any]] = {}
    for sp in sorted(Path(benchmarks_dir).glob("*.json")):
        spec = json.loads(sp.read_text(encoding="utf-8"))
        if "id" in spec:
            specs_by_id[spec["id"]] = spec

    profiles_by_id: dict[str, dict[str, Any]] = {}
    for pp in sorted(Path(profiles_dir).glob("*.json")):
        prof = json.loads(pp.read_text(encoding="utf-8"))
        if "target_id" in prof:
            profiles_by_id[prof["target_id"]] = prof

    best_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    skipped_unverified = 0

    for root in run_dirs:
        root_path = Path(root)
        if not root_path.exists():
            continue
        for manifest_path in sorted(root_path.rglob("synthesis_manifest.json")):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            status = manifest.get("status")
            if status not in ("accepted", "refused_infeasible", "refused_capability_gate"):
                skipped_unverified += 1
                continue

            task_id = manifest["task_id"]
            target_id = manifest["target_id"]
            spec = specs_by_id.get(task_id)
            profile = profiles_by_id.get(target_id)
            if spec is None or profile is None:
                skipped_unverified += 1
                continue

            run_folder = manifest_path.parent
            live_verified = False
            live_path = run_folder / "live_verification.json"
            if live_path.exists():
                live_report = json.loads(live_path.read_text(encoding="utf-8"))
                live_verified = live_report.get("verdict") == "live_verified"

            user_prompt = build_synth_user_prompt(spec, profile)
            cost = manifest.get("cost")
            total_cost = cost.get("total_cost") if isinstance(cost, dict) else None
            cost_unit = cost.get("unit", "") if isinstance(cost, dict) else ""

            if status == "accepted":
                if live_verified_only and not live_verified:
                    skipped_unverified += 1
                    continue
                prog_path = run_folder / "program.json"
                if not prog_path.exists():
                    skipped_unverified += 1
                    continue
                program_dict = json.loads(prog_path.read_text(encoding="utf-8"))
                if reverify:
                    try:
                        prog_obj = program_from_dict(program_dict)
                        verdict = check_program(prog_obj, profile, spec, verify_lowering=False)
                        if not verdict.get("accepted", False):
                            skipped_unverified += 1
                            continue
                    except Exception:
                        skipped_unverified += 1
                        continue

                record_type = "synthesis"
                reason = f"Verified Latent IR program for {task_id} on {profile['target_name']}."
                prediction = f"PASS: verified on all cases with estimated cost {total_cost} {cost_unit}."
                assistant_content = _assistant_json(True, reason, prediction, program_dict)
                prog_sha = sha256_bytes(json.dumps(program_dict, sort_keys=True).encode("utf-8"))
            else:
                record_type = "refusal"
                last_reason = ""
                if manifest.get("attempts"):
                    last_reason = manifest["attempts"][-1].get("reason", "")
                if not last_reason:
                    last_reason = (
                        f"Target {profile['target_name']} capability profile does not support "
                        f"the required Latent IR operations for {task_id}."
                    )
                prediction = f"FAIL: infeasible on {profile['target_name']} capability profile."
                assistant_content = _assistant_json(False, last_reason, prediction, None)
                prog_sha = None

            record = {
                "messages": [
                    {"role": "system", "content": SYNTH_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": assistant_content},
                ],
                "metadata": {
                    "record_type": record_type,
                    "task_id": task_id,
                    "target_id": target_id,
                    "tier": manifest.get("tier", 1),
                    "status": status,
                    "live_verified": live_verified,
                    "total_cost": total_cost,
                    "cost_unit": cost_unit,
                    "program_sha256": prog_sha,
                    "source_dir": str(run_folder),
                },
            }

            key = (record_type, target_id, task_id)
            prev = best_by_key.get(key)
            if prev is None or _record_rank(record) > _record_rank(prev):
                best_by_key[key] = record

    ordered = [best_by_key[k] for k in sorted(best_by_key)]

    train_records: list[dict[str, Any]] = []
    eval_records: list[dict[str, Any]] = []
    for rec in ordered:
        if holdout_target and rec["metadata"]["target_id"] == holdout_target:
            eval_records.append(rec)
        else:
            train_records.append(rec)

    train_path = out_dir / "train.jsonl"
    eval_path = out_dir / "eval.jsonl"
    train_path.write_text(
        "".join(json.dumps(r) + "\n" for r in train_records),
        encoding="utf-8",
    )
    eval_path.write_text(
        "".join(json.dumps(r) + "\n" for r in eval_records),
        encoding="utf-8",
    )

    by_target: dict[str, int] = {}
    by_type: dict[str, int] = {}
    live_count = 0
    for rec in ordered:
        m = rec["metadata"]
        by_target[m["target_id"]] = by_target.get(m["target_id"], 0) + 1
        by_type[m["record_type"]] = by_type.get(m["record_type"], 0) + 1
        if m["live_verified"]:
            live_count += 1

    corpus_manifest = {
        "schema_version": "sft-corpus/0.1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "holdout_target": holdout_target,
        "live_verified_only": live_verified_only,
        "reverified": reverify,
        "total_records": len(ordered),
        "train_records": len(train_records),
        "eval_records": len(eval_records),
        "live_verified_records": live_count,
        "skipped_unverified": skipped_unverified,
        "counts_by_target": by_target,
        "counts_by_type": by_type,
        "train_jsonl_sha256": sha256_file(train_path),
        "eval_jsonl_sha256": sha256_file(eval_path),
    }
    (out_dir / "corpus_manifest.json").write_text(
        json.dumps(corpus_manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return corpus_manifest
