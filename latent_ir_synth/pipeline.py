"""Five-step verification-guided synthesis pipeline scaffold.

Supports deterministic replay (using reference programs embedded in benchmark
specs for Phase 1 verification) and OpenAI-compatible LLM providers (for Phase 2
cross-model evaluation and bounded counterexample-guided repair).
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import urllib.request

from .capability import sha256_bytes, sha256_file
from .program_io import program_from_dict, program_to_dict, render_program_text
from .prompts import (
    SYNTH_SYSTEM_PROMPT,
    build_consortium_reasoning_prompt,
    build_repair_user_prompt,
    build_synth_user_prompt,
)
from .verifier import check_program


def _extract_json(text: str) -> dict:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        start = s.find("{")
        if start == -1:
            raise
        obj, _ = json.JSONDecoder().raw_decode(s[start:])
        return obj


class ReplayProvider:
    """Deterministic Phase 1 provider returning the benchmark's reference program."""

    name = "replay"

    def generate(self, spec: dict, capability_profile: dict, few_shot_examples=None) -> dict:
        ref = spec.get("reference_program")
        if ref is None:
            return {
                "feasible": False,
                "reason": "No reference program supplied in replay spec.",
                "prediction": "FAIL: no reference program.",
                "program": None,
            }
        return {
            "feasible": True,
            "reason": "Replay reference program.",
            "prediction": "PASS: reference program matches spec.",
            "program": ref,
        }

    def repair(self, spec: dict, capability_profile: dict, prior_program: dict, verdict: dict) -> dict:
        return {
            "feasible": False,
            "reason": "Replay candidate rejected by deterministic gate.",
            "prediction": "FAIL: unsupported on target capability profile.",
            "program": None,
        }


class OpenAIProvider:
    """OpenAI-compatible /v1/chat/completions provider for Phase 2 live synthesis."""

    def __init__(self, model: str, base_url: str, api_key: str):
        self.name = f"openai:{model}"
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def _call(self, user_prompt: str) -> dict:
        url = f"{self.base_url}/chat/completions"
        body = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYNTH_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        return _extract_json(content)

    def generate(self, spec: dict, capability_profile: dict, few_shot_examples=None) -> dict:
        return self._call(build_synth_user_prompt(spec, capability_profile, few_shot_examples))

    def repair(self, spec: dict, capability_profile: dict, prior_program: dict, verdict: dict) -> dict:
        return self._call(build_repair_user_prompt(spec, capability_profile, prior_program, verdict))

    def reason(self, spec: dict, capability_profile: dict, member_results: list) -> dict:
        return self._call(build_consortium_reasoning_prompt(spec, capability_profile, member_results))


def _run_single_candidate(
    spec: dict,
    profile: dict,
    provider,
    max_repair_rounds: int,
    few_shot_examples=None,
    candidate_index: int = 0,
    verify_lowering: bool = False,
) -> dict:
    """Run one candidate generation + bounded repair trajectory."""
    attempts = []
    proposal = provider.generate(spec, profile, few_shot_examples=few_shot_examples)
    final_status = "rejected"
    final_verdict = None
    accepted_program = None

    for round_idx in range(max_repair_rounds + 1):
        if not proposal.get("feasible", False) or proposal.get("program") is None:
            attempts.append(
                {
                    "round": round_idx,
                    "feasible_claim": False,
                    "reason": proposal.get("reason", ""),
                    "verdict": None,
                }
            )
            final_status = "refused_infeasible"
            break

        try:
            prog = program_from_dict(proposal["program"])
        except Exception as exc:
            err_verdict = {
                "accepted": False,
                "capability": {"feasible": False, "unsupported_ops": [], "error": str(exc)},
                "oracle": {
                    "passed": False,
                    "cases_passed": 0,
                    "cases_total": len(spec.get("cases", [])),
                    "counterexamples": [{"error": f"static validation error: {exc}"}],
                },
                "cost": {"unit": profile.get("cost_model", {}).get("unit", ""), "total_cost": None},
            }
            attempts.append({"round": round_idx, "feasible_claim": True, "verdict": err_verdict})
            final_verdict = err_verdict
            if round_idx < max_repair_rounds:
                proposal = provider.repair(spec, profile, proposal["program"], err_verdict)
                continue
            final_status = "rejected"
            break

        verdict = check_program(prog, profile, spec, verify_lowering=verify_lowering)
        attempts.append(
            {
                "round": round_idx,
                "feasible_claim": True,
                "prediction": proposal.get("prediction", ""),
                "verdict": verdict,
            }
        )
        final_verdict = verdict
        if verdict["accepted"]:
            final_status = "accepted"
            accepted_program = prog
            break

        if not verdict["capability"]["feasible"]:
            final_status = "refused_capability_gate"
            break

        if round_idx < max_repair_rounds:
            proposal = provider.repair(spec, profile, program_to_dict(prog), verdict)

    return {
        "candidate_index": candidate_index,
        "status": final_status,
        "rounds_used": len(attempts),
        "cost": final_verdict["cost"] if final_verdict else None,
        "lowering": final_verdict.get("lowering") if final_verdict else None,
        "program": accepted_program,
        "attempts": attempts,
    }


def rank_candidates(candidates: list) -> dict:
    """Select the lowest-cost verified candidate, breaking ties by rounds then index."""
    accepted = [
        c for c in candidates
        if c["status"] == "accepted" and c["program"] is not None and c["cost"] is not None
    ]
    if accepted:
        accepted.sort(key=lambda c: (c["cost"]["total_cost"], c["rounds_used"], c["candidate_index"]))
        winner = accepted[0]
        costs = [c["cost"]["total_cost"] for c in accepted]
        return {
            "status": "accepted",
            "winner": winner,
            "accepted_count": len(accepted),
            "cost_spread": {
                "unit": winner["cost"]["unit"],
                "min_cost": min(costs),
                "max_cost": max(costs),
                "savings": max(costs) - min(costs),
            },
        }

    if any(c["status"] == "refused_capability_gate" for c in candidates):
        status = "refused_capability_gate"
    elif all(c["status"] == "refused_infeasible" for c in candidates):
        status = "refused_infeasible"
    else:
        status = "rejected"
    return {
        "status": status,
        "winner": candidates[0] if candidates else None,
        "accepted_count": 0,
        "cost_spread": None,
    }


def _resolve_raicl_examples(
    spec: dict,
    profile: dict,
    few_shot_examples,
    retriever,
    raicl_k: int,
    raicl_cross_target: bool,
):
    """Retrieve RAICL exemplars when configured and return (examples, audit_metadata)."""
    merged = list(few_shot_examples) if few_shot_examples else []
    if retriever is None or raicl_k <= 0:
        return (merged or None), None

    retrieved = retriever.retrieve(
        spec,
        profile,
        k=raicl_k,
        exclude_same_task=True,
        cross_target_only=raicl_cross_target,
    )
    formatted = retriever.format_prompt_exemplars(retrieved)
    merged.extend(formatted)
    meta = {
        "enabled": True,
        "backend": retriever.backend,
        "k": raicl_k,
        "cross_target_only": raicl_cross_target,
        "retrieved": [
            {
                "exemplar_id": ex["exemplar_id"],
                "task_id": ex["task_id"],
                "target_id": ex["target_id"],
                "status": ex["status"],
                "live_verified": bool(ex.get("live_verified", False)),
                "similarity": ex.get("similarity", 0.0),
            }
            for ex in retrieved
        ],
    }
    return (merged or None), meta


def synthesize_task(
    spec_path: Path,
    profile_path: Path,
    out_dir: Path,
    provider,
    max_repair_rounds: int = 3,
    few_shot_examples=None,
    num_candidates: int = 1,
    verify_lowering: bool = False,
    retriever=None,
    raicl_k: int = 0,
    raicl_cross_target: bool = False,
) -> dict:
    """Run the frozen five-step synthesis gate with multi-candidate cost-guided ranking."""
    spec_path = Path(spec_path)
    profile_path = Path(profile_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    spec_sha = sha256_file(spec_path)
    profile_sha = sha256_file(profile_path)

    effective_examples, raicl_meta = _resolve_raicl_examples(
        spec, profile, few_shot_examples, retriever, raicl_k, raicl_cross_target
    )

    k = max(1, int(num_candidates))
    candidates = [
        _run_single_candidate(
            spec,
            profile,
            provider,
            max_repair_rounds=max_repair_rounds,
            few_shot_examples=effective_examples,
            candidate_index=i,
            verify_lowering=verify_lowering,
        )
        for i in range(k)
    ]
    ranked = rank_candidates(candidates)
    winner = ranked["winner"]
    final_status = ranked["status"]

    if final_status == "accepted" and winner is not None and winner["program"] is not None:
        accepted_program = winner["program"]
        prog_json = json.dumps(program_to_dict(accepted_program), indent=2) + "\n"
        (out_dir / "program.json").write_text(prog_json, encoding="utf-8")
        (out_dir / "program.lir.txt").write_text(render_program_text(accepted_program), encoding="utf-8")
        prog_sha = sha256_bytes(prog_json.encode("utf-8"))
    else:
        prog_sha = None

    candidates_summary = [
        {
            "candidate_index": c["candidate_index"],
            "status": c["status"],
            "rounds_used": c["rounds_used"],
            "total_cost": c["cost"]["total_cost"] if c["cost"] else None,
            "unit": c["cost"]["unit"] if c["cost"] else None,
        }
        for c in candidates
    ]

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "task_id": spec["id"],
        "tier": spec.get("tier", 1),
        "target_id": profile["target_id"],
        "provider": provider.name,
        "spec_sha256": spec_sha,
        "capability_profile_sha256": profile_sha,
        "status": final_status,
        "num_candidates": k,
        "verify_lowering": verify_lowering,
        "accepted_candidates": ranked["accepted_count"],
        "selected_candidate_index": winner["candidate_index"] if winner else None,
        "cost_spread": ranked["cost_spread"],
        "rounds_used": winner["rounds_used"] if winner else 0,
        "program_sha256": prog_sha,
        "cost": winner["cost"] if winner else None,
        "lowering": winner["lowering"] if winner else None,
        "raicl": raicl_meta,
        "candidates_summary": candidates_summary,
        "attempts": winner["attempts"] if winner else [],
    }
    (out_dir / "synthesis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def synthesize_consortium(
    spec_path: Path,
    profile_path: Path,
    out_dir: Path,
    members: list,
    reasoner=None,
    max_repair_rounds: int = 3,
    few_shot_examples=None,
    verify_lowering: bool = False,
    retriever=None,
    raicl_k: int = 0,
    raicl_cross_target: bool = False,
) -> dict:
    """Run a multi-model consortium with deterministic verification and a reasoning fallback layer."""
    spec_path = Path(spec_path)
    profile_path = Path(profile_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    spec_sha = sha256_file(spec_path)
    profile_sha = sha256_file(profile_path)

    effective_examples, raicl_meta = _resolve_raicl_examples(
        spec, profile, few_shot_examples, retriever, raicl_k, raicl_cross_target
    )

    candidates = []
    for idx, member in enumerate(members):
        res = _run_single_candidate(
            spec,
            profile,
            member,
            max_repair_rounds=max_repair_rounds,
            few_shot_examples=effective_examples,
            candidate_index=idx,
            verify_lowering=verify_lowering,
        )
        res["member_name"] = member.name
        candidates.append(res)

    ranked = rank_candidates(candidates)
    accepted_count = ranked["accepted_count"]
    refused_count = sum(1 for c in candidates if c["status"] in ("refused_infeasible", "refused_capability_gate"))
    rejected_count = sum(1 for c in candidates if c["status"] == "rejected")
    unanimous_refusal = (accepted_count == 0) and (refused_count == len(candidates))

    reasoner_invoked = False
    reasoner_outcome = None
    winner = ranked["winner"]
    final_status = ranked["status"]

    if accepted_count == 0 and reasoner is not None and not unanimous_refusal:
        reasoner_invoked = True
        proposal = reasoner.reason(spec, profile, candidates)
        if not proposal.get("feasible", False) or proposal.get("program") is None:
            reasoner_outcome = {
                "status": "refused_infeasible",
                "reason": proposal.get("reason", ""),
                "verdict": None,
            }
            final_status = "refused_infeasible"
        else:
            try:
                prog = program_from_dict(proposal["program"])
                verdict = check_program(prog, profile, spec, verify_lowering=verify_lowering)
            except Exception as exc:
                prog = None
                verdict = {
                    "accepted": False,
                    "capability": {"feasible": False, "unsupported_ops": [], "error": str(exc)},
                    "oracle": {
                        "passed": False,
                        "cases_passed": 0,
                        "cases_total": len(spec.get("cases", [])),
                        "counterexamples": [{"error": f"static validation error: {exc}"}],
                    },
                    "lowering": None,
                    "cost": {"unit": profile.get("cost_model", {}).get("unit", ""), "total_cost": None},
                }

            if prog is not None and verdict["accepted"]:
                reasoner_cand = {
                    "candidate_index": len(candidates),
                    "member_name": reasoner.name,
                    "status": "accepted",
                    "rounds_used": 1,
                    "cost": verdict["cost"],
                    "lowering": verdict.get("lowering"),
                    "program": prog,
                    "attempts": [
                        {
                            "round": 0,
                            "feasible_claim": True,
                            "prediction": proposal.get("prediction", ""),
                            "verdict": verdict,
                        }
                    ],
                }
                winner = reasoner_cand
                final_status = "accepted"
                accepted_count = 1
                reasoner_outcome = {
                    "status": "accepted",
                    "cost": verdict["cost"],
                    "lowering": verdict.get("lowering"),
                }
            else:
                reasoner_outcome = {
                    "status": "rejected",
                    "verdict": verdict,
                }
                final_status = "rejected"

    if final_status == "accepted" and winner is not None and winner["program"] is not None:
        accepted_program = winner["program"]
        prog_json = json.dumps(program_to_dict(accepted_program), indent=2) + "\n"
        (out_dir / "program.json").write_text(prog_json, encoding="utf-8")
        (out_dir / "program.lir.txt").write_text(render_program_text(accepted_program), encoding="utf-8")
        prog_sha = sha256_bytes(prog_json.encode("utf-8"))
    else:
        prog_sha = None

    member_outcomes = [
        {
            "candidate_index": c["candidate_index"],
            "member_name": c["member_name"],
            "status": c["status"],
            "rounds_used": c["rounds_used"],
            "total_cost": c["cost"]["total_cost"] if c["cost"] else None,
            "unit": c["cost"]["unit"] if c["cost"] else None,
        }
        for c in candidates
    ]

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "task_id": spec["id"],
        "tier": spec.get("tier", 1),
        "target_id": profile["target_id"],
        "provider": "consortium",
        "spec_sha256": spec_sha,
        "capability_profile_sha256": profile_sha,
        "status": final_status,
        "verify_lowering": verify_lowering,
        "selected_member": winner["member_name"] if winner else None,
        "cost_spread": ranked["cost_spread"],
        "rounds_used": winner["rounds_used"] if winner else 0,
        "program_sha256": prog_sha,
        "cost": winner["cost"] if winner else None,
        "lowering": winner["lowering"] if winner else None,
        "raicl": raicl_meta,
        "consortium_agreement": {
            "members_total": len(candidates),
            "members_accepted": ranked["accepted_count"],
            "members_refused": refused_count,
            "members_rejected": rejected_count,
            "unanimous_refusal": unanimous_refusal,
            "member_outcomes": member_outcomes,
        },
        "reasoner_invoked": reasoner_invoked,
        "reasoner_name": reasoner.name if reasoner is not None else None,
        "reasoner_outcome": reasoner_outcome,
        "attempts": winner["attempts"] if winner else [],
    }
    (out_dir / "synthesis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
