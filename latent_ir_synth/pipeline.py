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
from .prompts import SYNTH_SYSTEM_PROMPT, build_repair_user_prompt, build_synth_user_prompt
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


def synthesize_task(
    spec_path: Path,
    profile_path: Path,
    out_dir: Path,
    provider,
    max_repair_rounds: int = 3,
    few_shot_examples=None,
) -> dict:
    """Run the frozen five-step synthesis gate for one (benchmark, target) pair."""
    spec_path = Path(spec_path)
    profile_path = Path(profile_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    spec_sha = sha256_file(spec_path)
    profile_sha = sha256_file(profile_path)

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
                "oracle": {"passed": False, "cases_passed": 0, "cases_total": len(spec.get("cases", [])), "counterexamples": [{"error": f"static validation error: {exc}"}]},
                "cost": {"unit": profile.get("cost_model", {}).get("unit", ""), "total_cost": None},
            }
            attempts.append({"round": round_idx, "feasible_claim": True, "verdict": err_verdict})
            final_verdict = err_verdict
            if round_idx < max_repair_rounds:
                proposal = provider.repair(spec, profile, proposal["program"], err_verdict)
                continue
            final_status = "rejected"
            break

        verdict = check_program(prog, profile, spec)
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

    if accepted_program is not None:
        prog_json = json.dumps(program_to_dict(accepted_program), indent=2) + "\n"
        (out_dir / "program.json").write_text(prog_json, encoding="utf-8")
        (out_dir / "program.lir.txt").write_text(render_program_text(accepted_program), encoding="utf-8")
        prog_sha = sha256_bytes(prog_json.encode("utf-8"))
    else:
        prog_sha = None

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "task_id": spec["id"],
        "tier": spec.get("tier", 1),
        "target_id": profile["target_id"],
        "provider": provider.name,
        "spec_sha256": spec_sha,
        "capability_profile_sha256": profile_sha,
        "status": final_status,
        "rounds_used": len(attempts),
        "program_sha256": prog_sha,
        "cost": final_verdict["cost"] if final_verdict else None,
        "attempts": attempts,
    }
    (out_dir / "synthesis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
