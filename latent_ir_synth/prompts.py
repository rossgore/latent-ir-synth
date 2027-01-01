"""Prompts for capability-aware Latent IR program synthesis and counterexample repair."""
from __future__ import annotations
import json

SYNTH_SYSTEM_PROMPT = """You are a conservative systems researcher synthesizing verified Latent IR programs.

Latent IR rules:
1. Values are 32-bit two's-complement integers. Memory consists of named byte regions with roles: input, output, const, scratch.
2. Exact expression JSON shapes:
   - {"kind": "const", "value": <int>}
   - {"kind": "var", "name": "<var_name>"}
   - {"kind": "load", "region": "<region_name>", "index": <expr>}
   - {"kind": "binop", "op": "<op>", "left": <expr>, "right": <expr>}
     Allowed binop ops: add, sub, mul, and, or, xor, shl, shr_u, eq, ne, lt_s, lt_u, gt_u, ge_u.
3. Exact statement JSON shapes:
   - {"kind": "set", "var": "<local_name>", "value": <expr>}
   - {"kind": "store", "region": "<region_name>", "index": <expr>, "value": <expr>}
   - {"kind": "loop", "var": "<fresh_loop_var>", "count": <expr>, "body": [<stmt>, ...]}
     (count evaluated once; negative count aborts with code 1; loop var is fresh and immutable)
   - {"kind": "branch", "cond": <expr>, "then": [<stmt>, ...], "orelse": [<stmt>, ...]}
     (cond must be 0 or 1; any other value aborts with code 2)
   - {"kind": "fail", "code": <int >= 100>}
     (aborts without rolling back prior stores)
4. Respect the target capability profile strictly. If the task cannot be expressed using only supported_ir_ops, set "feasible": false, "program": null, and explain why in "reason".
5. Return strict JSON matching:
{
  "feasible": true,
  "reason": "<one sentence explaining feasibility or refusal>",
  "prediction": "PASS: <one sentence predicting oracle outcome and cost>",
  "program": {
    "name": "<program_name>",
    "regions": [{"name": "...", "size": 1, "role": "input|output|const|scratch", "init_hex": null}],
    "locals": [],
    "body": []
  }
}
"""


def build_synth_user_prompt(spec: dict, capability_profile: dict, few_shot_examples: list | None = None) -> str:
    payload = {
        "task_id": spec["id"],
        "description": spec["description"],
        "required_regions": spec.get("required_regions", []),
        "cases": spec.get("cases", []),
        "target_capability_profile": {
            "target_name": capability_profile["target_name"],
            "control_flow_supported": capability_profile["control_flow_supported"],
            "control_flow_mechanism": capability_profile["control_flow_mechanism"],
            "supported_ir_ops": capability_profile["supported_ir_ops"],
            "cost_model": capability_profile["cost_model"],
        },
    }
    if few_shot_examples:
        payload["few_shot_examples"] = few_shot_examples
    return (
        "Synthesize a Latent IR program for the following task and target capability profile. "
        "Return strict JSON only.\n\n"
        + json.dumps(payload, indent=2)
    )


def build_repair_user_prompt(spec: dict, capability_profile: dict, prior_program: dict, verdict: dict) -> str:
    payload = {
        "task_id": spec["id"],
        "prior_program": prior_program,
        "capability_check": verdict["capability"],
        "counterexamples": verdict["oracle"]["counterexamples"][:3],
        "supported_ir_ops": capability_profile["supported_ir_ops"],
    }
    lowering = verdict.get("lowering")
    if lowering and lowering.get("checked") and not lowering.get("supported", True):
        payload["lowering_check"] = {
            "supported": False,
            "error": lowering.get("error"),
            "repair_hint": lowering.get("hint"),
        }
    return (
        "The previous Latent IR candidate failed deterministic verification. "
        "Repair the program using the exact counterexamples and lowering_check diagnostics below, "
        "or return feasible=false if unsupported. "
        "Return strict JSON only.\n\n"
        + json.dumps(payload, indent=2)
    )


def build_consortium_reasoning_prompt(
    spec: dict,
    capability_profile: dict,
    member_results: list,
) -> str:
    """Build a prompt for the consortium reasoning layer to reconcile failed or disagreeing members."""
    summarized = []
    for res in member_results:
        last_attempt = res["attempts"][-1] if res.get("attempts") else {}
        verdict = last_attempt.get("verdict") or {}
        oracle = verdict.get("oracle") or {}
        lowering = verdict.get("lowering") or {}
        summarized.append(
            {
                "member": res.get("member_name", f"member_{res.get('candidate_index', 0)}"),
                "status": res.get("status"),
                "rounds_used": res.get("rounds_used", 0),
                "reason": last_attempt.get("reason", ""),
                "counterexamples": oracle.get("counterexamples", [])[:2],
                "lowering_error": lowering.get("error"),
                "lowering_hint": lowering.get("hint"),
            }
        )
    payload = {
        "task_id": spec["id"],
        "description": spec["description"],
        "required_regions": spec.get("required_regions", []),
        "cases": spec.get("cases", []),
        "target_capability_profile": {
            "target_name": capability_profile["target_name"],
            "control_flow_supported": capability_profile["control_flow_supported"],
            "control_flow_mechanism": capability_profile["control_flow_mechanism"],
            "supported_ir_ops": capability_profile["supported_ir_ops"],
            "cost_model": capability_profile["cost_model"],
        },
        "consortium_member_outcomes": summarized,
    }
    return (
        "You are the reasoning layer for a multi-model Latent IR synthesis consortium. "
        "None of the individual members produced a verified program, or the members disagreed on feasibility. "
        "Review their outcomes, counterexamples, and lowering diagnostics below. "
        "Synthesize one repaired Latent IR program that passes all cases and capability constraints, "
        "or return feasible=false with a clear reason if the target cannot support the task. "
        "Return strict JSON only.\n\n"
        + json.dumps(payload, indent=2)
    )
