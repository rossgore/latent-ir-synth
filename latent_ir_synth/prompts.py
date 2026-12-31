"""Prompts for capability-aware Latent IR program synthesis and counterexample repair."""
import json

SYNTH_SYSTEM_PROMPT = """You are a conservative systems researcher synthesizing verified Latent IR programs.

Latent IR rules:
1. Values are 32-bit two's-complement integers. Memory consists of named byte regions with roles: input, output, const, scratch.
2. Allowed expression kinds: const, var, load, binop.
   Allowed binop ops: add, sub, mul, and, or, xor, shl, shr_u, eq, ne, lt_s, lt_u, gt_u, ge_u.
3. Allowed statement kinds: set, store, loop, branch, fail.
   - LOOP(var, count, body): count evaluated once; negative count aborts with code 1; loop var is fresh and immutable.
   - BRANCH(cond, then, orelse): cond must be 0 or 1; any other value aborts with code 2.
   - FAIL(code): aborts with integer code >= 100 without rolling back prior stores.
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
    return (
        "The previous Latent IR candidate failed deterministic verification. "
        "Repair the program using the exact counterexamples below, or return feasible=false if unsupported. "
        "Return strict JSON only.\n\n"
        + json.dumps(payload, indent=2)
    )
