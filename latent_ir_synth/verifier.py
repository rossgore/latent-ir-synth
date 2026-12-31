"""Deterministic static, capability, oracle, and cost verification for Latent IR."""
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _cand in (_REPO_ROOT.parent / "latent-ir", _REPO_ROOT / "vendor"):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from latent_ir.ir import BinOp, Branch, Fail, Load, Loop, Program, Set, Store, requirements
from latent_ir.ir_interpreter import execute


def count_ir_ops(program: Program) -> dict:
    """Count AST occurrences of each Latent IR operation category."""
    counts = {op: 0 for op in ("LOOP", "BRANCH", "MEM_LOAD", "MEM_STORE", "ARITH", "FAIL")}

    def walk_expr(e):
        if isinstance(e, Load):
            counts["MEM_LOAD"] += 1
            walk_expr(e.index)
        elif isinstance(e, BinOp):
            counts["ARITH"] += 1
            walk_expr(e.left)
            walk_expr(e.right)

    def walk_stmts(stmts):
        for s in stmts:
            if isinstance(s, Set):
                walk_expr(s.value)
            elif isinstance(s, Store):
                counts["MEM_STORE"] += 1
                walk_expr(s.index)
                walk_expr(s.value)
            elif isinstance(s, Loop):
                counts["LOOP"] += 1
                walk_expr(s.count)
                walk_stmts(s.body)
            elif isinstance(s, Branch):
                counts["BRANCH"] += 1
                walk_expr(s.cond)
                walk_stmts(s.then)
                walk_stmts(s.orelse)
            elif isinstance(s, Fail):
                counts["FAIL"] += 1

    walk_stmts(program.body)
    return counts


def estimate_cost(program: Program, capability_profile: dict) -> dict:
    """Compute target-weighted static cost estimate from capability_profile.json."""
    counts = count_ir_ops(program)
    cost_model = capability_profile.get("cost_model", {})
    weights = cost_model.get("op_weights", {})
    unit = cost_model.get("unit", "abstract_units")

    breakdown = {}
    total = 0
    for op, n in counts.items():
        if n == 0:
            continue
        w = weights.get(op)
        if w is None:
            breakdown[op] = {"count": n, "weight": None, "subtotal": None}
        else:
            sub = n * w
            breakdown[op] = {"count": n, "weight": w, "subtotal": sub}
            total += sub
    return {"unit": unit, "total_cost": total, "op_counts": counts, "breakdown": breakdown}


def check_capability(program: Program, capability_profile: dict) -> dict:
    """Verify every required IR operation is supported by capability_profile.json."""
    req_ops = list(requirements(program))
    supported = set(capability_profile.get("supported_ir_ops", []))
    unsupported = [op for op in req_ops if op not in supported]
    return {
        "feasible": len(unsupported) == 0,
        "required_ops": req_ops,
        "supported_ops": sorted(supported),
        "unsupported_ops": unsupported,
    }


def check_oracle(program: Program, spec: dict) -> dict:
    """Execute program on the Latent IR reference interpreter across all spec cases."""
    cases = spec.get("cases", [])
    counterexamples = []
    passed = 0

    for idx, case in enumerate(cases):
        case_id = case.get("id", f"case_{idx}")
        inputs = {k: bytes.fromhex(v) for k, v in case.get("inputs_hex", {}).items()}
        expected_status = int(case.get("expected_status", 0))
        expected_regions = case.get("expected_regions_hex", {})

        try:
            actual_status, memory = execute(program, inputs)
        except Exception as exc:
            counterexamples.append(
                {
                    "case_id": case_id,
                    "inputs_hex": case.get("inputs_hex", {}),
                    "error": f"runtime setup error: {exc}",
                }
            )
            continue

        region_diffs = {}
        for rname, exp_hex in expected_regions.items():
            actual_hex = memory[rname].hex() if rname in memory else None
            if actual_hex != exp_hex.lower():
                region_diffs[rname] = {"expected_hex": exp_hex.lower(), "actual_hex": actual_hex}

        if actual_status != expected_status or region_diffs:
            counterexamples.append(
                {
                    "case_id": case_id,
                    "inputs_hex": case.get("inputs_hex", {}),
                    "expected_status": expected_status,
                    "actual_status": actual_status,
                    "region_diffs": region_diffs,
                }
            )
        else:
            passed += 1

    return {
        "passed": len(counterexamples) == 0,
        "cases_passed": passed,
        "cases_total": len(cases),
        "counterexamples": counterexamples,
    }


def _lowering_repair_hint(reason: str) -> str:
    low = reason.lower()
    if "loop count may exceed" in low:
        return (
            "Add an explicit branch before the loop that aborts with fail(code >= 100) "
            "when the loop count exceeds the allowed bound."
        )
    if "one worker byte only" in low:
        return (
            "Rewrite multi-byte conditions as nested branches where each branch condition "
            "depends on at most one input byte at a time."
        )
    if "stored value may not depend on worker data" in low:
        return (
            "Store constant or coordinator-derived bytes in output regions, selecting among "
            "them via branches on worker bytes."
        )
    if "slot layout depends on coordinator data" in low:
        return "Keep branch structure and slot projections independent of coordinator byte values."
    return "Rewrite the program to satisfy the target backend lowering constraint."


def check_lowering(program: Program, capability_profile: dict, spec: dict) -> dict:
    """Run static backend lowering check without launching a live daemon."""
    from .live_verify import LoweringUnsupportedError, get_live_backend

    target_id = capability_profile.get("target_id") or capability_profile.get("target_name", "")
    try:
        backend = get_live_backend(target_id)
    except LoweringUnsupportedError:
        return {
            "checked": False,
            "supported": True,
            "unit": None,
            "primitive_count": None,
            "error": None,
            "hint": None,
        }

    try:
        plan = backend.lower(program, spec)
    except FileNotFoundError:
        return {
            "checked": False,
            "supported": True,
            "unit": None,
            "primitive_count": None,
            "error": None,
            "hint": None,
        }
    except LoweringUnsupportedError as exc:
        msg = str(exc)
        return {
            "checked": True,
            "supported": False,
            "unit": None,
            "primitive_count": None,
            "error": msg,
            "hint": _lowering_repair_hint(msg),
        }

    return {
        "checked": True,
        "supported": True,
        "unit": plan.unit,
        "primitive_count": plan.primitive_count,
        "error": None,
        "hint": None,
    }


def check_program(
    program: Program,
    capability_profile: dict,
    spec: dict,
    verify_lowering: bool = False,
) -> dict:
    """Run full deterministic gate: capability check, oracle check, lowering check, and cost estimate."""
    cap = check_capability(program, capability_profile)
    oracle = check_oracle(program, spec)
    cost = estimate_cost(program, capability_profile)
    lowering = None
    accepted = cap["feasible"] and oracle["passed"]
    if verify_lowering and accepted:
        lowering = check_lowering(program, capability_profile, spec)
        if lowering["checked"] and not lowering["supported"]:
            accepted = False
    return {
        "accepted": accepted,
        "capability": cap,
        "oracle": oracle,
        "lowering": lowering,
        "cost": cost,
    }
