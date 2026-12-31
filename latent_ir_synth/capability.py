"""Deterministic Capability Profile exporter from verified gadget inventories.

Reads a post-run entries.json (and companion run_manifest.json when present)
from gadget-discovery-harness and produces a capability_profile.json describing
which Latent IR operations the target can execute, the control-flow mechanism,
and target-specific cost weights.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

PROFILE_VERSION = "capability-profile/0.1"
ALL_IR_OPS = ("LOOP", "BRANCH", "MEM_LOAD", "MEM_STORE", "ARITH", "FAIL")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def _extract_contracts_by_status(entries_obj: dict) -> dict:
    buckets = {"bound": set(), "rejected": set(), "deferred": set(), "proposed": set()}
    for entry in entries_obj.get("entries", []):
        status = entry.get("status", "")
        contract = entry.get("contract", "")
        if status in buckets and contract:
            buckets[status].add(contract)
    return {k: sorted(v) for k, v in buckets.items()}


def _derive_control_flow(bound_contracts: list) -> str:
    bound = set(bound_contracts)
    if "MEMORY_CELL" not in bound:
        return "none"
    if "COMBINE_BITS" in bound:
        return "combine_bits"
    if "SELECT_ON_EQUAL" in bound:
        return "select_on_equal"
    return "none"


def _derive_supported_ir_ops(bound_contracts: list, cf_mechanism: str) -> list:
    bound = set(bound_contracts)
    ops = []
    if "MEMORY_CELL" in bound:
        ops.extend(["MEM_LOAD", "MEM_STORE"])
    if cf_mechanism in ("combine_bits", "select_on_equal"):
        ops.extend(["BRANCH", "LOOP", "ARITH", "FAIL"])
    return [op for op in ALL_IR_OPS if op in ops]


def _derive_cost_model(bound_contracts: list, cf_mechanism: str) -> dict:
    bound = set(bound_contracts)
    if cf_mechanism == "combine_bits":
        return {
            "unit": "bitmap_gates",
            "op_weights": {
                "MEM_LOAD": 1,
                "MEM_STORE": 1,
                "ARITH": 8,
                "BRANCH": 122,
                "LOOP": 397,
                "FAIL": 4,
            },
            "suppress_on_equal_bound": "SUPPRESS_ON_EQUAL" in bound,
            "notes": "Weights reflect Redis 7.2.12 bitmap lowering costs on standalone fixtures.",
        }
    if cf_mechanism == "select_on_equal":
        has_suppress = "SUPPRESS_ON_EQUAL" in bound
        branch_weight = 12 if has_suppress else 24
        return {
            "unit": "session_slots",
            "op_weights": {
                "MEM_LOAD": 1,
                "MEM_STORE": 1,
                "ARITH": 4,
                "BRANCH": branch_weight,
                "LOOP": 113,
                "FAIL": 2,
            },
            "suppress_on_equal_bound": has_suppress,
            "notes": (
                "Weights reflect Mosquitto 2.0.22 session-slot costs. "
                "Bound SUPPRESS_ON_EQUAL halves not-equal comparator slot count."
            ),
        }
    return {
        "unit": "register_transactions",
        "op_weights": {
            "MEM_LOAD": 1,
            "MEM_STORE": 1,
        },
        "suppress_on_equal_bound": False,
        "notes": "Memory-only target. Latent IR control flow and arithmetic are unsupported.",
    }


def build_capability_profile(
    entries_obj: dict,
    source_entries_sha256: str = "",
    manifest_obj: dict | None = None,
) -> dict:
    """Build a deterministic target capability profile from verified entries."""
    by_status = _extract_contracts_by_status(entries_obj)
    bound = by_status["bound"]
    cf_mechanism = _derive_control_flow(bound)
    supported_ops = _derive_supported_ir_ops(bound, cf_mechanism)
    cost_model = _derive_cost_model(bound, cf_mechanism)

    target_meta = entries_obj.get("target", {})
    if isinstance(target_meta, dict):
        target_name = target_meta.get("name", "unknown")
        target_version = target_meta.get("version", "")
    else:
        target_name = str(target_meta)
        target_version = ""

    contracts_sha = ""
    target_id = ""
    if manifest_obj:
        contracts_sha = manifest_obj.get("contracts_sha256", "")
        target_id = manifest_obj.get("target_id", "")

    return {
        "profile_version": PROFILE_VERSION,
        "target_id": target_id or target_name.lower().replace(" ", "_"),
        "target_name": target_name,
        "target_version": target_version,
        "contracts_sha256": contracts_sha,
        "source_entries_sha256": source_entries_sha256,
        "bound_contracts": bound,
        "rejected_contracts": by_status["rejected"],
        "deferred_contracts": by_status["deferred"],
        "control_flow_supported": cf_mechanism != "none",
        "control_flow_mechanism": cf_mechanism,
        "supported_ir_ops": supported_ops,
        "constraints": {
            "fixed_schedule_only": True,
            "requires_bounded_loops": True,
            "no_host_branching": True,
            "release_bound": "RELEASE" in bound,
        },
        "cost_model": cost_model,
    }


def export_capability_profile(entries_path: Path, out_path: Path, manifest_path: Path | None = None) -> dict:
    """Read entries.json (and optional run_manifest.json) and write capability_profile.json."""
    entries_path = Path(entries_path)
    entries_obj = json.loads(entries_path.read_text(encoding="utf-8"))
    manifest_obj = None
    if manifest_path is None:
        candidate = entries_path.parent / "run_manifest.json"
        if candidate.is_file():
            manifest_path = candidate
    if manifest_path is not None and Path(manifest_path).is_file():
        manifest_obj = json.loads(Path(manifest_path).read_text(encoding="utf-8"))

    profile = build_capability_profile(
        entries_obj,
        source_entries_sha256=sha256_file(entries_path),
        manifest_obj=manifest_obj,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    return profile
