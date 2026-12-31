"""Capability-aware, verification-guided synthesis scaffold for Latent IR."""
from .capability import build_capability_profile, export_capability_profile
from .live_verify import (
    LoweringPlan,
    LoweringUnsupportedError,
    MqttLiveBackend,
    RedisLiveBackend,
    verify_program_live,
)
from .pipeline import rank_candidates, synthesize_task
from .program_io import program_from_dict, program_to_dict, render_program_text
from .verifier import check_program, estimate_cost

__all__ = [
    "build_capability_profile",
    "export_capability_profile",
    "LoweringPlan",
    "LoweringUnsupportedError",
    "MqttLiveBackend",
    "RedisLiveBackend",
    "verify_program_live",
    "rank_candidates",
    "synthesize_task",
    "program_from_dict",
    "program_to_dict",
    "render_program_text",
    "check_program",
    "estimate_cost",
]
