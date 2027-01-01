"""Capability-aware, verification-guided synthesis scaffold for Latent IR."""
from .capability import build_capability_profile, export_capability_profile
from .hf_providers import (
    HuggingFaceLocalProvider,
    build_provider_from_config,
    load_consortium_config,
)
from .live_verify import (
    LoweringPlan,
    LoweringUnsupportedError,
    MqttLiveBackend,
    RedisLiveBackend,
    verify_program_live,
)
from .pipeline import rank_candidates, synthesize_consortium, synthesize_task
from .program_io import program_from_dict, program_to_dict, render_program_text
from .retriever import ExemplarIndex, build_query_text
from .sft_export import export_sft_corpus
from .verifier import check_program, estimate_cost

__all__ = [
    "build_capability_profile",
    "export_capability_profile",
    "HuggingFaceLocalProvider",
    "build_provider_from_config",
    "load_consortium_config",
    "LoweringPlan",
    "LoweringUnsupportedError",
    "MqttLiveBackend",
    "RedisLiveBackend",
    "verify_program_live",
    "rank_candidates",
    "synthesize_consortium",
    "synthesize_task",
    "program_from_dict",
    "program_to_dict",
    "render_program_text",
    "ExemplarIndex",
    "build_query_text",
    "export_sft_corpus",
    "check_program",
    "estimate_cost",
]
