"""Offline unit tests for standalone Hugging Face provider and consortium orchestration."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from latent_ir_synth.hf_providers import (
    HuggingFaceLocalProvider,
    build_provider_from_config,
    load_consortium_config,
)
from latent_ir_synth.pipeline import synthesize_consortium

ROOT = Path(__file__).resolve().parents[1]


def _json_response(feasible: bool, program: dict | None, reason: str = "test") -> str:
    payload = {
        "feasible": feasible,
        "reason": reason,
        "prediction": "PASS: ok" if feasible else "FAIL: infeasible",
        "program": program,
    }
    return "```json\n" + json.dumps(payload) + "\n```"


class HuggingFaceConsortiumTests(unittest.TestCase):
    def test_load_default_consortium_config(self):
        cfg = load_consortium_config(ROOT / "configs/hf_consortium.json")
        self.assertEqual(len(cfg["members"]), 3)
        model_ids = [m["model_id"] for m in cfg["members"]]
        self.assertIn("meta-llama/Llama-3.1-8B-Instruct", model_ids)
        self.assertIn("mistralai/Mistral-7B-Instruct-v0.3", model_ids)
        self.assertIn("Qwen/Qwen2.5-7B-Instruct", model_ids)
        self.assertEqual(cfg["reasoner"]["model_id"], "openai/gpt-oss-20b")

        # Building providers stays lazy and never imports torch or downloads weights.
        providers = [build_provider_from_config(m) for m in cfg["members"]]
        self.assertEqual(len(providers), 3)
        self.assertTrue(all(isinstance(p, HuggingFaceLocalProvider) for p in providers))

    def test_hf_local_provider_with_injected_generate_fn(self):
        spec = json.loads((ROOT / "benchmarks/publication_gate.json").read_text(encoding="utf-8"))
        profile = json.loads((ROOT / "profiles/redis.json").read_text(encoding="utf-8"))
        seen_prompts = []

        def _fake_gen(system_prompt: str, user_prompt: str) -> str:
            seen_prompts.append((system_prompt, user_prompt))
            return _json_response(True, spec["reference_program"], "generated locally")

        provider = HuggingFaceLocalProvider(
            model_id="Qwen/Qwen2.5-7B-Instruct",
            adapter_path="/tmp/fake-lora-adapter",
            generate_fn=_fake_gen,
        )
        self.assertIn("+lora(fake-lora-adapter)", provider.name)
        res = provider.generate(spec, profile)
        self.assertTrue(res["feasible"])
        self.assertEqual(res["program"]["name"], "publication_gate")
        self.assertEqual(len(seen_prompts), 1)
        self.assertIn("publication_gate", seen_prompts[0][1])

    def test_consortium_selects_lowest_cost_verified_member_without_calling_reasoner(self):
        spec = json.loads((ROOT / "benchmarks/publication_gate.json").read_text(encoding="utf-8"))
        branch_prog = spec["reference_program"]
        branchless_prog = {
            "name": "publication_gate_branchless",
            "regions": branch_prog["regions"],
            "locals": [],
            "body": [
                {
                    "kind": "store",
                    "region": "gate",
                    "index": {"kind": "const", "value": 0},
                    "value": {
                        "kind": "binop",
                        "op": "eq",
                        "left": {"kind": "load", "region": "coord", "index": {"kind": "const", "value": 0}},
                        "right": {"kind": "load", "region": "worker", "index": {"kind": "const", "value": 0}},
                    },
                }
            ],
        }
        wrong_prog = {
            "name": "wrong_gate",
            "regions": branch_prog["regions"],
            "locals": [],
            "body": [
                {
                    "kind": "store",
                    "region": "gate",
                    "index": {"kind": "const", "value": 0},
                    "value": {"kind": "const", "value": 0},
                }
            ],
        }

        llama = HuggingFaceLocalProvider(
            model_id="meta-llama/Llama-3.1-8B-Instruct",
            generate_fn=lambda s, u: _json_response(True, wrong_prog, "wrong"),
        )
        mistral = HuggingFaceLocalProvider(
            model_id="mistralai/Mistral-7B-Instruct-v0.3",
            generate_fn=lambda s, u: _json_response(True, branch_prog, "valid branch"),
        )
        qwen = HuggingFaceLocalProvider(
            model_id="Qwen/Qwen2.5-7B-Instruct",
            generate_fn=lambda s, u: _json_response(True, branchless_prog, "valid compact"),
        )
        reasoner_called = []
        reasoner = HuggingFaceLocalProvider(
            model_id="openai/gpt-oss-20b",
            generate_fn=lambda s, u: (reasoner_called.append(u) or _json_response(True, branch_prog)),
        )

        with tempfile.TemporaryDirectory() as tmp:
            m = synthesize_consortium(
                ROOT / "benchmarks/publication_gate.json",
                ROOT / "profiles/redis.json",
                Path(tmp) / "consortium_run",
                members=[llama, mistral, qwen],
                reasoner=reasoner,
                max_repair_rounds=0,
            )
            self.assertEqual(m["status"], "accepted")
            self.assertEqual(m["selected_member"], "hf_local:Qwen/Qwen2.5-7B-Instruct")
            self.assertEqual(m["cost"]["total_cost"], 11)
            self.assertEqual(m["cost_spread"]["max_cost"], 134)
            self.assertEqual(m["cost_spread"]["savings"], 123)
            self.assertFalse(m["reasoner_invoked"])
            self.assertEqual(len(reasoner_called), 0)
            self.assertEqual(m["consortium_agreement"]["members_accepted"], 2)
            self.assertEqual(m["consortium_agreement"]["members_rejected"], 1)

    def test_consortium_invokes_reasoner_on_disagreement_and_verifies_output(self):
        spec = json.loads((ROOT / "benchmarks/publication_gate.json").read_text(encoding="utf-8"))
        valid_prog = spec["reference_program"]
        wrong_prog = {
            "name": "wrong_gate",
            "regions": valid_prog["regions"],
            "locals": [],
            "body": [
                {
                    "kind": "store",
                    "region": "gate",
                    "index": {"kind": "const", "value": 0},
                    "value": {"kind": "const", "value": 0},
                }
            ],
        }

        m1 = HuggingFaceLocalProvider(
            model_id="meta-llama/Llama-3.1-8B-Instruct",
            generate_fn=lambda s, u: _json_response(True, wrong_prog, "wrong"),
        )
        m2 = HuggingFaceLocalProvider(
            model_id="mistralai/Mistral-7B-Instruct-v0.3",
            generate_fn=lambda s, u: _json_response(False, None, "mistaken refusal"),
        )
        seen_reasoner_prompts = []
        reasoner = HuggingFaceLocalProvider(
            model_id="openai/gpt-oss-20b",
            generate_fn=lambda s, u: (seen_reasoner_prompts.append(u) or _json_response(True, valid_prog, "reconciled")),
        )

        with tempfile.TemporaryDirectory() as tmp:
            m = synthesize_consortium(
                ROOT / "benchmarks/publication_gate.json",
                ROOT / "profiles/redis.json",
                Path(tmp) / "reconciled",
                members=[m1, m2],
                reasoner=reasoner,
                max_repair_rounds=0,
            )
            self.assertEqual(m["status"], "accepted")
            self.assertTrue(m["reasoner_invoked"])
            self.assertEqual(m["selected_member"], "hf_local:openai/gpt-oss-20b")
            self.assertEqual(len(seen_reasoner_prompts), 1)
            self.assertIn("consortium_member_outcomes", seen_reasoner_prompts[0])
            self.assertIn("mistaken refusal", seen_reasoner_prompts[0])

    def test_consortium_unanimous_refusal_on_modbus_skips_reasoner(self):
        refuse_fn = lambda s, u: _json_response(False, None, "Modbus lacks BRANCH")
        members = [
            HuggingFaceLocalProvider("meta-llama/Llama-3.1-8B-Instruct", generate_fn=refuse_fn),
            HuggingFaceLocalProvider("mistralai/Mistral-7B-Instruct-v0.3", generate_fn=refuse_fn),
            HuggingFaceLocalProvider("Qwen/Qwen2.5-7B-Instruct", generate_fn=refuse_fn),
        ]
        reasoner_called = []
        reasoner = HuggingFaceLocalProvider(
            "openai/gpt-oss-20b",
            generate_fn=lambda s, u: (reasoner_called.append(u) or _json_response(False, None)),
        )
        with tempfile.TemporaryDirectory() as tmp:
            m = synthesize_consortium(
                ROOT / "benchmarks/publication_gate.json",
                ROOT / "profiles/modbus.json",
                Path(tmp) / "modbus_refused",
                members=members,
                reasoner=reasoner,
                max_repair_rounds=0,
            )
            self.assertEqual(m["status"], "refused_infeasible")
            self.assertTrue(m["consortium_agreement"]["unanimous_refusal"])
            self.assertFalse(m["reasoner_invoked"])
            self.assertEqual(len(reasoner_called), 0)


if __name__ == "__main__":
    unittest.main()
