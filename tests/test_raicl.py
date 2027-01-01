"""Offline unit tests for the RAICL exemplar index and cross-domain retriever."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from latent_ir_synth.hf_providers import HuggingFaceLocalProvider
from latent_ir_synth.pipeline import synthesize_consortium, synthesize_task
from latent_ir_synth.retriever import ExemplarIndex

ROOT = Path(__file__).resolve().parents[1]


def _json_response(feasible: bool, program: dict | None, reason: str = "test") -> str:
    return "```json\n" + json.dumps(
        {
            "feasible": feasible,
            "reason": reason,
            "prediction": "PASS: ok" if feasible else "FAIL: infeasible",
            "program": program,
        }
    ) + "\n```"


class RaiclRetrieverTests(unittest.TestCase):
    def test_build_save_load_and_deduplicate_index_from_recorded_runs(self):
        run_dirs = [
            ROOT / "runs_live_sonnet",
            ROOT / "runs_live_gpt",
            ROOT / "runs_replay_lowering_mqtt",
        ]
        index = ExemplarIndex.from_run_dirs(
            run_dirs,
            benchmarks_dir=ROOT / "benchmarks",
            profiles_dir=ROOT / "profiles",
            backend="tfidf",
        )
        self.assertGreaterEqual(len(index.exemplars), 10)
        ids = [ex["exemplar_id"] for ex in index.exemplars]
        # Deduplicated by (target_id, task_id)
        self.assertEqual(len(ids), len(set(ids)))
        # Live-verified Redis exemplars are flagged
        redis_pub = next(ex for ex in index.exemplars if ex["exemplar_id"] == "redis__publication_gate")
        self.assertTrue(redis_pub["live_verified"])
        self.assertEqual(redis_pub["status"], "accepted")
        self.assertIsNotNone(redis_pub["program"])

        with tempfile.TemporaryDirectory() as tmp:
            idx_path = index.save(Path(tmp) / "exemplar_index.json")
            reloaded = ExemplarIndex.load(idx_path, backend="tfidf")
            self.assertEqual(len(reloaded.exemplars), len(index.exemplars))
            self.assertEqual(reloaded.backend, "tfidf")

    def test_retrieve_enforces_same_task_and_cross_target_leakage_controls(self):
        index = ExemplarIndex.from_run_dirs(
            [ROOT / "runs_live_sonnet", ROOT / "runs_replay_lowering_mqtt"],
            benchmarks_dir=ROOT / "benchmarks",
            profiles_dir=ROOT / "profiles",
            backend="tfidf",
        )
        spec = json.loads((ROOT / "benchmarks/publication_gate.json").read_text(encoding="utf-8"))
        mqtt_profile = json.loads((ROOT / "profiles/mqtt.json").read_text(encoding="utf-8"))

        # Same-task exclusion prevents leaking publication_gate itself
        hits = index.retrieve(spec, mqtt_profile, k=3, exclude_same_task=True, cross_target_only=False)
        self.assertEqual(len(hits), 3)
        self.assertTrue(all(h["task_id"] != "publication_gate" for h in hits))
        self.assertGreater(hits[0]["similarity"], 0.0)

        # Cross-target transfer excludes every mqtt exemplar
        cross_hits = index.retrieve(spec, mqtt_profile, k=3, exclude_same_task=True, cross_target_only=True)
        self.assertEqual(len(cross_hits), 3)
        self.assertTrue(all(h["target_id"] != "mqtt" for h in cross_hits))
        self.assertTrue(all(h["task_id"] != "publication_gate" for h in cross_hits))

    def test_raicl_injects_exemplars_into_prompts_and_manifests(self):
        index = ExemplarIndex.from_run_dirs(
            [ROOT / "runs_live_sonnet"],
            benchmarks_dir=ROOT / "benchmarks",
            profiles_dir=ROOT / "profiles",
            backend="tfidf",
        )
        spec = json.loads((ROOT / "benchmarks/publication_gate.json").read_text(encoding="utf-8"))
        seen_prompts = []

        def _fake_gen(system_prompt: str, user_prompt: str) -> str:
            seen_prompts.append(user_prompt)
            return _json_response(True, spec["reference_program"], "ok")

        provider = HuggingFaceLocalProvider("Qwen/Qwen2.5-7B-Instruct", generate_fn=_fake_gen)

        with tempfile.TemporaryDirectory() as tmp:
            m_single = synthesize_task(
                ROOT / "benchmarks/publication_gate.json",
                ROOT / "profiles/mqtt.json",
                Path(tmp) / "single",
                provider,
                max_repair_rounds=0,
                retriever=index,
                raicl_k=2,
                raicl_cross_target=True,
            )
            self.assertEqual(m_single["status"], "accepted")
            self.assertIsNotNone(m_single["raicl"])
            self.assertTrue(m_single["raicl"]["enabled"])
            self.assertEqual(m_single["raicl"]["backend"], "tfidf")
            self.assertTrue(m_single["raicl"]["cross_target_only"])
            self.assertEqual(len(m_single["raicl"]["retrieved"]), 2)
            self.assertIn("few_shot_examples", seen_prompts[0])
            self.assertNotIn('"task_id": "publication_gate",\n      "tier": 1,\n      "similarity"', seen_prompts[0])

            m_cons = synthesize_consortium(
                ROOT / "benchmarks/publication_gate.json",
                ROOT / "profiles/mqtt.json",
                Path(tmp) / "consortium",
                members=[
                    HuggingFaceLocalProvider("mistralai/Mistral-7B-Instruct-v0.3", generate_fn=_fake_gen),
                    HuggingFaceLocalProvider("Qwen/Qwen2.5-7B-Instruct", generate_fn=_fake_gen),
                ],
                max_repair_rounds=0,
                retriever=index,
                raicl_k=2,
                raicl_cross_target=True,
            )
            self.assertEqual(m_cons["status"], "accepted")
            self.assertIsNotNone(m_cons["raicl"])
            self.assertEqual(len(m_cons["raicl"]["retrieved"]), 2)


if __name__ == "__main__":
    unittest.main()
