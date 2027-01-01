"""Offline unit tests for verified SFT/QLoRA corpus export and dry-run training validation."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from latent_ir_synth.sft_export import export_sft_corpus

ROOT = Path(__file__).resolve().parents[1]


class SftExportTests(unittest.TestCase):
    def test_export_sft_corpus_reverified_with_holdout_target_and_dry_run_trainer(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "sft_out"
            manifest = export_sft_corpus(
                [
                    ROOT / "runs_live_sonnet",
                    ROOT / "runs_live_gpt",
                    ROOT / "runs_replay_lowering_mqtt",
                ],
                benchmarks_dir=ROOT / "benchmarks",
                profiles_dir=ROOT / "profiles",
                out_dir=out_dir,
                holdout_target="mqtt",
                reverify=True,
            )
            self.assertEqual(manifest["holdout_target"], "mqtt")
            self.assertTrue(manifest["reverified"])
            self.assertEqual(manifest["total_records"], 21)
            self.assertEqual(manifest["train_records"], 14)
            self.assertEqual(manifest["eval_records"], 7)
            self.assertEqual(manifest["counts_by_type"]["synthesis"], 15)
            self.assertEqual(manifest["counts_by_type"]["refusal"], 6)

            train_lines = [json.loads(x) for x in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            eval_lines = [json.loads(x) for x in (out_dir / "eval.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]

            # Zero MQTT leakage into train.jsonl; 100% MQTT in eval.jsonl
            self.assertTrue(all(r["metadata"]["target_id"] != "mqtt" for r in train_lines))
            self.assertTrue(all(r["metadata"]["target_id"] == "mqtt" for r in eval_lines))

            # Every assistant response parses as strict JSON with feasible/reason/prediction/program
            for rec in train_lines + eval_lines:
                self.assertEqual([m["role"] for m in rec["messages"]], ["system", "user", "assistant"])
                assistant_obj = json.loads(rec["messages"][2]["content"])
                self.assertIn("feasible", assistant_obj)
                self.assertIn("program", assistant_obj)
                if rec["metadata"]["record_type"] == "synthesis":
                    self.assertTrue(assistant_obj["feasible"])
                    self.assertIsNotNone(assistant_obj["program"])
                else:
                    self.assertFalse(assistant_obj["feasible"])
                    self.assertIsNone(assistant_obj["program"])

            # Verify scripts/train_qlora.py --dry-run validates the exported JSONL cleanly
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/train_qlora.py"),
                    "--model-id",
                    "Qwen/Qwen2.5-7B-Instruct",
                    "--train-jsonl",
                    str(out_dir / "train.jsonl"),
                    "--eval-jsonl",
                    str(out_dir / "eval.jsonl"),
                    "--output-dir",
                    str(Path(tmp) / "adapter_out"),
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            dry = json.loads(proc.stdout)
            self.assertTrue(dry["dry_run"])
            self.assertEqual(dry["config"]["train_records"], 14)
            self.assertEqual(dry["config"]["eval_records"], 7)

    def test_live_verified_only_filter_excludes_unverified_programs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "sft_live_only"
            manifest = export_sft_corpus(
                [ROOT / "runs_live_sonnet", ROOT / "runs_replay_lowering_mqtt"],
                benchmarks_dir=ROOT / "benchmarks",
                profiles_dir=ROOT / "profiles",
                out_dir=out_dir,
                live_verified_only=True,
                reverify=True,
            )
            train_lines = [json.loads(x) for x in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            synth_records = [r for r in train_lines if r["metadata"]["record_type"] == "synthesis"]
            self.assertGreaterEqual(len(synth_records), 9)
            self.assertTrue(all(r["metadata"]["live_verified"] for r in synth_records))


if __name__ == "__main__":
    unittest.main()
