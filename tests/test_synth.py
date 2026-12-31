"""Unit tests for the capability profile exporter and Latent IR synthesis scaffold."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
HARNESS_ROOT = ROOT.parent / "gadget-discovery-harness"
sys.path.insert(0, str(ROOT))

from latent_ir_synth.capability import export_capability_profile
from latent_ir_synth.pipeline import ReplayProvider, synthesize_task
from latent_ir_synth.program_io import program_from_dict, program_to_dict, render_program_text
from latent_ir_synth.verifier import check_program


class CapabilityAndSynthTests(unittest.TestCase):
    def test_export_profiles_from_verified_harness_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mqtt = export_capability_profile(HARNESS_ROOT / "runs/mqtt/entries.json", tmp_dir / "mqtt.json")
            redis = export_capability_profile(HARNESS_ROOT / "runs/redis/entries.json", tmp_dir / "redis.json")
            modbus = export_capability_profile(HARNESS_ROOT / "runs/modbus/entries.json", tmp_dir / "modbus.json")

            self.assertTrue(mqtt["control_flow_supported"])
            self.assertEqual(mqtt["control_flow_mechanism"], "select_on_equal")
            self.assertIn("BRANCH", mqtt["supported_ir_ops"])
            self.assertTrue(mqtt["cost_model"]["suppress_on_equal_bound"])

            self.assertTrue(redis["control_flow_supported"])
            self.assertEqual(redis["control_flow_mechanism"], "combine_bits")
            self.assertIn("LOOP", redis["supported_ir_ops"])

            self.assertFalse(modbus["control_flow_supported"])
            self.assertEqual(modbus["control_flow_mechanism"], "none")
            self.assertEqual(modbus["supported_ir_ops"], ["MEM_LOAD", "MEM_STORE"])

    def test_program_json_round_trip_and_text_render(self):
        spec = json.loads((ROOT / "benchmarks/publication_gate.json").read_text(encoding="utf-8"))
        prog = program_from_dict(spec["reference_program"])
        rt = program_from_dict(program_to_dict(prog))
        self.assertEqual(prog, rt)
        rendered = render_program_text(prog)
        self.assertIn("PROGRAM publication_gate", rendered)
        self.assertIn("BRANCH", rendered)

    def test_capability_gate_accepts_mqtt_redis_and_refuses_modbus_control_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mqtt_p = tmp_dir / "mqtt.json"
            redis_p = tmp_dir / "redis.json"
            modbus_p = tmp_dir / "modbus.json"
            export_capability_profile(HARNESS_ROOT / "runs/mqtt/entries.json", mqtt_p)
            export_capability_profile(HARNESS_ROOT / "runs/redis/entries.json", redis_p)
            export_capability_profile(HARNESS_ROOT / "runs/modbus/entries.json", modbus_p)

            provider = ReplayProvider()
            for spec_name in (
                "branch_select.json",
                "bounded_loop_sum.json",
                "fail_no_rollback.json",
                "publication_gate.json",
                "threshold_sentinel.json",
                "multiparty_approval.json",
            ):
                spec_p = ROOT / "benchmarks" / spec_name
                m_mqtt = synthesize_task(spec_p, mqtt_p, tmp_dir / f"mqtt_{spec_name}", provider)
                m_redis = synthesize_task(spec_p, redis_p, tmp_dir / f"redis_{spec_name}", provider)
                m_modbus = synthesize_task(spec_p, modbus_p, tmp_dir / f"modbus_{spec_name}", provider)

                self.assertEqual(m_mqtt["status"], "accepted", spec_name)
                self.assertEqual(m_redis["status"], "accepted", spec_name)
                self.assertEqual(m_modbus["status"], "refused_capability_gate", spec_name)

            mem_spec = ROOT / "benchmarks/memory_copy.json"
            m_modbus_mem = synthesize_task(mem_spec, modbus_p, tmp_dir / "modbus_mem", provider)
            self.assertEqual(m_modbus_mem["status"], "accepted")

    def test_oracle_returns_structured_counterexample_on_wrong_program(self):
        spec = json.loads((ROOT / "benchmarks/branch_select.json").read_text(encoding="utf-8"))
        bad_prog_dict = json.loads(json.dumps(spec["reference_program"]))
        bad_prog_dict["body"][0]["then"][0]["value"]["value"] = 99
        prog = program_from_dict(bad_prog_dict)

        profile = {
            "target_id": "mqtt",
            "supported_ir_ops": ["LOOP", "BRANCH", "MEM_LOAD", "MEM_STORE", "ARITH", "FAIL"],
            "cost_model": {"unit": "session_slots", "op_weights": {"BRANCH": 12, "MEM_LOAD": 1, "MEM_STORE": 1}},
        }
        verdict = check_program(prog, profile, spec)
        self.assertFalse(verdict["accepted"])
        self.assertFalse(verdict["oracle"]["passed"])
        self.assertEqual(len(verdict["oracle"]["counterexamples"]), 1)
        ce = verdict["oracle"]["counterexamples"][0]
        self.assertEqual(ce["case_id"], "true_branch")
        self.assertEqual(ce["region_diffs"]["out"]["expected_hex"], "2a")
        self.assertEqual(ce["region_diffs"]["out"]["actual_hex"], "63")

    def test_cost_guided_ranking_selects_lowest_cost_verified_program(self):
        spec = json.loads((ROOT / "benchmarks/multiparty_approval.json").read_text(encoding="utf-8"))
        compact_prog = spec["reference_program"]

        # Valid but higher-cost candidate: adds a redundant dummy branch before the real branch.
        expensive_prog = json.loads(json.dumps(compact_prog))
        expensive_prog["body"].insert(
            0,
            {
                "kind": "branch",
                "cond": {"kind": "const", "value": 1},
                "then": [],
                "orelse": [],
            },
        )

        # Cheap but invalid candidate: always stores 0 (fails oracle on >=2 votes).
        broken_cheap_prog = {
            "name": "broken_cheap",
            "regions": compact_prog["regions"],
            "locals": [],
            "body": [
                {
                    "kind": "store",
                    "region": "approved",
                    "index": {"kind": "const", "value": 0},
                    "value": {"kind": "const", "value": 0},
                }
            ],
        }

        class _SequenceProvider:
            name = "offline-multi"

            def __init__(self, progs):
                self._progs = list(progs)
                self._idx = 0

            def generate(self, spec, capability_profile, few_shot_examples=None):
                p = self._progs[self._idx]
                self._idx += 1
                return {"feasible": True, "reason": "test", "prediction": "PASS: test", "program": p}

            def repair(self, spec, capability_profile, prior_program, verdict):
                return {"feasible": True, "reason": "keep", "prediction": "PASS: keep", "program": prior_program}

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mqtt_p = tmp_dir / "mqtt.json"
            export_capability_profile(HARNESS_ROOT / "runs/mqtt/entries.json", mqtt_p)
            provider = _SequenceProvider([expensive_prog, broken_cheap_prog, compact_prog])
            m = synthesize_task(
                ROOT / "benchmarks/multiparty_approval.json",
                mqtt_p,
                tmp_dir / "ranked",
                provider,
                max_repair_rounds=0,
                num_candidates=3,
            )
            self.assertEqual(m["status"], "accepted")
            self.assertEqual(m["num_candidates"], 3)
            self.assertEqual(m["accepted_candidates"], 2)
            self.assertEqual(m["selected_candidate_index"], 2)
            self.assertEqual(m["cost"]["total_cost"], 29)
            self.assertEqual(m["cost_spread"]["min_cost"], 29)
            self.assertEqual(m["cost_spread"]["max_cost"], 41)
            self.assertEqual(m["cost_spread"]["savings"], 12)

    def test_cost_guided_ranking_is_target_aware_between_mqtt_and_redis(self):
        # Two oracle-equivalent programs for publication_gate:
        # Candidate A uses BRANCH (12 slots on MQTT, 122 gates on Redis).
        # Candidate B avoids BRANCH via direct store of (eq coord[0] worker[0]) (1 ARITH: 4 slots on MQTT, 8 gates on Redis).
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

        class _TwoCandidateProvider:
            name = "offline-two"

            def __init__(self):
                self._i = 0

            def generate(self, spec, capability_profile, few_shot_examples=None):
                p = branch_prog if self._i % 2 == 0 else branchless_prog
                self._i += 1
                return {"feasible": True, "reason": "test", "prediction": "PASS: test", "program": p}

            def repair(self, spec, capability_profile, prior_program, verdict):
                return {"feasible": True, "reason": "keep", "prediction": "PASS: keep", "program": prior_program}

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            redis_p = tmp_dir / "redis.json"
            export_capability_profile(HARNESS_ROOT / "runs/redis/entries.json", redis_p)
            m_redis = synthesize_task(
                ROOT / "benchmarks/publication_gate.json",
                redis_p,
                tmp_dir / "redis_ranked",
                _TwoCandidateProvider(),
                max_repair_rounds=0,
                num_candidates=2,
            )
            self.assertEqual(m_redis["status"], "accepted")
            self.assertEqual(m_redis["selected_candidate_index"], 1)
            self.assertEqual(m_redis["cost"]["total_cost"], 11)
            self.assertEqual(m_redis["cost_spread"]["max_cost"], 134)
            self.assertEqual(m_redis["cost_spread"]["savings"], 123)


if __name__ == "__main__":
    unittest.main()
