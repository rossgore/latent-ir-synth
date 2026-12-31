"""Unit and live-target tests for latent_ir_synth.live_verify."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from latent_ir_synth.live_verify import (
    MqttLiveBackend,
    ONE_WIRE,
    RedisLiveBackend,
    ZERO_WIRE,
    infer_mqtt_ownership,
    verify_program_live,
)
from latent_ir_synth.pipeline import synthesize_task
from latent_ir_synth.program_io import program_from_dict
from latent_ir_synth.prompts import build_repair_user_prompt
from latent_ir.ir_interpreter import execute as ref_execute

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = sorted((ROOT / "benchmarks").glob("*.json"))


def _simulate_redis_circuit(plan, inputs):
    """Pure-Python BITOP simulator so Redis lowering is tested even without redis-server."""
    circuit = plan.payload
    store = {ZERO_WIRE: 0, ONE_WIRE: 1}
    reg_sizes = {name: size for name, size, _, _ in circuit.regions}
    reg_inits = {name: (init if init is not None else bytes(size)) for name, size, _, init in circuit.regions}
    for (r_name, idx), wires in circuit.input_wires:
        raw = inputs.get(r_name, reg_inits[r_name])
        padded = (raw + bytes(reg_sizes[r_name]))[: reg_sizes[r_name]]
        byte_val = padded[idx]
        for b, key in enumerate(wires):
            store[key] = (byte_val >> b) & 1
    for _, op, out_key, a, b in circuit.gates:
        va, vb = store[a], store[b]
        if op == "AND":
            store[out_key] = va & vb
        elif op == "OR":
            store[out_key] = va | vb
        elif op == "XOR":
            store[out_key] = va ^ vb
        else:
            raise AssertionError(op)
    memory = {name: bytearray(size) for name, size, _, _ in circuit.regions}
    for (r_name, idx), wires in circuit.output_wires:
        val = 0
        for b, k in enumerate(wires):
            val |= store[k] << b
        memory[r_name][idx] = val
    status = 0
    for b, k in enumerate(circuit.status_wires):
        status |= store[k] << b
    if status >= (1 << 31):
        status -= 1 << 32
    return status, {k: bytes(v) for k, v in memory.items()}


def _has_redis() -> bool:
    for cand in (os.environ.get("REDIS_SERVER"), "/tmp/redis-7.2.12/src/redis-server", shutil.which("redis-server")):
        if cand and Path(cand).exists():
            return True
    return False


def _has_mqtt() -> bool:
    has_bin = any(
        cand and Path(cand).exists()
        for cand in (os.environ.get("MOSQUITTO"), "/tmp/mosquitto-2.0.22/src/mosquitto", shutil.which("mosquitto"))
    )
    has_repo = any(
        (Path(p) / "mqtt_lowering.py").exists()
        for p in (
            os.environ.get("MQTT_BACKEND_DIR", ""),
            ROOT.parent / "latent-ir-mqtt",
            Path("/home/user/workspace/latent-ir-mqtt"),
        )
        if p
    )
    return has_bin and has_repo


class LiveVerifyTests(unittest.TestCase):
    def test_redis_circuit_lowering_matches_interpreter_on_all_benchmarks(self):
        backend = RedisLiveBackend()
        self.assertEqual(len(BENCHMARKS), 7)
        for spec_path in BENCHMARKS:
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            program = program_from_dict(spec["reference_program"])
            plan = backend.lower(program, spec)
            self.assertEqual(plan.backend, "redis")
            self.assertEqual(plan.unit, "bitmap_gates")
            for case in spec["cases"]:
                inputs = {k: bytes.fromhex(v) for k, v in case["inputs_hex"].items()}
                ref_status, ref_mem = ref_execute(program, inputs)
                sim_status, sim_mem = _simulate_redis_circuit(plan, inputs)
                self.assertEqual(
                    sim_status,
                    ref_status,
                    f"status mismatch on {spec['id']}/{case['id']}",
                )
                self.assertEqual(
                    sim_mem,
                    ref_mem,
                    f"memory mismatch on {spec['id']}/{case['id']}",
                )

    def test_mqtt_ownership_inference_and_unsupported_target_verdict(self):
        pub_spec = json.loads((ROOT / "benchmarks/publication_gate.json").read_text(encoding="utf-8"))
        pub_prog = program_from_dict(pub_spec["reference_program"])
        self.assertEqual(
            infer_mqtt_ownership(pub_prog, pub_spec),
            {"coord": "coordinator", "worker": "worker"},
        )
        with tempfile.TemporaryDirectory() as tmp:
            prog_p = Path(tmp) / "program.json"
            out_p = Path(tmp) / "live.json"
            prog_p.write_text(json.dumps(pub_spec["reference_program"]), encoding="utf-8")
            report = verify_program_live(
                prog_p,
                ROOT / "benchmarks/publication_gate.json",
                "modbus",
                out_path=out_p,
            )
            self.assertEqual(report["verdict"], "lowering_unsupported")
            self.assertTrue(out_p.exists())

    @unittest.skipUnless(_has_redis(), "redis-server binary not available")
    def test_live_redis_execution_on_all_benchmarks(self):
        backend = RedisLiveBackend()
        for spec_path in BENCHMARKS:
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            program = program_from_dict(spec["reference_program"])
            res = backend.verify(program, spec)
            self.assertEqual(res["verdict"], "live_verified", f"failed on {spec['id']}: {res}")
            self.assertTrue(all(c["passed"] for c in res["cases"]))

    @unittest.skipUnless(_has_mqtt(), "mosquitto binary or latent-ir-mqtt not available")
    def test_live_mqtt_execution_and_lowering_boundary(self):
        backend = MqttLiveBackend()
        for name in ("publication_gate.json", "branch_select.json"):
            spec = json.loads((ROOT / "benchmarks" / name).read_text(encoding="utf-8"))
            program = program_from_dict(spec["reference_program"])
            res = backend.verify(program, spec)
            self.assertEqual(res["verdict"], "live_verified", f"failed on {name}: {res}")
            self.assertTrue(all(c["passed"] for c in res["cases"]))

        # fail_no_rollback stores a worker byte directly into output, which MQTT session-takeover rejects cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            spec = json.loads((ROOT / "benchmarks/fail_no_rollback.json").read_text(encoding="utf-8"))
            prog_p = Path(tmp) / "program.json"
            prog_p.write_text(json.dumps(spec["reference_program"]), encoding="utf-8")
            report = verify_program_live(prog_p, ROOT / "benchmarks/fail_no_rollback.json", "mqtt")
            self.assertEqual(report["verdict"], "lowering_unsupported")
            self.assertIn("worker data", report["reason"])

    def test_lowering_diagnostic_included_in_repair_prompt_and_drives_repair(self):
        # Always test repair prompt formatting offline (works on Mac without latent-ir-mqtt).
        spec = json.loads((ROOT / "benchmarks/bounded_loop_sum.json").read_text(encoding="utf-8"))
        profile = json.loads((ROOT / "profiles/mqtt.json").read_text(encoding="utf-8"))
        fake_verdict = {
            "accepted": False,
            "capability": {"feasible": True, "unsupported_ops": []},
            "oracle": {"passed": True, "counterexamples": []},
            "lowering": {
                "checked": True,
                "supported": False,
                "error": "loop count may exceed 16; guard it with an earlier branch",
                "hint": "Add an explicit branch before the loop that aborts with fail(code >= 100).",
            },
        }
        prompt = build_repair_user_prompt(spec, profile, spec["reference_program"], fake_verdict)
        self.assertIn("lowering_check", prompt)
        self.assertIn("loop count may exceed 16", prompt)
        self.assertIn("repair_hint", prompt)

        # When latent-ir-mqtt is present, run the full lowering-guided repair loop end-to-end.
        if not _has_mqtt():
            return

        guarded_prog = json.loads(json.dumps(spec["reference_program"]))
        guarded_prog["body"].insert(
            0,
            {
                "kind": "branch",
                "cond": {
                    "kind": "binop",
                    "op": "gt_u",
                    "left": {"kind": "load", "region": "n", "index": {"kind": "const", "value": 0}},
                    "right": {"kind": "const", "value": 4},
                },
                "then": [{"kind": "fail", "code": 100}],
                "orelse": [],
            },
        )

        class _LoweringRepairProvider:
            name = "offline-lowering-repair"

            def __init__(self):
                self.seen_verdicts = []

            def generate(self, s, p, few_shot_examples=None):
                return {
                    "feasible": True,
                    "reason": "initial unguarded loop",
                    "prediction": "PASS: initial",
                    "program": s["reference_program"],
                }

            def repair(self, s, p, prior_program, verdict):
                self.seen_verdicts.append(verdict)
                return {
                    "feasible": True,
                    "reason": "added explicit bound guard",
                    "prediction": "PASS: guarded",
                    "program": guarded_prog,
                }

        provider = _LoweringRepairProvider()
        with tempfile.TemporaryDirectory() as tmp:
            m = synthesize_task(
                ROOT / "benchmarks/bounded_loop_sum.json",
                ROOT / "profiles/mqtt.json",
                Path(tmp) / "repaired",
                provider,
                max_repair_rounds=2,
                verify_lowering=True,
            )
            self.assertEqual(m["status"], "accepted")
            self.assertEqual(m["rounds_used"], 2)
            self.assertEqual(len(provider.seen_verdicts), 1)
            self.assertFalse(provider.seen_verdicts[0]["lowering"]["supported"])
            self.assertIn("loop count may exceed 16", provider.seen_verdicts[0]["lowering"]["error"])
            self.assertTrue(m["lowering"]["supported"])
            self.assertGreater(m["lowering"]["primitive_count"], 0)


if __name__ == "__main__":
    unittest.main()
