# Latent IR Synthesis Harness

This repository connects verified target gadget inventories to capability-aware Latent IR program synthesis. Given a frozen `entries.json` inventory produced by `gadget-discovery-harness` and a task specification with literal input and output test vectors, the harness checks whether the target can support the task, generates or replays candidate Latent IR programs, verifies them against the `latent-ir` static validator and reference interpreter, and estimates target lowering cost.

## Architecture and Modules

Each module has one clear responsibility in the verification-guided synthesis loop.

1. `latent_ir_synth/capability.py` exports a deterministic `capability_profile.json` from any post-run `entries.json` and `run_manifest.json`. It maps bound contracts (`MEMORY_CELL`, `COMBINE_BITS`, `SELECT_ON_EQUAL`, `SUPPRESS_ON_EQUAL`, `RELEASE`) into exact supported Latent IR operations, control-flow mechanisms, and per-operation cost weights.
2. `latent_ir_synth/program_io.py` loads and serializes strict JSON representations of `latent_ir.ir.Program` objects, runs `latent_ir.ir.validate` on construction, and renders readable text listings.
3. `latent_ir_synth/verifier.py` implements the deterministic acceptance gate. It checks `latent_ir.ir.requirements(program)` against `capability_profile.json`, runs all frozen test cases on `latent_ir.ir_interpreter.execute`, records minimal counterexamples on failure, and computes target-weighted static cost.
4. `latent_ir_synth/prompts.py` defines target-neutral system and user prompts for candidate synthesis and counterexample-guided repair.
5. `latent_ir_synth/pipeline.py` runs the five-step synthesis loop (`ReplayProvider` for deterministic baseline verification and `OpenAIProvider` for live language-model synthesis), ranks multiple verified candidates by target-weighted lowering cost (`--candidates k`), and records SHA-256 audit hashes and cost spreads in `synthesis_manifest.json`.
6. `latent_ir_synth/live_verify.py` implements post-acceptance live target lowering and differential execution (`verify-live`). It lowers accepted programs to `BITOP` circuits on unmodified `redis-server` or session-takeover Last Will slots on unmodified `mosquitto`, checks exact byte-for-byte equivalence against the reference interpreter, and writes `live_verification.json`.
7. `benchmarks/` holds Tier 1 core conformance specs (`branch_select.json`, `bounded_loop_sum.json`, `fail_no_rollback.json`), Tier 2 protocol and coordination specs (`publication_gate.json`, `threshold_sentinel.json`, `multiparty_approval.json`), and a Tier 3 straight-line memory benchmark (`memory_copy.json`) that separates memory-only targets such as OpenPLC Modbus from control-flow targets.

## Running the Exporter, Replay Benchmarks, and Tests

Export target capability profiles from `gadget-discovery-harness`:

```bash
python3 -m latent_ir_synth export-profile \
  --entries ../gadget-discovery-harness/runs/mqtt/entries.json \
  --out profiles/mqtt.json
```

Run the deterministic replay benchmark matrix across MQTT, Redis, and OpenPLC Modbus:

```bash
python3 -m latent_ir_synth synth \
  --specs benchmarks/*.json \
  --profiles profiles/mqtt.json profiles/redis.json profiles/modbus.json \
  --out-dir runs_replay \
  --provider replay
```

Run the unit test suite:

```bash
python3 -m unittest discover -s tests -v
```
