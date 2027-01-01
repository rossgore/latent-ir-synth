# Latent IR Synthesis Harness

This repository answers a direct question in latent computation research. Given a verified inventory of unintended behaviors from a real target system, can we determine whether that target supports a formal computation, synthesize a verified Latent IR program for it, and lower that program onto the live target without host-side shortcuts?

`latent-ir-synth` connects the three pieces of the Latent IR workflow. Upstream, `gadget-discovery-harness` scans target documentation and source code, binds candidate behaviors against frozen contracts using 50-repetition live probes, and emits `entries.json`. This repository exports each verified inventory into a machine-readable `capability_profile.json`, runs verification-guided program synthesis with counterexample and lowering-guided repair, ranks multiple verified candidates by target-weighted cost, and verifies accepted programs directly on unmodified `redis-server` and `mosquitto` binaries.

## Architecture and Modules

Each module has one focused responsibility so readers can inspect and test the workflow piece by piece.

1. **`latent_ir_synth/capability.py` (Capability Profile Exporter):** Translates any post-run `entries.json` and `run_manifest.json` from `gadget-discovery-harness` into a deterministic `capability_profile.json`. It maps bound contracts (`MEMORY_CELL`, `COMBINE_BITS`, `SELECT_ON_EQUAL`, `SUPPRESS_ON_EQUAL`, `RELEASE`) into exact supported Latent IR operations, control-flow mechanisms, and per-operation static cost weights.
2. **`latent_ir_synth/program_io.py` (Strict AST Loader and Printer):** Loads and serializes strict JSON representations of `latent_ir.ir.Program` objects, runs `latent_ir.ir.validate` on every construction, and renders human-readable `.lir.txt` listings.
3. **`latent_ir_synth/verifier.py` (Deterministic Acceptance Gate):** Implements static capability checking against `latent_ir.ir.requirements(program)`, reference interpreter execution across all frozen test cases (`latent_ir.ir_interpreter.execute`) with structured byte-level counterexamples, static backend lowering checks (`check_lowering`), and target-weighted static cost estimation (`estimate_cost`).
4. **`latent_ir_synth/prompts.py` (Target-Neutral Prompts):** Defines the system prompt, synthesis user prompt, and repair user prompt. When a candidate fails either the reference oracle or backend lowering, `build_repair_user_prompt` passes exact byte counterexamples and structured `lowering_check` diagnostics back to the model.
5. **`latent_ir_synth/pipeline.py` (Synthesis, Repair, Cost Ranking, and Consortium):** Runs the bounded synthesis-and-repair loop (`ReplayProvider` for deterministic baseline verification, `OpenAIProvider` for API or local OpenAI-compatible servers, and `synthesize_consortium` for multi-model open-weight consortia with a reasoning fallback layer), executes `k` independent trajectories when `--candidates k` is set, filters strictly to verified programs, selects the lowest-cost program via `rank_candidates`, and records SHA-256 audit hashes, agreement metrics, and cost spreads in `synthesis_manifest.json`.
6. **`latent_ir_synth/hf_providers.py` and `configs/hf_consortium.json` (Standalone Hugging Face Models):** Loads local Hugging Face `CausalLM` weights (such as Llama-3, Mistral, Qwen2.5, and `gpt-oss`) with 4-bit quantization and PEFT LoRA adapter support via lazy imports, and instantiates declarative multi-model consortium configurations (`--provider hf-local` or `--provider consortium --consortium-config configs/hf_consortium.json`).
7. **`latent_ir_synth/retriever.py` (RAICL Exemplar Index and Retriever):** Indexes verified synthesis runs into a deduplicated JSON store (`build-index`) and retrieves top-`k` exemplars at synthesis time (`--raicl-index`, `--raicl-k`, `--raicl-cross-target`) using Sentence-BERT plus FAISS when installed or a deterministic pure-Python TF-IDF cosine fallback, enforcing same-task and cross-target leakage controls.
8. **`latent_ir_synth/sft_export.py` and `scripts/train_qlora.py` (Verified SFT Corpus Exporter and QLoRA Trainer):** Exports re-verified synthesis and refusal runs into chat-formatted `train.jsonl`, `eval.jsonl`, and `corpus_manifest.json` (`export-sft`, supporting `--holdout-target` for leave-one-target-out transfer and `--live-verified-only`), paired with a standalone 4-bit QLoRA training script supporting Unsloth or Hugging Face PEFT plus TRL (`--dry-run` validates corpora offline).
9. **`latent_ir_synth/live_verify.py` (Live Target Lowering and Differential Execution):** Implements post-acceptance lowering and live execution (`verify-live`). `RedisLiveBackend` lowers programs into 32-bit bit-sliced `BITOP` (`AND`, `OR`, `XOR`) gate circuits on unmodified `redis-server` over an isolated Unix socket with zero external Python dependencies. `MqttLiveBackend` bridges to `latent-ir-mqtt` session-takeover lowering on unmodified `mosquitto`. Every run writes `live_verification.json` with one of three explicit verdicts: `live_verified`, `lowering_unsupported`, or `live_mismatch`.
10. **`latent_ir_synth/cli.py` (Command-Line Interface):** Exposes five subcommands: `export-profile`, `build-index`, `export-sft`, `synth`, and `verify-live`.
11. **`vendor/latent_ir/` (Bundled Reference Semantics):** Includes a standalone copy of `latent_ir.ir` and `latent_ir.ir_interpreter` so this repository runs and passes its full offline test suite without requiring a sibling checkout.

## Target Profiles and Benchmarks

### Exported Capability Profiles (`profiles/`)

- [`profiles/mqtt.json`](profiles/mqtt.json): Eclipse Mosquitto 2.0.22 (`select_on_equal` control flow with `SUPPRESS_ON_EQUAL` negative-slot optimization, weighted in session slots).
- [`profiles/redis.json`](profiles/redis.json): Redis 7.2.12 (`combine_bits` control flow over `BITOP` bit planes, weighted in bitmap gates).
- [`profiles/modbus.json`](profiles/modbus.json): OpenPLC Runtime v4.4.1 Modbus TCP negative control (`MEM_LOAD` and `MEM_STORE` only, no control-flow support).

### Benchmark Suite (`benchmarks/`)

- **Tier 1 (Core Conformance):** [`branch_select.json`](benchmarks/branch_select.json), [`bounded_loop_sum.json`](benchmarks/bounded_loop_sum.json), and [`fail_no_rollback.json`](benchmarks/fail_no_rollback.json) test Boolean branching, bounded iteration with wrapping sums, and non-rolling-back failure.
- **Tier 2 (Protocol and Coordination Logic):** [`publication_gate.json`](benchmarks/publication_gate.json), [`threshold_sentinel.json`](benchmarks/threshold_sentinel.json), and [`multiparty_approval.json`](benchmarks/multiparty_approval.json) test two-party equality gating, bounded log aggregation against a threshold, and 2-of-3 quorum voting.
- **Tier 3 (Memory-Only Separation):** [`memory_copy.json`](benchmarks/memory_copy.json) requires only straight-line loads and stores, separating memory-only targets like OpenPLC Modbus from control-flow targets.

## Recorded Runs and Further Reading

Every run directory stores per-pair `synthesis_manifest.json`, accepted `program.json` and `program.lir.txt`, and (where live-checked) `live_verification.json` alongside a top-level Markdown summary.

- **Deterministic Replay Baseline:** [`runs_replay/summary.md`](runs_replay/summary.md) records the 21-pair reference baseline across MQTT, Redis, and OpenPLC Modbus (21/21 exact).
- **Live GPT-5.4 mini Synthesis and Live Target Verification:** [`runs_live_gpt/summary.md`](runs_live_gpt/summary.md) records the 21-pair live synthesis run (18/21 exact, 0 false acceptances). [`runs_live_gpt/live_verification_summary.md`](runs_live_gpt/live_verification_summary.md) compares static estimates against live lowered execution on Redis 7.2.12 (5/5 `live_verified`, 0 mismatches) and Mosquitto 2.0.22 (1/6 `live_verified`, 5 cleanly classified as `lowering_unsupported`).
- **Live Claude Sonnet 4.6 Synthesis and Live Target Verification:** [`runs_live_sonnet/summary.md`](runs_live_sonnet/summary.md) records the 21-pair live synthesis run (21/21 exact, 0 false acceptances). [`runs_live_sonnet/live_verification_summary.md`](runs_live_sonnet/live_verification_summary.md) compares static estimates against live execution on Redis 7.2.12 (7/7 `live_verified`, 0 mismatches) and Mosquitto 2.0.22 (2/7 `live_verified`, 5 cleanly classified as `lowering_unsupported`).
- **Tier 2 Stability Check:** [`runs_live_gpt_tier2_run2/summary.md`](runs_live_gpt_tier2_run2/summary.md) records a second independent Tier 2 pass on GPT-5.4 mini (8/9 exact across MQTT, Redis, and Modbus).
- **Lowering-Guided Repair Validation on Live MQTT:** [`runs_replay_lowering_mqtt/mqtt__bounded_loop_sum/live_verification.json`](runs_replay_lowering_mqtt/mqtt__bounded_loop_sum/live_verification.json) and [`runs_replay_lowering_mqtt/mqtt__bounded_loop_sum/synthesis_manifest.json`](runs_replay_lowering_mqtt/mqtt__bounded_loop_sum/synthesis_manifest.json) record the end-to-end repair of an unguarded `bounded_loop_sum` into a guarded program that lowers to 17 positive session slots and verifies 3/3 test cases live on Mosquitto 2.0.22.
- **Unit and Live Test Suites:** [`tests/test_synth.py`](tests/test_synth.py) tests profile export, capability gating, counterexamples, and multi-candidate cost ranking. [`tests/test_live_verify.py`](tests/test_live_verify.py) simulates all 7 lowered Redis `BITOP` circuits offline, checks lowering-guided repair prompt diagnostics, and runs live `redis-server` and `mosquitto` integration tests when those binaries are present.

## Running the Pipeline and Tests

Export a target capability profile from a verified `gadget-discovery-harness` run:

```bash
python3 -m latent_ir_synth export-profile \
  --entries ../gadget-discovery-harness/runs/mqtt/entries.json \
  --out profiles/mqtt.json
```

Run the deterministic replay matrix across all benchmarks and profiles:

```bash
python3 -m latent_ir_synth synth \
  --specs benchmarks/*.json \
  --profiles profiles/mqtt.json profiles/redis.json profiles/modbus.json \
  --out-dir runs_replay \
  --provider replay
```

Run live synthesis with multi-candidate cost ranking and static lowering checks inside the repair loop:

```bash
python3 -m latent_ir_synth synth \
  --specs benchmarks/bounded_loop_sum.json \
  --profiles profiles/mqtt.json \
  --out-dir runs_live_lowering_mqtt \
  --provider openai \
  --model gpt_5_4_mini \
  --candidates 3 \
  --verify-lowering
```

Verify any accepted `program.json` directly against live `redis-server` or `mosquitto`:

```bash
python3 -m latent_ir_synth verify-live \
  --program runs_live_sonnet/redis__publication_gate/program.json \
  --spec benchmarks/publication_gate.json \
  --target redis \
  --profile profiles/redis.json
```

Run the full unit test suite (offline tests run everywhere, and live daemon tests run automatically when `redis-server` and `mosquitto` are available):

```bash
python3 -m unittest discover -s tests -v
```

## Scope and Boundaries

All reported acceptance decisions rest on deterministic static validation, capability checking, and reference interpreter execution. Live verification checks exact byte-for-byte agreement against unmodified Redis 7.2.12 and Mosquitto 2.0.22 binaries rather than simulated targets, and fails closed with `lowering_unsupported` whenever a program uses a construct outside a concrete backend's lowering subset. The current benchmark suite validates against frozen test vectors rather than randomized differential fuzzing, and live language-model evaluation of `--candidates` cost ranking and `--verify-lowering` repair remains open for future runs.

## Related Repositories

- `latent-ir`: Standalone Latent IR language definition, reference interpreter, and conformance fixtures.
- `latent-ir-mqtt`: Two-party MQTT session-takeover lowering and Mosquitto 2.0.22 acceptance suite.
- `gadget-discovery-harness`: Frozen target-neutral contracts, automated corpus scanner, and 50-repetition live probe runners for MQTT, Redis, and OpenPLC Modbus.
