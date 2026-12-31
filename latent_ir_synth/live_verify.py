"""Live target lowering and differential execution verification for Latent IR."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any

from .program_io import program_from_dict
from .verifier import estimate_cost

try:
    from latent_ir.ir import (
        BinOp,
        Branch,
        Const,
        ERR_NEGATIVE_COUNT,
        ERR_NON_BOOLEAN,
        ERR_OUT_OF_BOUNDS,
        Fail,
        Load,
        Loop,
        Set,
        Store,
        Var,
        validate,
    )
    from latent_ir.ir_interpreter import execute as ref_execute
except ModuleNotFoundError:
    _VENDOR_ROOT = Path(__file__).resolve().parents[1] / "vendor"
    if str(_VENDOR_ROOT) not in sys.path:
        sys.path.insert(0, str(_VENDOR_ROOT))
    from latent_ir.ir import (
        BinOp,
        Branch,
        Const,
        ERR_NEGATIVE_COUNT,
        ERR_NON_BOOLEAN,
        ERR_OUT_OF_BOUNDS,
        Fail,
        Load,
        Loop,
        Set,
        Store,
        Var,
        validate,
    )
    from latent_ir.ir_interpreter import execute as ref_execute


MAX_LOOP_STAGES = 16
ZERO_WIRE = "r:const:0"
ONE_WIRE = "r:const:1"


class LoweringUnsupportedError(ValueError):
    """Raised when a valid IR program falls outside a backend's concrete lowering subset."""


@dataclass(frozen=True)
class LoweringPlan:
    backend: str
    unit: str
    primitive_count: int
    details: dict[str, Any]
    payload: Any


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Zero-dependency RESP2 client and isolated redis-server runner
# ---------------------------------------------------------------------------

class _RespClient:
    def __init__(self, sock_path: Path):
        self.socket = socket.socket(socket.AF_UNIX)
        self.socket.settimeout(15)
        try:
            self.socket.connect(str(sock_path))
            self.stream = self.socket.makefile("rb")
        except BaseException:
            self.socket.close()
            raise

    def close(self) -> None:
        self.stream.close()
        self.socket.close()

    @staticmethod
    def _encode(args: tuple[Any, ...]) -> bytes:
        parts = [x.encode("ascii") if isinstance(x, str) else x for x in args]
        out = [b"*%d\r\n" % len(parts)]
        for part in parts:
            out.append(b"$%d\r\n" % len(part))
            out.append(part)
            out.append(b"\r\n")
        return b"".join(out)

    def call(self, *args: Any) -> Any:
        self.socket.sendall(self._encode(args))
        return self._response()

    def pipeline(self, commands: list[tuple[Any, ...]]) -> list[Any]:
        if not commands:
            return []
        self.socket.sendall(b"".join(self._encode(cmd) for cmd in commands))
        return [self._response() for _ in commands]

    def _response(self) -> Any:
        line = self.stream.readline()
        if not line.endswith(b"\r\n"):
            raise RuntimeError("incomplete Redis response")
        tag, value = line[:1], line[1:-2]
        if tag == b"+":
            return value
        if tag == b"-":
            raise RuntimeError(value.decode("utf-8", "replace"))
        if tag == b":":
            return int(value)
        if tag == b"$":
            size = int(value)
            if size == -1:
                return None
            data = self.stream.read(size + 2)
            if len(data) != size + 2 or not data.endswith(b"\r\n"):
                raise RuntimeError("incomplete Redis bulk response")
            return data[:-2]
        if tag == b"*":
            return [self._response() for _ in range(int(value))]
        raise RuntimeError(f"unexpected RESP2 tag: {tag!r}")


def _find_redis_binary() -> str:
    env_bin = os.environ.get("REDIS_SERVER")
    if env_bin and Path(env_bin).exists():
        return env_bin
    for candidate in ("/tmp/redis-7.2.12/src/redis-server", shutil.which("redis-server")):
        if candidate and Path(candidate).exists():
            return str(candidate)
    raise FileNotFoundError("redis-server binary not found; set REDIS_SERVER env var")


@contextmanager
def isolated_redis(executable: str | None = None):
    binary = executable or _find_redis_binary()
    version = subprocess.check_output([binary, "--version"], text=True).strip()
    with TemporaryDirectory(prefix="latent-synth-redis-") as folder:
        sock_path = Path(folder) / "redis.sock"
        log_path = Path(folder) / "server.log"
        with log_path.open("w+", encoding="utf-8") as log:
            proc = subprocess.Popen(
                [
                    binary,
                    "--port",
                    "0",
                    "--unixsocket",
                    str(sock_path),
                    "--unixsocketperm",
                    "700",
                    "--save",
                    "",
                    "--appendonly",
                    "no",
                    "--dir",
                    folder,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                client = None
                for _ in range(200):
                    if proc.poll() is not None:
                        break
                    try:
                        client = _RespClient(sock_path)
                        break
                    except (FileNotFoundError, ConnectionRefusedError):
                        time.sleep(0.02)
                if client is None:
                    log.seek(0)
                    raise RuntimeError(f"isolated redis failed to start: {log.read()}")
                try:
                    yield client, version
                finally:
                    client.close()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()


# ---------------------------------------------------------------------------
# Redis BITOP 32-bit bit-sliced circuit lowerer
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _RedisCircuit:
    regions: tuple[tuple[str, int, str, bytes | None], ...]
    input_wires: tuple[tuple[tuple[str, int], tuple[str, ...]], ...]
    gates: tuple[tuple[str, str, str, str, str], ...]
    output_wires: tuple[tuple[tuple[str, int], tuple[str, ...]], ...]
    status_wires: tuple[str, ...]


class RedisLiveBackend:
    """Bit-sliced BITOP lowering and live execution on unmodified redis-server."""

    name = "redis"
    unit = "bitmap_gates"

    def __init__(self, redis_binary: str | None = None, max_loop_stages: int = MAX_LOOP_STAGES):
        self.redis_binary = redis_binary
        self.max_loop_stages = max_loop_stages

    def lower(self, program: Any, spec: dict[str, Any] | None = None) -> LoweringPlan:
        validate(program)
        gates: list[tuple[str, str, str, str, str]] = []
        memo: dict[tuple[str, str, str], str] = {}

        def emit_gate(op: str, a: str, b: str) -> str:
            if op == "AND":
                if a == ZERO_WIRE or b == ZERO_WIRE:
                    return ZERO_WIRE
                if a == ONE_WIRE:
                    return b
                if b == ONE_WIRE:
                    return a
                if a == b:
                    return a
            elif op == "OR":
                if a == ONE_WIRE or b == ONE_WIRE:
                    return ONE_WIRE
                if a == ZERO_WIRE:
                    return b
                if b == ZERO_WIRE:
                    return a
                if a == b:
                    return a
            elif op == "XOR":
                if a == ZERO_WIRE:
                    return b
                if b == ZERO_WIRE:
                    return a
                if a == b:
                    return ZERO_WIRE
            key_pair = (op, a, b) if a <= b else (op, b, a)
            if key_pair in memo:
                return memo[key_pair]
            out_key = f"r:g:{len(gates)}"
            gates.append(("BITOP", op, out_key, a, b))
            memo[key_pair] = out_key
            return out_key

        def inv(w: str) -> str:
            if w == ZERO_WIRE:
                return ONE_WIRE
            if w == ONE_WIRE:
                return ZERO_WIRE
            return emit_gate("XOR", w, ONE_WIRE)

        def mux_bit(sel: str, t_bit: str, f_bit: str) -> str:
            if sel == ONE_WIRE:
                return t_bit
            if sel == ZERO_WIRE:
                return f_bit
            if t_bit == f_bit:
                return t_bit
            return emit_gate("OR", emit_gate("AND", sel, t_bit), emit_gate("AND", inv(sel), f_bit))

        def mux_word(sel: str, t_word: tuple[str, ...], f_word: tuple[str, ...]) -> tuple[str, ...]:
            if sel == ONE_WIRE:
                return t_word
            if sel == ZERO_WIRE:
                return f_word
            return tuple(mux_bit(sel, tb, fb) for tb, fb in zip(t_word, f_word))

        def const_word(val: int, width: int = 32) -> tuple[str, ...]:
            u = val & ((1 << width) - 1)
            return tuple(ONE_WIRE if (u >> b) & 1 else ZERO_WIRE for b in range(width))

        def static_int(word: tuple[str, ...]) -> int | None:
            out = 0
            for b, w in enumerate(word):
                if w == ONE_WIRE:
                    out |= 1 << b
                elif w != ZERO_WIRE:
                    return None
            return out

        def add_words(a: tuple[str, ...], b: tuple[str, ...], carry_in: str = ZERO_WIRE) -> tuple[str, ...]:
            carry = carry_in
            res = []
            for ab, bb in zip(a, b):
                axb = emit_gate("XOR", ab, bb)
                res.append(emit_gate("XOR", axb, carry))
                carry = emit_gate("OR", emit_gate("AND", ab, bb), emit_gate("AND", axb, carry))
            return tuple(res)

        def sub_words(a: tuple[str, ...], b: tuple[str, ...]) -> tuple[str, ...]:
            inv_b = tuple(inv(w) for w in b)
            return add_words(a, inv_b, ONE_WIRE)

        def mul_words(a: tuple[str, ...], b: tuple[str, ...]) -> tuple[str, ...]:
            acc = const_word(0)
            for shift, bw in enumerate(b):
                if bw == ZERO_WIRE:
                    continue
                shifted = (ZERO_WIRE,) * shift + a[: 32 - shift]
                partial = tuple(emit_gate("AND", bw, sw) for sw in shifted)
                acc = add_words(acc, partial)
            return acc

        def eq_words(a: tuple[str, ...], b: tuple[str, ...]) -> str:
            acc = ONE_WIRE
            for ab, bb in zip(a, b):
                acc = emit_gate("AND", acc, inv(emit_gate("XOR", ab, bb)))
            return acc

        def lt_u_words(a: tuple[str, ...], b: tuple[str, ...]) -> str:
            lt = ZERO_WIRE
            eq = ONE_WIRE
            for bit in range(31, -1, -1):
                ab, bb = a[bit], b[bit]
                if ab == bb:
                    continue
                lt = emit_gate("OR", lt, emit_gate("AND", eq, emit_gate("AND", inv(ab), bb)))
                eq = emit_gate("AND", eq, inv(emit_gate("XOR", ab, bb)))
            return lt

        def lt_s_words(a: tuple[str, ...], b: tuple[str, ...]) -> str:
            a_flip = a[:31] + (inv(a[31]),)
            b_flip = b[:31] + (inv(b[31]),)
            return lt_u_words(a_flip, b_flip)

        def bool_word(bit: str) -> tuple[str, ...]:
            return (bit,) + (ZERO_WIRE,) * 31

        # Initialize region memory cells (8 bits each) and input wire map.
        cells: dict[tuple[str, int], tuple[str, ...]] = {}
        input_wires: list[tuple[tuple[str, int], tuple[str, ...]]] = []
        region_meta = []
        for reg in program.regions:
            region_meta.append((reg.name, reg.size, reg.role, reg.init))
            init_bytes = reg.init if reg.init is not None else bytes(reg.size)
            for idx in range(reg.size):
                if reg.role == "input":
                    wires = tuple(f"r:in:{reg.name}:{idx}:{b}" for b in range(8))
                    cells[(reg.name, idx)] = wires
                    input_wires.append(((reg.name, idx), wires))
                else:
                    cells[(reg.name, idx)] = const_word(init_bytes[idx], width=8)

        env: dict[str, tuple[str, ...]] = {name: const_word(0) for name in program.locals}
        status_word: tuple[str, ...] = const_word(0)
        alive: str = ONE_WIRE

        def trigger_fail(cond: str, code: int) -> None:
            nonlocal status_word, alive
            fire = emit_gate("AND", alive, cond)
            if fire == ZERO_WIRE:
                return
            status_word = mux_word(fire, const_word(code), status_word)
            alive = emit_gate("AND", alive, inv(fire))

        def eval_expr(node: Any, active: str) -> tuple[str, ...]:
            if isinstance(node, Const):
                return const_word(node.value)
            if isinstance(node, Var):
                return env[node.name]
            if isinstance(node, Load):
                reg = program.region(node.region)
                idx_w = eval_expr(node.index, active)
                static_idx = static_int(idx_w)
                if static_idx is not None:
                    if static_idx >= reg.size:
                        trigger_fail(active, ERR_OUT_OF_BOUNDS)
                        return const_word(0)
                    return cells[(node.region, static_idx)] + (ZERO_WIRE,) * 24
                oob = inv(lt_u_words(idx_w, const_word(reg.size)))
                trigger_fail(emit_gate("AND", active, oob), ERR_OUT_OF_BOUNDS)
                out_byte = const_word(0, width=8)
                for i in range(reg.size):
                    hit = eq_words(idx_w, const_word(i))
                    out_byte = mux_word(hit, cells[(node.region, i)], out_byte)
                return out_byte + (ZERO_WIRE,) * 24
            if isinstance(node, BinOp):
                lw = eval_expr(node.left, active)
                rw = eval_expr(node.right, active)
                op = node.op
                if op == "add":
                    return add_words(lw, rw)
                if op == "sub":
                    return sub_words(lw, rw)
                if op == "mul":
                    return mul_words(lw, rw)
                if op == "and":
                    return tuple(emit_gate("AND", a, b) for a, b in zip(lw, rw))
                if op == "or":
                    return tuple(emit_gate("OR", a, b) for a, b in zip(lw, rw))
                if op == "xor":
                    return tuple(emit_gate("XOR", a, b) for a, b in zip(lw, rw))
                if op == "eq":
                    return bool_word(eq_words(lw, rw))
                if op == "ne":
                    return bool_word(inv(eq_words(lw, rw)))
                if op == "lt_u":
                    return bool_word(lt_u_words(lw, rw))
                if op == "gt_u":
                    return bool_word(lt_u_words(rw, lw))
                if op == "ge_u":
                    return bool_word(inv(lt_u_words(lw, rw)))
                if op == "lt_s":
                    return bool_word(lt_s_words(lw, rw))
                if op in ("shl", "shr_u"):
                    sh = static_int(rw)
                    if sh is None:
                        raise LoweringUnsupportedError(f"dynamic shift count in {op}")
                    amt = sh & 31
                    if op == "shl":
                        return (ZERO_WIRE,) * amt + lw[: 32 - amt]
                    return lw[amt:] + (ZERO_WIRE,) * amt
                raise LoweringUnsupportedError(f"unsupported BinOp: {op}")
            raise LoweringUnsupportedError(f"unsupported expr node: {type(node).__name__}")

        def lower_stmts(stmts: Any, path_cond: str) -> None:
            for stmt in stmts:
                active = emit_gate("AND", alive, path_cond)
                if active == ZERO_WIRE:
                    continue
                if isinstance(stmt, Set):
                    val = eval_expr(stmt.value, active)
                    eff = emit_gate("AND", alive, path_cond)
                    env[stmt.var] = mux_word(eff, val, env[stmt.var])
                elif isinstance(stmt, Store):
                    reg = program.region(stmt.region)
                    idx_w = eval_expr(stmt.index, active)
                    val_w = eval_expr(stmt.value, active)
                    eff = emit_gate("AND", alive, path_cond)
                    static_idx = static_int(idx_w)
                    if static_idx is not None:
                        if static_idx >= reg.size:
                            trigger_fail(eff, ERR_OUT_OF_BOUNDS)
                        else:
                            cells[(stmt.region, static_idx)] = mux_word(
                                eff, val_w[:8], cells[(stmt.region, static_idx)]
                            )
                    else:
                        oob = inv(lt_u_words(idx_w, const_word(reg.size)))
                        trigger_fail(emit_gate("AND", eff, oob), ERR_OUT_OF_BOUNDS)
                        eff2 = emit_gate("AND", alive, path_cond)
                        for i in range(reg.size):
                            hit = emit_gate("AND", eff2, eq_words(idx_w, const_word(i)))
                            cells[(stmt.region, i)] = mux_word(hit, val_w[:8], cells[(stmt.region, i)])
                elif isinstance(stmt, Fail):
                    trigger_fail(active, stmt.code)
                elif isinstance(stmt, Branch):
                    cond_w = eval_expr(stmt.cond, active)
                    eff = emit_gate("AND", alive, path_cond)
                    upper_any = ZERO_WIRE
                    for bit in range(1, 32):
                        upper_any = emit_gate("OR", upper_any, cond_w[bit])
                    trigger_fail(emit_gate("AND", eff, upper_any), ERR_NON_BOOLEAN)
                    then_cond = emit_gate("AND", path_cond, cond_w[0])
                    else_cond = emit_gate("AND", path_cond, inv(cond_w[0]))
                    lower_stmts(stmt.then, then_cond)
                    lower_stmts(stmt.orelse, else_cond)
                elif isinstance(stmt, Loop):
                    cnt_w = eval_expr(stmt.count, active)
                    eff = emit_gate("AND", alive, path_cond)
                    static_cnt = static_int(cnt_w)
                    if static_cnt is not None:
                        if static_cnt >= (1 << 31):
                            trigger_fail(eff, ERR_NEGATIVE_COUNT)
                            continue
                        if static_cnt > self.max_loop_stages:
                            raise LoweringUnsupportedError(
                                f"loop count {static_cnt} exceeds max_loop_stages={self.max_loop_stages}"
                            )
                        for i in range(static_cnt):
                            env[stmt.var] = const_word(i)
                            lower_stmts(stmt.body, path_cond)
                        env.pop(stmt.var, None)
                    else:
                        # Sign bit set means negative 32-bit signed loop count.
                        trigger_fail(emit_gate("AND", eff, cnt_w[31]), ERR_NEGATIVE_COUNT)
                        for i in range(self.max_loop_stages):
                            env[stmt.var] = const_word(i)
                            in_range = lt_u_words(const_word(i), cnt_w)
                            stage_cond = emit_gate("AND", path_cond, in_range)
                            lower_stmts(stmt.body, stage_cond)
                        env.pop(stmt.var, None)
                else:
                    raise LoweringUnsupportedError(f"unsupported statement: {type(stmt).__name__}")

        lower_stmts(program.body, ONE_WIRE)

        circuit = _RedisCircuit(
            regions=tuple(region_meta),
            input_wires=tuple(input_wires),
            gates=tuple(gates),
            output_wires=tuple((k, cells[k]) for k in cells),
            status_wires=status_word,
        )
        return LoweringPlan(
            backend=self.name,
            unit=self.unit,
            primitive_count=len(gates),
            details={
                "gate_count": len(gates),
                "input_bit_keys": len(input_wires) * 8,
                "max_loop_stages": self.max_loop_stages,
            },
            payload=circuit,
        )

    def execute_on_client(
        self, client: _RespClient, plan: LoweringPlan, initial_regions: dict[str, bytes]
    ) -> tuple[int, dict[str, bytes], dict[str, Any]]:
        circuit: _RedisCircuit = plan.payload
        t0 = time.perf_counter()
        cmds: list[tuple[Any, ...]] = [
            ("FLUSHDB",),
            ("SET", ZERO_WIRE, b"\x00"),
            ("SET", ONE_WIRE, b"\x01"),
        ]
        # Populate input region bit keys.
        reg_sizes = {name: size for name, size, _, _ in circuit.regions}
        reg_inits = {name: (init if init is not None else bytes(size)) for name, size, _, init in circuit.regions}
        for (r_name, idx), wires in circuit.input_wires:
            raw = initial_regions.get(r_name, reg_inits[r_name])
            padded = (raw + bytes(reg_sizes[r_name]))[: reg_sizes[r_name]]
            byte_val = padded[idx]
            for b, key in enumerate(wires):
                cmds.append(("SET", key, b"\x01" if (byte_val >> b) & 1 else b"\x00"))
        # Append all BITOP gates.
        for g in circuit.gates:
            cmds.append(g)

        client.pipeline(cmds)

        # Read back unique keys needed for final memory and status.
        needed_keys: list[str] = []
        seen: set[str] = set()
        for _, wires in circuit.output_wires:
            for k in wires:
                if k not in (ZERO_WIRE, ONE_WIRE) and k not in seen:
                    seen.add(k)
                    needed_keys.append(k)
        for k in circuit.status_wires:
            if k not in (ZERO_WIRE, ONE_WIRE) and k not in seen:
                seen.add(k)
                needed_keys.append(k)

        key_vals: dict[str, int] = {ZERO_WIRE: 0, ONE_WIRE: 1}
        if needed_keys:
            res = client.pipeline([("GET", k) for k in needed_keys])
            for k, v in zip(needed_keys, res):
                key_vals[k] = 1 if (v and (v[0] & 1)) else 0

        memory = {name: bytearray(size) for name, size, _, _ in circuit.regions}
        for (r_name, idx), wires in circuit.output_wires:
            val = 0
            for b, k in enumerate(wires):
                val |= key_vals[k] << b
            memory[r_name][idx] = val

        status = 0
        for b, k in enumerate(circuit.status_wires):
            status |= key_vals[k] << b
        if status >= (1 << 31):
            status -= 1 << 32

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return (
            status,
            {k: bytes(v) for k, v in memory.items()},
            {"gates_executed": len(circuit.gates), "elapsed_ms": elapsed_ms},
        )

    def verify(self, program: Any, spec: dict[str, Any]) -> dict[str, Any]:
        plan = self.lower(program, spec)
        case_results = []
        all_ok = True
        with isolated_redis(self.redis_binary) as (client, version):
            for case in spec["cases"]:
                inputs = {k: bytes.fromhex(v) for k, v in case["inputs_hex"].items()}
                ref_status, ref_mem = ref_execute(program, inputs)
                live_status, live_mem, metrics = self.execute_on_client(client, plan, inputs)
                diffs = {}
                for reg_name, ref_bytes in ref_mem.items():
                    live_bytes = live_mem.get(reg_name, b"")
                    if live_bytes != ref_bytes:
                        diffs[reg_name] = {
                            "reference_hex": ref_bytes.hex(),
                            "live_hex": live_bytes.hex(),
                        }
                passed = (live_status == ref_status) and not diffs
                if not passed:
                    all_ok = False
                case_results.append(
                    {
                        "case_id": case["id"],
                        "passed": passed,
                        "reference_status": ref_status,
                        "live_status": live_status,
                        "region_diffs": diffs,
                        **metrics,
                    }
                )
        return {
            "verdict": "live_verified" if all_ok else "live_mismatch",
            "target": self.name,
            "target_version": version,
            "lowering": {
                "unit": plan.unit,
                "primitive_count": plan.primitive_count,
                **plan.details,
            },
            "cases": case_results,
        }


# ---------------------------------------------------------------------------
# MQTT session-takeover live backend (bridges to latent-ir-mqtt)
# ---------------------------------------------------------------------------

def _find_mqtt_backend_dir() -> Path:
    env_dir = os.environ.get("MQTT_BACKEND_DIR")
    if env_dir and Path(env_dir).exists():
        return Path(env_dir)
    repo_root = Path(__file__).resolve().parents[1]
    for candidate in (
        repo_root.parent / "latent-ir-mqtt",
        Path("/home/user/workspace/latent-ir-mqtt"),
        Path("/Users/rgore/Documents/GitHub/latent-ir-mqtt"),
    ):
        if (candidate / "mqtt_lowering.py").exists():
            return candidate
    raise FileNotFoundError("latent-ir-mqtt directory not found; set MQTT_BACKEND_DIR env var")


def _find_mosquitto_binary() -> str:
    env_bin = os.environ.get("MOSQUITTO")
    if env_bin and Path(env_bin).exists():
        return env_bin
    for candidate in ("/tmp/mosquitto-2.0.22/src/mosquitto", shutil.which("mosquitto")):
        if candidate and Path(candidate).exists():
            return str(candidate)
    raise FileNotFoundError("mosquitto binary not found; set MOSQUITTO env var")


def infer_mqtt_ownership(program: Any, spec: dict[str, Any] | None = None) -> dict[str, str]:
    """Determine coordinator/worker ownership for input regions."""
    if spec and spec.get("mqtt_ownership"):
        return dict(spec["mqtt_ownership"])
    inputs = [r for r in program.regions if r.role == "input"]
    names = {r.name for r in inputs}
    if "coord" in names:
        return {r.name: ("coordinator" if r.name == "coord" else "worker") for r in inputs}
    multi = [r for r in inputs if r.size > 1]
    single = [r for r in inputs if r.size == 1]
    if len(multi) == 1 and len(single) >= 1:
        return {r.name: ("coordinator" if r.size > 1 else "worker") for r in inputs}
    return {r.name: "worker" for r in inputs}


class MqttLiveBackend:
    """Bridges to latent-ir-mqtt session-takeover lowering on unmodified mosquitto."""

    name = "mqtt"
    unit = "session_slots"

    def __init__(self, mqtt_dir: Path | None = None, mosquitto_binary: str | None = None):
        self.mqtt_dir = Path(mqtt_dir) if mqtt_dir else None
        self.mosquitto_binary = mosquitto_binary

    def _import_modules(self):
        bdir = self.mqtt_dir or _find_mqtt_backend_dir()
        if str(bdir) not in sys.path:
            sys.path.insert(0, str(bdir))
        import broker as mqtt_broker
        import mqtt_lowering
        import parties as mqtt_parties

        return mqtt_lowering, mqtt_parties, mqtt_broker

    def lower(self, program: Any, spec: dict[str, Any] | None = None) -> LoweringPlan:
        validate(program)
        mqtt_lowering, _, _ = self._import_modules()
        ownership = infer_mqtt_ownership(program, spec)
        try:
            plan_shape = mqtt_lowering.public_plan(program, ownership)
        except Exception as exc:
            raise LoweringUnsupportedError(str(exc)) from exc
        pos_count = sum(1 for mode, _ in plan_shape if mode == "positive")
        neg_count = sum(1 for mode, _ in plan_shape if mode == "negative")
        return LoweringPlan(
            backend=self.name,
            unit=self.unit,
            primitive_count=len(plan_shape),
            details={
                "slot_count": len(plan_shape),
                "positive_slots": pos_count,
                "negative_slots": neg_count,
                "ownership": ownership,
            },
            payload=(ownership, plan_shape),
        )

    def verify(self, program: Any, spec: dict[str, Any]) -> dict[str, Any]:
        plan = self.lower(program, spec)
        ownership, _ = plan.payload
        _, mqtt_parties, mqtt_broker = self._import_modules()
        prev_env = os.environ.get("MOSQUITTO")
        os.environ["MOSQUITTO"] = self.mosquitto_binary or _find_mosquitto_binary()
        case_results = []
        all_ok = True
        try:
            with mqtt_broker.isolated_broker() as (port, version):
                for idx, case in enumerate(spec["cases"]):
                    t0 = time.perf_counter()
                    inputs = {k: bytes.fromhex(v) for k, v in case["inputs_hex"].items()}
                    ref_status, ref_mem = ref_execute(program, inputs)
                    prefix = f"synth/{spec['id']}/c{idx}"
                    live_status, live_out_mem, trace = mqtt_parties.run(
                        port, prefix, program, ownership, inputs
                    )
                    diffs = {}
                    for reg in program.regions:
                        if reg.name in ownership:
                            continue
                        ref_bytes = ref_mem[reg.name]
                        live_bytes = live_out_mem.get(reg.name, b"")
                        if live_bytes != ref_bytes:
                            diffs[reg.name] = {
                                "reference_hex": ref_bytes.hex(),
                                "live_hex": live_bytes.hex(),
                            }
                    passed = (live_status == ref_status) and not diffs
                    if not passed:
                        all_ok = False
                    case_results.append(
                        {
                            "case_id": case["id"],
                            "passed": passed,
                            "reference_status": ref_status,
                            "live_status": live_status,
                            "region_diffs": diffs,
                            "trace_events": len(trace),
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        }
                    )
        finally:
            if prev_env is None:
                os.environ.pop("MOSQUITTO", None)
            else:
                os.environ["MOSQUITTO"] = prev_env

        return {
            "verdict": "live_verified" if all_ok else "live_mismatch",
            "target": self.name,
            "target_version": version,
            "lowering": {
                "unit": plan.unit,
                "primitive_count": plan.primitive_count,
                **plan.details,
            },
            "cases": case_results,
        }


# ---------------------------------------------------------------------------
# Unified live verification entry point
# ---------------------------------------------------------------------------

def get_live_backend(target_name: str) -> RedisLiveBackend | MqttLiveBackend:
    norm = target_name.strip().lower()
    if norm == "redis":
        return RedisLiveBackend()
    if norm == "mqtt":
        return MqttLiveBackend()
    raise LoweringUnsupportedError(f"no live backend implemented for target {target_name!r}")


def verify_program_live(
    program_path: Path,
    spec_path: Path,
    target_name: str,
    profile_path: Path | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Lower and execute a saved program.json on its live target and write live_verification.json."""
    program_path = Path(program_path)
    spec_path = Path(spec_path)
    prog_bytes = program_path.read_bytes()
    prog_dict = json.loads(prog_bytes.decode("utf-8"))
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    program = program_from_dict(prog_dict)

    static_cost = None
    if profile_path is not None and Path(profile_path).exists():
        profile = json.loads(Path(profile_path).read_text(encoding="utf-8"))
        static_cost = estimate_cost(program, profile)

    try:
        backend = get_live_backend(target_name)
        result = backend.verify(program, spec)
    except LoweringUnsupportedError as exc:
        result = {
            "verdict": "lowering_unsupported",
            "target": target_name,
            "target_version": None,
            "reason": str(exc),
            "lowering": None,
            "cases": [],
        }

    report = {
        "schema": "latent-ir-live-verification/0.1",
        "task_id": spec["id"],
        "program_path": str(program_path),
        "program_sha256": _sha256_bytes(prog_bytes),
        "static_cost_estimate": static_cost,
        **result,
    }
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
