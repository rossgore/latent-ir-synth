"""Strict JSON serializer, loader, and readable printer for Latent IR programs."""
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _cand in (_REPO_ROOT.parent / "latent-ir", _REPO_ROOT / "vendor"):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from latent_ir.ir import (
    BinOp,
    Branch,
    Const,
    Fail,
    Load,
    Loop,
    Program,
    Region,
    Set,
    StaticError,
    Store,
    Var,
)


def _expr_from_dict(obj: dict):
    if not isinstance(obj, dict) or "kind" not in obj:
        raise StaticError(f"Expression must be an object with 'kind', got {obj!r}")
    kind = obj["kind"]
    if kind == "const":
        return Const(int(obj["value"]))
    if kind == "var":
        return Var(str(obj["name"]))
    if kind == "load":
        return Load(str(obj["region"]), _expr_from_dict(obj["index"]))
    if kind == "binop":
        return BinOp(
            str(obj["op"]),
            _expr_from_dict(obj["left"]),
            _expr_from_dict(obj["right"]),
        )
    raise StaticError(f"Unknown expression kind {kind!r}")


def _expr_to_dict(expr) -> dict:
    if isinstance(expr, Const):
        return {"kind": "const", "value": expr.value}
    if isinstance(expr, Var):
        return {"kind": "var", "name": expr.name}
    if isinstance(expr, Load):
        return {"kind": "load", "region": expr.region, "index": _expr_to_dict(expr.index)}
    if isinstance(expr, BinOp):
        return {
            "kind": "binop",
            "op": expr.op,
            "left": _expr_to_dict(expr.left),
            "right": _expr_to_dict(expr.right),
        }
    raise StaticError(f"Unsupported expression object {expr!r}")


def _stmt_from_dict(obj: dict):
    if not isinstance(obj, dict) or "kind" not in obj:
        raise StaticError(f"Statement must be an object with 'kind', got {obj!r}")
    kind = obj["kind"]
    if kind == "set":
        return Set(str(obj["var"]), _expr_from_dict(obj["value"]))
    if kind == "store":
        return Store(
            str(obj["region"]),
            _expr_from_dict(obj["index"]),
            _expr_from_dict(obj["value"]),
        )
    if kind == "loop":
        body = tuple(_stmt_from_dict(s) for s in obj.get("body", []))
        return Loop(str(obj["var"]), _expr_from_dict(obj["count"]), body)
    if kind == "branch":
        then = tuple(_stmt_from_dict(s) for s in obj.get("then", []))
        orelse = tuple(_stmt_from_dict(s) for s in obj.get("orelse", []))
        return Branch(_expr_from_dict(obj["cond"]), then, orelse)
    if kind == "fail":
        return Fail(int(obj["code"]))
    raise StaticError(f"Unknown statement kind {kind!r}")


def _stmt_to_dict(stmt) -> dict:
    if isinstance(stmt, Set):
        return {"kind": "set", "var": stmt.var, "value": _expr_to_dict(stmt.value)}
    if isinstance(stmt, Store):
        return {
            "kind": "store",
            "region": stmt.region,
            "index": _expr_to_dict(stmt.index),
            "value": _expr_to_dict(stmt.value),
        }
    if isinstance(stmt, Loop):
        return {
            "kind": "loop",
            "var": stmt.var,
            "count": _expr_to_dict(stmt.count),
            "body": [_stmt_to_dict(s) for s in stmt.body],
        }
    if isinstance(stmt, Branch):
        return {
            "kind": "branch",
            "cond": _expr_to_dict(stmt.cond),
            "then": [_stmt_to_dict(s) for s in stmt.then],
            "orelse": [_stmt_to_dict(s) for s in stmt.orelse],
        }
    if isinstance(stmt, Fail):
        return {"kind": "fail", "code": stmt.code}
    raise StaticError(f"Unsupported statement object {stmt!r}")


def program_from_dict(obj: dict) -> Program:
    """Parse and statically validate a JSON Latent IR program object."""
    if not isinstance(obj, dict):
        raise StaticError("Program JSON must be an object.")
    regions = []
    for r in obj.get("regions", []):
        init_hex = r.get("init_hex")
        init_bytes = bytes.fromhex(init_hex) if init_hex is not None else None
        regions.append(
            Region(
                name=str(r["name"]),
                size=int(r["size"]),
                init=init_bytes,
                role=str(r.get("role", "scratch")),
            )
        )
    locals_tuple = tuple(str(v) for v in obj.get("locals", []))
    body_tuple = tuple(_stmt_from_dict(s) for s in obj.get("body", []))
    return Program(
        regions=tuple(regions),
        locals=locals_tuple,
        body=body_tuple,
        name=str(obj.get("name", "program")),
    )


def program_to_dict(program: Program) -> dict:
    """Serialize a validated Latent IR Program to strict JSON-ready dict."""
    return {
        "name": program.name,
        "regions": [
            {
                "name": r.name,
                "size": r.size,
                "role": r.role,
                "init_hex": r.init.hex() if r.init is not None else None,
            }
            for r in program.regions
        ],
        "locals": list(program.locals),
        "body": [_stmt_to_dict(s) for s in program.body],
    }


def _fmt_expr(expr) -> str:
    if isinstance(expr, Const):
        return str(expr.value)
    if isinstance(expr, Var):
        return expr.name
    if isinstance(expr, Load):
        return f"{expr.region}[{_fmt_expr(expr.index)}]"
    if isinstance(expr, BinOp):
        return f"({expr.op} {_fmt_expr(expr.left)} {_fmt_expr(expr.right)})"
    return repr(expr)


def _fmt_stmts(stmts, indent=0) -> list:
    pad = "  " * indent
    lines = []
    for s in stmts:
        if isinstance(s, Set):
            lines.append(f"{pad}SET {s.var} = {_fmt_expr(s.value)}")
        elif isinstance(s, Store):
            lines.append(f"{pad}STORE {s.region}[{_fmt_expr(s.index)}] = {_fmt_expr(s.value)}")
        elif isinstance(s, Loop):
            lines.append(f"{pad}LOOP {s.var} IN 0..{_fmt_expr(s.count)}:")
            lines.extend(_fmt_stmts(s.body, indent + 1))
        elif isinstance(s, Branch):
            lines.append(f"{pad}BRANCH {_fmt_expr(s.cond)}:")
            lines.extend(_fmt_stmts(s.then, indent + 1))
            if s.orelse:
                lines.append(f"{pad}ELSE:")
                lines.extend(_fmt_stmts(s.orelse, indent + 1))
        elif isinstance(s, Fail):
            lines.append(f"{pad}FAIL {s.code}")
    return lines


def render_program_text(program: Program) -> str:
    """Render a Latent IR Program into a concise, human-readable text listing."""
    lines = [f"PROGRAM {program.name}"]
    for r in program.regions:
        init_part = f" init=0x{r.init.hex()}" if r.init is not None else ""
        lines.append(f"  REGION {r.name} role={r.role} size={r.size}{init_part}")
    if program.locals:
        lines.append(f"  LOCALS {', '.join(program.locals)}")
    lines.append("BODY:")
    lines.extend(_fmt_stmts(program.body, indent=1))
    return "\n".join(lines) + "\n"
