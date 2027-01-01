"""RAICL exemplar index and retriever for cross-domain Latent IR synthesis.

Mirrors the Sentence-BERT + FAISS retrieval layer from cross-domain weird-machine
transfer work, with a deterministic zero-dependency TF-IDF cosine fallback when
sentence-transformers or faiss are not installed.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re
from typing import Any

from .capability import sha256_bytes

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def build_query_text(spec: dict[str, Any], capability_profile: dict[str, Any]) -> str:
    """Build a canonical text signature combining task intent and target capabilities."""
    parts = [
        f"task {spec.get('id', '')}",
        f"tier {spec.get('tier', 1)}",
        str(spec.get("description", "")),
    ]
    regions = spec.get("required_regions") or (spec.get("reference_program") or {}).get("regions") or []
    for reg in regions:
        if isinstance(reg, dict):
            parts.append(f"region {reg.get('name', '')} role {reg.get('role', '')} size {reg.get('size', '')}")
    ops = capability_profile.get("supported_ir_ops") or []
    parts.append("ops " + " ".join(f"op_{op.lower()}" for op in ops))
    parts.append(f"control_flow {capability_profile.get('control_flow_mechanism', '')}")
    parts.append(f"cost_unit {(capability_profile.get('cost_model') or {}).get('unit', '')}")
    return " ".join(p for p in parts if p)


def _sbert_faiss_available() -> bool:
    try:
        import faiss  # noqa: F401
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False


def _resolve_backend(requested: str) -> str:
    req = (requested or "auto").strip().lower()
    if req == "auto":
        return "sbert-faiss" if _sbert_faiss_available() else "tfidf"
    if req in ("tfidf", "sbert-faiss"):
        if req == "sbert-faiss" and not _sbert_faiss_available():
            raise RuntimeError(
                "RAICL backend 'sbert-faiss' requires 'sentence-transformers' and 'faiss-cpu'. "
                "Install them or use '--raicl-backend tfidf'."
            )
        return req
    raise ValueError(f"Unsupported RAICL backend: {requested!r}")


class ExemplarIndex:
    """Verified Latent IR exemplar store supporting dense (SBERT+FAISS) and TF-IDF retrieval."""

    def __init__(
        self,
        exemplars: list[dict[str, Any]],
        backend: str = "auto",
        sbert_model: str = "all-MiniLM-L6-v2",
    ):
        self.exemplars = list(exemplars)
        self.requested_backend = backend
        self.backend = _resolve_backend(backend)
        self.sbert_model = sbert_model
        self._idf: dict[str, float] = {}
        self._tfidf_vectors: list[dict[str, float]] = []
        self._sbert = None
        self._faiss_index = None
        self._build_vectors()

    def _build_vectors(self) -> None:
        if not self.exemplars:
            return
        if self.backend == "sbert-faiss":
            import faiss
            import numpy as np
            from sentence_transformers import SentenceTransformer

            self._sbert = SentenceTransformer(self.sbert_model)
            texts = [ex["query_text"] for ex in self.exemplars]
            emb = self._sbert.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
            emb = np.asarray(emb, dtype="float32")
            index = faiss.IndexFlatIP(emb.shape[1])
            index.add(emb)
            self._faiss_index = index
            return

        # Pure-Python deterministic TF-IDF unit vectors
        n = len(self.exemplars)
        doc_tokens = [_tokenize(ex["query_text"]) for ex in self.exemplars]
        df: Counter[str] = Counter()
        for toks in doc_tokens:
            for tok in set(toks):
                df[tok] += 1
        self._idf = {tok: math.log((n + 1.0) / (cnt + 1.0)) + 1.0 for tok, cnt in df.items()}
        self._tfidf_vectors = [self._to_tfidf_unit(toks) for toks in doc_tokens]

    def _to_tfidf_unit(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        tf = Counter(tokens)
        vec = {tok: (cnt / len(tokens)) * self._idf.get(tok, 1.0) for tok, cnt in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm == 0.0:
            return {}
        return {tok: val / norm for tok, val in vec.items()}

    def _score_all(self, query_text: str) -> list[float]:
        if not self.exemplars:
            return []
        if self.backend == "sbert-faiss":
            import numpy as np

            q = self._sbert.encode([query_text], convert_to_numpy=True, normalize_embeddings=True)
            q = np.asarray(q, dtype="float32")
            scores, indices = self._faiss_index.search(q, len(self.exemplars))
            out = [0.0] * len(self.exemplars)
            for sc, idx in zip(scores[0].tolist(), indices[0].tolist()):
                if 0 <= idx < len(out):
                    out[idx] = float(sc)
            return out

        q_vec = self._to_tfidf_unit(_tokenize(query_text))
        scores_list = []
        for d_vec in self._tfidf_vectors:
            dot = sum(val * d_vec.get(tok, 0.0) for tok, val in q_vec.items())
            scores_list.append(float(dot))
        return scores_list

    def retrieve(
        self,
        spec: dict[str, Any],
        capability_profile: dict[str, Any],
        k: int = 3,
        exclude_same_task: bool = True,
        cross_target_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k verified exemplars with strict leakage controls."""
        if k <= 0 or not self.exemplars:
            return []
        query_text = build_query_text(spec, capability_profile)
        scores = self._score_all(query_text)
        cur_task = spec.get("id")
        cur_target = capability_profile.get("target_id")

        ranked = []
        for idx, (ex, sim) in enumerate(zip(self.exemplars, scores)):
            if exclude_same_task and cur_task and ex.get("task_id") == cur_task:
                continue
            if cross_target_only and cur_target and ex.get("target_id") == cur_target:
                continue
            ranked.append((sim, bool(ex.get("live_verified", False)), -idx, ex))

        ranked.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        results = []
        for sim, _lv, _neg_idx, ex in ranked[:k]:
            item = dict(ex)
            item["similarity"] = round(float(sim), 4)
            results.append(item)
        return results

    @staticmethod
    def format_prompt_exemplars(retrieved: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Format retrieved exemplars into compact dicts for build_synth_user_prompt."""
        formatted = []
        for ex in retrieved:
            entry: dict[str, Any] = {
                "exemplar_id": ex["exemplar_id"],
                "source_target_id": ex["target_id"],
                "task_id": ex["task_id"],
                "tier": ex.get("tier", 1),
                "similarity": ex.get("similarity", 0.0),
                "status": ex["status"],
                "live_verified": bool(ex.get("live_verified", False)),
                "supported_ir_ops": ex.get("supported_ir_ops", []),
            }
            if ex.get("cost") is not None:
                entry["cost"] = ex["cost"]
            if ex["status"] == "accepted" and ex.get("program") is not None:
                entry["program"] = ex["program"]
            else:
                entry["reason"] = ex.get("reason", "Target capability profile does not support this task.")
            formatted.append(entry)
        return formatted

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "raicl-index/0.1",
            "exemplar_count": len(self.exemplars),
            "exemplars": self.exemplars,
        }
        raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
        payload["index_sha256"] = sha256_bytes(raw)
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(
        cls,
        path: Path,
        backend: str = "auto",
        sbert_model: str = "all-MiniLM-L6-v2",
    ) -> "ExemplarIndex":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data.get("exemplars", []), backend=backend, sbert_model=sbert_model)

    @classmethod
    def from_run_dirs(
        cls,
        run_dirs: list[Path],
        benchmarks_dir: Path | None = None,
        profiles_dir: Path | None = None,
        backend: str = "auto",
        sbert_model: str = "all-MiniLM-L6-v2",
    ) -> "ExemplarIndex":
        """Build a deduplicated exemplar index from verified synthesis run directories."""
        specs_by_id: dict[str, dict[str, Any]] = {}
        if benchmarks_dir and Path(benchmarks_dir).exists():
            for sp in sorted(Path(benchmarks_dir).glob("*.json")):
                spec = json.loads(sp.read_text(encoding="utf-8"))
                if "id" in spec:
                    specs_by_id[spec["id"]] = spec

        profiles_by_id: dict[str, dict[str, Any]] = {}
        if profiles_dir and Path(profiles_dir).exists():
            for pp in sorted(Path(profiles_dir).glob("*.json")):
                prof = json.loads(pp.read_text(encoding="utf-8"))
                if "target_id" in prof:
                    profiles_by_id[prof["target_id"]] = prof

        best_by_key: dict[tuple[str, str], dict[str, Any]] = {}

        for root in run_dirs:
            root_path = Path(root)
            if not root_path.exists():
                continue
            for manifest_path in sorted(root_path.rglob("synthesis_manifest.json")):
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                status = manifest.get("status")
                if status not in ("accepted", "refused_infeasible", "refused_capability_gate"):
                    continue

                run_folder = manifest_path.parent
                prog_path = run_folder / "program.json"
                program = None
                if status == "accepted":
                    if not prog_path.exists():
                        continue
                    program = json.loads(prog_path.read_text(encoding="utf-8"))

                live_verified = False
                live_path = run_folder / "live_verification.json"
                if live_path.exists():
                    live_report = json.loads(live_path.read_text(encoding="utf-8"))
                    live_verified = live_report.get("verdict") == "live_verified"

                task_id = manifest["task_id"]
                target_id = manifest["target_id"]
                spec = specs_by_id.get(task_id, {"id": task_id, "tier": manifest.get("tier", 1), "description": task_id})
                profile = profiles_by_id.get(
                    target_id,
                    {"target_id": target_id, "supported_ir_ops": [], "control_flow_mechanism": ""},
                )

                reason = ""
                if manifest.get("attempts"):
                    reason = manifest["attempts"][-1].get("reason", "")

                cost = manifest.get("cost")
                total_cost = cost.get("total_cost") if isinstance(cost, dict) else None

                exemplar = {
                    "exemplar_id": f"{target_id}__{task_id}",
                    "task_id": task_id,
                    "target_id": target_id,
                    "tier": manifest.get("tier", 1),
                    "status": status,
                    "live_verified": live_verified,
                    "supported_ir_ops": profile.get("supported_ir_ops", []),
                    "cost": {"total_cost": total_cost, "unit": cost.get("unit", "")} if isinstance(cost, dict) else None,
                    "program": program,
                    "reason": reason,
                    "source_dir": str(run_folder),
                    "query_text": build_query_text(spec, profile),
                }

                key = (target_id, task_id)
                prev = best_by_key.get(key)
                if prev is None:
                    best_by_key[key] = exemplar
                else:
                    # Prefer accepted over refusal, live_verified over unverified, lower cost over higher cost
                    def _rank(ex: dict[str, Any]) -> tuple[int, int, int]:
                        acc = 1 if ex["status"] == "accepted" else 0
                        lv = 1 if ex["live_verified"] else 0
                        c = ex["cost"]["total_cost"] if ex.get("cost") and ex["cost"].get("total_cost") is not None else 10**9
                        return (acc, lv, -c)

                    if _rank(exemplar) > _rank(prev):
                        best_by_key[key] = exemplar

        ordered = [best_by_key[k] for k in sorted(best_by_key)]
        return cls(ordered, backend=backend, sbert_model=sbert_model)
