"""Configuration for the SAG2 index and retriever."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping


def _first(mapping: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] not in (None, ""):
            return mapping[key]
    return default


def _env(*names: str) -> str:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return ""


def _int(value: Any, default: int, minimum: int = 1) -> int:
    try:
        return max(minimum, int(value))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Sag2Config:
    """Resolved SAG2 settings.

    ``root`` is the workspace the index belongs to.  ``db_path`` may be absolute
    or relative to ``root``.  The decision model is optional: when ``base_url``
    is empty the retriever degrades to BM25-only, which keeps the harness usable
    offline while making the degradation explicit in the tool output.
    """

    root: Path
    db_path: Path
    base_url: str = ""
    model: str = "qwen-decision"
    api_key: str = ""
    top_k: int = 10
    candidate_k: int = 100
    seed_k: int = 10
    term_limit: int = 20
    max_hops: int = 2
    timeout: float = 60.0
    chunk_chars: int = 2200
    batch_size: int = 32
    bm25_fusion: float = 0.0

    @classmethod
    def from_env(
        cls,
        root: str | Path,
        overrides: Mapping[str, Any] | None = None,
    ) -> "Sag2Config":
        root_path = Path(root).expanduser().resolve()
        values = dict(overrides or {})
        db_value = _first(values, "dbPath", "db_path", default=_env("SAG2_DB") or ".pi/sag2/index.sqlite")
        db_path = Path(str(db_value)).expanduser()
        if not db_path.is_absolute():
            db_path = root_path / db_path
        base_url = str(_first(values, "baseUrl", "base_url", default=_env("SAG2_BASE_URL", "SAG2_JEV_BASE_URL")))
        config = cls(
            root=root_path,
            db_path=db_path.resolve(),
            base_url=base_url.strip(),
            model=str(_first(values, "model", default=_env("SAG2_MODEL", "SAG2_JEV_MODEL") or "qwen-decision")),
            api_key=str(_first(values, "apiKey", "api_key", default=_env("SAG2_API_KEY", "SAG2_JEV_API_KEY"))),
            top_k=_int(_first(values, "topK", "top_k", default=_env("SAG2_TOP_K")), 10),
            candidate_k=_int(_first(values, "candidateK", "candidate_k", default=_env("SAG2_CANDIDATES")), 100),
            seed_k=_int(_first(values, "seedK", "seed_k", default=_env("SAG2_SEEDS")), 10),
            term_limit=_int(_first(values, "termLimit", "term_limit", default=_env("SAG2_TERMS")), 20),
            max_hops=_int(_first(values, "maxHops", "max_hops", default=_env("SAG2_HOPS")), 2, minimum=0),
            timeout=float(_first(values, "timeout", default=_env("SAG2_TIMEOUT")) or 60),
            chunk_chars=_int(_first(values, "chunkChars", "chunk_chars", default=_env("SAG2_CHUNK_CHARS")), 2200),
            batch_size=_int(_first(values, "batchSize", "batch_size", default=_env("SAG2_BATCH")), 32),
            bm25_fusion=float(_first(values, "bm25Fusion", "bm25_fusion", default=_env("SAG2_BM25_FUSION")) or 0),
        )
        return config

    @property
    def decision_enabled(self) -> bool:
        return bool(self.base_url)

    def with_overrides(self, **changes: Any) -> "Sag2Config":
        return replace(self, **changes)
