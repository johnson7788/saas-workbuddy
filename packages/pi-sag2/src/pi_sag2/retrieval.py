"""BM25 + decision-model evidence scoring + term expansion."""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable

import httpx

from .chunking import tokenize
from .config import Sag2Config
from .index import Sag2Index

CRITERION = (
    "Does this candidate itself supply a necessary fact in a fully supported answer chain "
    "for the question? Intermediate identification facts count. Topical association, "
    "background, or facts found only in other context passages do not."
)
CRITERIA = {
    "true": "The candidate itself supplies a necessary fact in a supported answer chain.",
    "false": "The candidate is related background, the wrong entity/relationship, or only useful via other passages.",
}


class JevError(RuntimeError):
    """The decision endpoint failed in a way that should degrade the search."""


@dataclass
class SearchResult:
    chunk_id: int
    path: str
    title: str
    heading: str
    text: str
    page: int | None
    start_line: int
    end_line: int
    score: float
    bm25_rank: int = 0
    hop: int = 0

    def citation(self) -> str:
        if self.page:
            return f"{self.path}#p{self.page}"
        return f"{self.path}#L{self.start_line}-L{self.end_line}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "chunkId": self.chunk_id,
            "path": self.path,
            "citation": self.citation(),
            "title": self.title,
            "heading": self.heading,
            "page": self.page,
            "text": self.text,
            "score": round(self.score, 4),
            "bm25Rank": self.bm25_rank,
            "hop": self.hop,
        }


@dataclass
class SearchResponse:
    query: str
    results: list[SearchResult]
    mode: str
    degraded: str = ""
    terms: list[str] = field(default_factory=list)
    elapsed_ms: int = 0
    usage: dict[str, Any] = field(default_factory=dict)


class JevScorer:
    """Client for an OpenAI-compatible ``/systemone`` decision endpoint.

    The payload matches the SAG2 paper's ``noul`` protocol: a shared ``state``
    string plus a map of candidate questions.  The response is expected to carry
    ``answers[candidate_id].noul`` in ``[0, 1]``.
    """

    def __init__(self, config: Sag2Config):
        endpoint = config.base_url.rstrip("/")
        if not endpoint.endswith(("/systemone", "/decisions")):
            endpoint = endpoint + "/systemone"
        self.endpoint = endpoint
        self.model = config.model
        self.api_key = config.api_key
        self.timeout = config.timeout
        self.batch_size = max(1, min(config.batch_size, 64))
        self.usage: dict[str, Any] = {"requests": 0, "input_tokens": 0, "output_tokens": 0}

    @property
    def available(self) -> bool:
        return bool(self.endpoint)

    async def score(self, question: str, candidates: list[dict], evidence: list[dict]) -> dict[int, float]:
        if not candidates:
            return {}
        state = json.dumps(
            {
                "original_question": question,
                "evidence": [
                    {
                        "passage_id": item["id"],
                        "title": item.get("title", ""),
                        "passage": item.get("text", "")[:3000],
                    }
                    for item in evidence[:10]
                ],
            },
            ensure_ascii=False,
        )
        scores: dict[int, float] = {}
        for start in range(0, len(candidates), self.batch_size):
            batch = candidates[start : start + self.batch_size]
            scores.update(await self._score_batch(question, state, batch))
        return scores

    async def _score_batch(self, question: str, state: str, batch: list[dict]) -> dict[int, float]:
        questions = {}
        for candidate in batch:
            questions[f"candidate_{candidate['id']}"] = {
                "type": "noul",
                "instructions": {
                    "question": CRITERION,
                    "candidate_title": candidate.get("title", ""),
                    "candidate_passage": candidate.get("text", "")[:6000],
                },
                "criteria": CRITERIA,
            }
        payload = {"model": self.model, "state": state, "questions": questions}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        response = None
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                for attempt in range(3):
                    response = await client.post(self.endpoint, json=payload, headers=headers)
                    if response.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                        await asyncio.sleep(1 + attempt)
                        continue
                    break
        except httpx.HTTPError as error:
            raise JevError(f"decision endpoint unreachable: {error}") from error
        assert response is not None
        if response.status_code == 400 and len(batch) > 1:
            middle = len(batch) // 2
            left = await self._score_batch(question, state, batch[:middle])
            right = await self._score_batch(question, state, batch[middle:])
            return {**left, **right}
        if response.status_code >= 400:
            detail = response.text[:500]
            raise JevError(f"decision endpoint HTTP {response.status_code}: {detail}")
        try:
            data = response.json()
        except ValueError as error:
            raise JevError("decision endpoint returned non-JSON") from error
        self.usage["requests"] += 1
        usage = data.get("usage") or {}
        self.usage["input_tokens"] += int(usage.get("input_tokens") or 0)
        self.usage["output_tokens"] += int(usage.get("output_tokens") or 0)
        answers = data.get("answers") or {}
        scores: dict[int, float] = {}
        for candidate in batch:
            key = f"candidate_{candidate['id']}"
            answer = answers.get(key) or {}
            value = answer.get("noul")
            if answer.get("type") != "noul" or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                scores[int(candidate["id"])] = 0.0
            else:
                scores[int(candidate["id"])] = float(value)
        return scores


class Sag2Retriever:
    def __init__(
        self,
        config: Sag2Config,
        *,
        index: Sag2Index | None = None,
        scorer: JevScorer | None = None,
    ):
        self.config = config
        self.index = index or Sag2Index(config)
        self.scorer = scorer if scorer is not None else (JevScorer(config) if config.decision_enabled else None)

    async def search(self, query: str, *, top_k: int | None = None, use_decision: bool = True) -> SearchResponse:
        started = time.perf_counter()
        top_k = max(1, top_k or self.config.top_k)
        candidates = self.index.search_bm25(query, self.config.candidate_k)
        if not candidates:
            return SearchResponse(query=query, results=[], mode="bm25", elapsed_ms=int((time.perf_counter() - started) * 1000))
        if not use_decision or self.scorer is None:
            results = [self._result(item, 1 / (60 + item["bm25_rank"])) for item in candidates[:top_k]]
            return SearchResponse(
                query=query,
                results=results,
                mode="bm25",
                degraded="decision model not configured; BM25-only",
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )

        try:
            scored = await self._score(query, candidates, evidence=[])
            if not scored:
                raise JevError("decision endpoint returned no scores")
            ranked = sorted(scored.values(), key=lambda item: (-item["jev_score"], item["bm25_rank"]))
            seeds = ranked[: self.config.seed_k]
            accumulated = {item["id"]: item for item in scored.values()}
            seen = set(accumulated)
            terms: list[str] = []
            for hop in range(1, self.config.max_hops + 1):
                terms = self._activation_terms(seeds, query)
                if not terms:
                    break
                new = self.index.search_terms(terms, self.config.term_limit, self.config.candidate_k, seen)
                if not new:
                    break
                seen.update(item["id"] for item in new)
                pool = {item["id"]: item for item in [*seeds, *new]}.values()
                rescored = await self._score(query, list(pool), evidence=seeds)
                for item in rescored.values():
                    item["hop"] = hop
                    accumulated[item["id"]] = item
                seeds = sorted(rescored.values(), key=lambda item: (-item["jev_score"], item["bm25_rank"]))[
                    : self.config.seed_k
                ]
            # Final rescoring with the accumulated evidence, as in the paper's last pass.
            final_pool = sorted(accumulated.values(), key=lambda item: (-item["jev_score"], item["bm25_rank"]))[
                : self.config.candidate_k
            ]
            final = await self._score(query, final_pool, evidence=seeds)
            merged = {**accumulated, **{item["id"]: item for item in final.values()}}
            ordered = sorted(merged.values(), key=lambda item: (-item["jev_score"], item["bm25_rank"]))
            results = [self._result(item, item["jev_score"]) for item in ordered[:top_k]]
            return SearchResponse(
                query=query,
                results=results,
                mode="sag2",
                terms=terms,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
                usage=dict(self.scorer.usage) if self.scorer else {},
            )
        except JevError as error:
            results = [self._result(item, 1 / (60 + item["bm25_rank"])) for item in candidates[:top_k]]
            return SearchResponse(
                query=query,
                results=results,
                mode="bm25",
                degraded=f"{error}; BM25-only",
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )

    async def _score(self, question: str, candidates: list[dict], evidence: list[dict]) -> dict[int, dict]:
        assert self.scorer is not None
        scores = await self.scorer.score(question, candidates, evidence)
        output = {}
        for candidate in candidates:
            item = dict(candidate)
            item["jev_score"] = float(scores.get(int(item["id"]), 0.0))
            item["hop"] = int(item.get("hop", 0))
            output[int(item["id"])] = item
        return output

    def _activation_terms(self, seeds: Iterable[dict], query: str) -> list[str]:
        query_terms = set(tokenize(query))
        weights: Counter[str] = Counter()
        for seed in seeds:
            counts = Counter(tokenize(seed.get("text", "")))
            score = max(0.05, float(seed.get("jev_score") or 0.0))
            for term, count in counts.items():
                if term in query_terms or len(term) < 2 and not ("\u4e00" <= term <= "\u9fff"):
                    continue
                weights[term] += score * (1 + math.log(count))
        ranked = sorted(weights.items(), key=lambda item: (-item[1], item[0]))
        return [term for term, _ in ranked[: self.config.term_limit]]

    def _result(self, candidate: dict, score: float) -> SearchResult:
        return SearchResult(
            chunk_id=int(candidate["id"]),
            path=candidate["path"],
            title=candidate["title"],
            heading=candidate.get("heading", ""),
            text=candidate["text"],
            page=candidate.get("page"),
            start_line=int(candidate.get("start_line", 1)),
            end_line=int(candidate.get("end_line", 1)),
            score=float(score),
            bm25_rank=int(candidate.get("bm25_rank", 0)),
            hop=int(candidate.get("hop", 0)),
        )
