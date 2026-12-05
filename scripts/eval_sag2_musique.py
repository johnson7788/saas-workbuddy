#!/usr/bin/env python3
"""Evaluate pi-sag2 on the official MuSiQue 1,000-question split.

This is the bridge between the paper benchmark and the plugin: it builds the
same corpus into ``pi_sag2`` and reports passage-title recall, optionally next
to the official SAG2 run's per-question details.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

from pi_sag2 import Sag2Config, Sag2Index, Sag2Retriever

def load_musique(dataset_dir: Path, limit: int):
    corpus = json.loads((dataset_dir / "musique_corpus.json").read_text())
    samples = json.loads((dataset_dir / "musique.json").read_text())
    if limit:
        samples = samples[:limit]
    documents = [
        {"path": f"musique/{index}", "title": row["title"], "text": row["text"]}
        for index, row in enumerate(corpus)
    ]

    def norm(value: str) -> str:
        return " ".join(str(value or "").split())

    exact: dict[tuple[str, str], str] = {}
    by_title: dict[str, list[str]] = {}
    for index, row in enumerate(corpus):
        path = f"musique/{index}"
        exact[(norm(row["title"]), norm(row["text"]))] = path
        by_title.setdefault(norm(row["title"]), []).append(path)

    questions = []
    for sample in samples:
        gold_titles = []
        gold_paths: set[str] = set()
        for paragraph in sample.get("paragraphs") or []:
            if not paragraph.get("is_supporting"):
                continue
            title = paragraph["title"]
            text = paragraph.get("paragraph_text") or paragraph.get("text") or ""
            gold_titles.append(title)
            path = exact.get((norm(title), norm(text)))
            if path:
                gold_paths.add(path)
            else:
                candidates = by_title.get(norm(title), [])
                if len(candidates) == 1:
                    gold_paths.add(candidates[0])
                else:
                    gold_paths.update(candidates)
        questions.append(
            {
                "id": sample.get("id") or sample.get("_id"),
                "question": sample["question"],
                "goldTitles": gold_titles,
                "goldPaths": sorted(gold_paths),
            }
        )
    return documents, questions


def recall(gold_paths: set[str], retrieved: list[str], k: int) -> tuple[float, float]:
    top = set(retrieved[:k])
    return len(gold_paths & top) / len(gold_paths), 1.0 if gold_paths <= top else 0.0


async def evaluate(args):
    dataset_dir = Path(args.dataset_dir)
    documents, questions = load_musique(dataset_dir, args.limit)
    config = Sag2Config.from_env(
        args.root,
        {"dbPath": args.db, "baseUrl": os.environ.get("SAG2_BASE_URL", ""), "maxHops": args.max_hops, "bm25Fusion": args.bm25_fusion},
    )
    index = Sag2Index(config)
    started = time.perf_counter()
    stats = index.index_documents(documents, rebuild=True)
    print(f"indexed {stats.documents} documents / {stats.chunks} chunks in {stats.seconds:.1f}s", flush=True)
    retriever = Sag2Retriever(config, index=index)
    semaphore = asyncio.Semaphore(max(1, args.concurrency))
    details = []

    async def one(item):
        async with semaphore:
            response = await retriever.search(item["question"], top_k=10, use_decision=not args.bm25)
            paths = [result.path for result in response.results]
            gold_paths = set(item["goldPaths"])
            scores = {}
            for k in (1, 2, 5, 10):
                scores[f"Recall@{k}"], scores[f"AllEvidence@{k}"] = recall(gold_paths, paths, k)
            return {
                "id": item["id"],
                "question": item["question"],
                "goldTitles": item["goldTitles"],
                "goldPaths": item["goldPaths"],
                "retrieved": [result.as_dict() for result in response.results],
                "mode": response.mode,
                "degraded": response.degraded,
                "metrics": scores,
            }

    details = await asyncio.gather(*(one(item) for item in questions))
    n = len(details)
    summary = {
        f"Recall@{k}": round(sum(row["metrics"][f"Recall@{k}"] for row in details) / n, 4) for k in (1, 2, 5, 10)
    }
    summary.update(
        {f"AllEvidence@{k}": round(sum(row["metrics"][f"AllEvidence@{k}"] for row in details) / n, 4) for k in (1, 2, 5, 10)}
    )
    summary["questions"] = n
    summary["seconds"] = round(time.perf_counter() - started, 1)
    summary["index"] = stats.as_dict()
    summary["degraded"] = sum(1 for row in details if row["degraded"])
    output = {"summary": summary, "details": details}
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.baseline_details:
        rows = [json.loads(line) for line in Path(args.baseline_details).read_text().splitlines()]
        by_id = {row.get("dataset_sample_id"): row for row in rows}
        matched = [by_id[row["id"]] for row in details if row["id"] in by_id]
        if matched:
            base_r10 = sum(row["metrics"]["Recall@10"] for row in matched) / len(matched)
            base_ae10 = sum(row["all_evidence_metrics"]["AllEvidence@10"] for row in matched) / len(matched)
            print(f"baseline on same {len(matched)} questions: R@10={base_r10:.4f} AE@10={base_ae10:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default=os.environ.get("SAG2_MUSIQUE_DIR", ""))
    parser.add_argument("--root", default=".")
    parser.add_argument("--db", default="/tmp/sag2-musique.sqlite")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-hops", type=int, default=2)
    parser.add_argument("--bm25-fusion", type=float, default=1.0)
    parser.add_argument("--baseline-details", default="")
    parser.add_argument("--bm25", action="store_true", help="diagnostic: BM25 only")
    parser.add_argument("--output", default="sag2-musique-eval.json")
    args = parser.parse_args()
    if not args.dataset_dir:
        parser.error("--dataset-dir or SAG2_MUSIQUE_DIR is required")
    asyncio.run(evaluate(args))


if __name__ == "__main__":
    main()
