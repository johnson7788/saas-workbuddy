"""``python -m pi_sag2`` command line interface."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from .config import Sag2Config
from .format import format_search
from .index import Sag2Index
from .retrieval import Sag2Retriever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pi-sag2", description="SAG2 local document retrieval")
    parser.add_argument("--db", default=None, help="index path (default: .pi/sag2/index.sqlite)")
    parser.add_argument("--root", default=".", help="workspace root")
    sub = parser.add_subparsers(dest="command", required=True)

    index = sub.add_parser("index", help="build or update the index")
    index.add_argument("paths", nargs="*", default=["."], help="files or directories")
    index.add_argument("--rebuild", action="store_true", help="drop the existing index first")
    index.add_argument("--json", action="store_true")

    search = sub.add_parser("search", help="search the index")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=10)
    search.add_argument("--no-decision", action="store_true", help="BM25 only")
    search.add_argument("--json", action="store_true")

    status = sub.add_parser("stats", help="show index stats")
    status.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides = {"dbPath": args.db} if args.db else {}
    config = Sag2Config.from_env(args.root, overrides)
    index = Sag2Index(config)
    if args.command == "index":
        stats = index.index_paths(args.paths or ["."], rebuild=args.rebuild)
        if args.json:
            print(json.dumps(stats.as_dict(), ensure_ascii=False, indent=2))
        else:
            print(
                f"indexed {stats.documents} documents / {stats.chunks} chunks "
                f"(+{stats.added} new, {stats.updated} updated, {stats.skipped} skipped) in {stats.seconds:.2f}s"
            )
            print(stats.db_path)
        return 0
    if args.command == "stats":
        stats = index.stats()
        if args.json:
            print(json.dumps(stats.as_dict(), ensure_ascii=False, indent=2))
        else:
            print(
                f"documents={stats.documents} chunks={stats.chunks} "
                f"db={stats.db_bytes / 1024:.0f} KiB last_indexed={stats.last_indexed or '-'}"
            )
        return 0
    if args.command == "search":
        retriever = Sag2Retriever(config, index=index)
        response = asyncio.run(retriever.search(args.query, top_k=args.top_k, use_decision=not args.no_decision))
        if args.json:
            print(
                json.dumps(
                    {
                        "query": response.query,
                        "mode": response.mode,
                        "degraded": response.degraded,
                        "terms": response.terms,
                        "results": [result.as_dict() for result in response.results],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(format_search(response))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
