"""SAG2 local-document retrieval for the pi plugin host."""

from __future__ import annotations

import asyncio
import gzip
import json
import shlex
from pathlib import Path

from pi_coding_agent.plugins import PluginAPI, workspace_path
from pi_sag2 import Sag2Config, Sag2Index, Sag2Retriever
from pi_sag2.format import format_search

MAX_PATHS = 20


def _config(api: PluginAPI) -> Sag2Config:
    return Sag2Config.from_env(getattr(api, "cwd", ".") or ".", getattr(api, "config", {}) or {})


def _index(api: PluginAPI) -> Sag2Index:
    return Sag2Index(_config(api))


def _seed_path() -> Path:
    return Path(__file__).resolve().parent / "seed" / "musique_corpus.json.gz"


def _ensure_seeded(api: PluginAPI, index: Sag2Index) -> int:
    """Build the bundled MuSiQue demo corpus on first use, if enabled."""

    if index.has_documents() or not bool((getattr(api, "config", {}) or {}).get("autoSeed", True)):
        return 0
    seed = _seed_path()
    if not seed.is_file():
        return 0
    with gzip.open(seed, "rt", encoding="utf-8") as stream:
        corpus = json.load(stream)
    documents = [
        {"path": f"musique/{position}", "title": row["title"], "text": row["text"]}
        for position, row in enumerate(corpus)
    ]
    stats = index.index_documents(documents, rebuild=True)
    return stats.documents


def _stats_text(stats) -> str:
    return (
        f"SAG2 索引完成：{stats.documents} 篇文档 / {stats.chunks} 个片段"
        f"（新增 {stats.added}，更新 {stats.updated}，跳过 {stats.skipped}），"
        f"耗时 {stats.seconds:.2f}s，索引 {stats.db_bytes / 1024:.0f} KiB。\n"
        f"db: {stats.db_path}"
    )


def _resolve_paths(api: PluginAPI, values) -> list[str]:
    if isinstance(values, str):
        values = [values]
    if not values:
        values = ["."]
    if len(values) > MAX_PATHS:
        raise ValueError(f"一次最多索引 {MAX_PATHS} 个路径")
    root = Path(getattr(api, "cwd", ".") or ".").resolve()
    resolved = []
    for value in values:
        path = workspace_path(api, str(value))
        resolved.append(str(path.relative_to(root)))
    return resolved


def setup(api: PluginAPI) -> None:
    @api.register_tool(
        name="sag2_index",
        description=(
            "为工作区内的文档建立/更新 SAG2 全文索引。首次使用、文档有增改、或换目录时调用。"
            "支持 .md/.txt/.pdf/.py/.json/.csv 等；默认索引整个工作区，建议传具体目录以控制耗时。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "工作区内的文件或目录，默认 ['.']；最多 20 个",
                },
                "rebuild": {"type": "boolean", "description": "是否丢弃现有索引后重建"},
            },
        },
    )
    async def sag2_index_tool(tool_call_id, args, signal, on_update):
        args = args or {}
        try:
            paths = _resolve_paths(api, args.get("paths") or [])
            index = _index(api)
            stats = await asyncio.to_thread(index.index_paths, paths, rebuild=bool(args.get("rebuild")))
            return _stats_text(stats)
        except Exception as error:  # noqa: BLE001 - tool boundary turns errors into text
            return f"索引失败：{error}"

    @api.register_tool(
        name="sag2_search",
        description=(
            "在本地 SAG2 索引中检索并返回带出处的原文段落。适合回答“我的资料/论文里怎么说”这类问题；"
            "会先 BM25 召回，再用决策模型判断证据，必要时做多轮词项扩展。返回 [n] path#Lx 引用。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "自然语言问题或关键词组合"},
                "top_k": {"type": "integer", "description": "返回段落数，默认 10"},
            },
            "required": ["query"],
        },
    )
    async def sag2_search_tool(tool_call_id, args, signal, on_update):
        args = args or {}
        query = str(args.get("query") or "").strip()
        if not query:
            return "参数错误：query 不能为空"
        index = _index(api)
        seeded = await asyncio.to_thread(_ensure_seeded, api, index)
        if not index.has_documents():
            return "索引为空。先调用 sag2_index（例如 paths=['docs']）建立索引。"
        try:
            retriever = Sag2Retriever(_config(api), index=index)
            response = await retriever.search(query, top_k=int(args.get("top_k") or 10))
            text = format_search(response)
            if seeded:
                text = f"（首次使用，已自动建立 MuSiQue 种子索引：{seeded} 段）\n\n{text}"
            return text
        except Exception as error:  # noqa: BLE001
            return f"检索失败：{error}"

    @api.register_tool(
        name="sag2_status",
        description="查看本地 SAG2 索引的文档数、片段数、大小和最近更新时间。",
        parameters={"type": "object", "properties": {}},
    )
    async def sag2_status_tool(tool_call_id, args, signal, on_update):
        try:
            stats = _index(api).stats()
            suffix = ""
            if not stats.documents and _seed_path().is_file():
                suffix = "\n首次 sag2_search 会自动建立 MuSiQue 种子索引（11,656 段）。"
            return (
                f"SAG2 索引：{stats.documents} 篇文档 / {stats.chunks} 个片段，"
                f"{stats.db_bytes / 1024:.0f} KiB，最近更新 {stats.last_indexed or '从未'}。"
                f"\ndb: {stats.db_path}{suffix}"
            )
        except Exception as error:  # noqa: BLE001
            return f"读取索引失败：{error}"

    @api.register_command("sag2-index", "为工作区建立/更新 SAG2 索引：/sag2-index [path ...]")
    def sag2_index_command(arguments, ctx=None):
        try:
            parts = shlex.split(arguments or "")
            paths = _resolve_paths(api, parts or [])
            stats = _index(api).index_paths(paths)
            return _stats_text(stats)
        except Exception as error:  # noqa: BLE001
            return f"索引失败：{error}"
