"""Offline tests for the pi-sag2 index, retriever and plugin tools."""

from __future__ import annotations

import asyncio
from pathlib import Path

from pi_sag2 import Sag2Config, Sag2Index, Sag2Retriever
from pi_sag2.format import format_search


def _workspace(tmp_path: Path) -> Path:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text(
        "# PI3K pathway\n\n"
        "Drug A activates PI3K and AKT signalling in cancer cells.\n\n"
        "## Proliferation\n\n"
        "Activation of AKT increases cell proliferation in the assay.\n",
        encoding="utf-8",
    )
    (docs / "b.txt").write_text(
        "Drug B inhibits proliferation in the same cell line. "
        "The effect is independent of PI3K.\n",
        encoding="utf-8",
    )
    return tmp_path


def test_index_and_bm25_search(tmp_path):
    root = _workspace(tmp_path)
    config = Sag2Config.from_env(root, {"dbPath": "index.sqlite", "baseUrl": ""})
    index = Sag2Index(config)
    stats = index.index_paths(["docs"])
    assert stats.documents == 2
    assert stats.chunks >= 2
    response = asyncio.run(Sag2Retriever(config, index=index).search("PI3K", use_decision=False))
    assert response.results
    assert response.results[0].path.endswith("a.md")
    assert "#L" in response.results[0].citation()
    assert "SAG2" in format_search(response)


def test_incremental_index_skips_unchanged(tmp_path):
    root = _workspace(tmp_path)
    config = Sag2Config.from_env(root, {"dbPath": "index.sqlite", "baseUrl": ""})
    index = Sag2Index(config)
    first = index.index_paths(["docs"])
    second = index.index_paths(["docs"])
    assert first.added == 2
    assert second.skipped == 2
    (root / "docs" / "b.txt").write_text("Drug C inhibits AKT.", encoding="utf-8")
    third = index.index_paths(["docs"])
    assert third.updated == 1


class _FakeScorer:
    def __init__(self):
        self.usage = {"requests": 1, "input_tokens": 0, "output_tokens": 0}

    async def score(self, question, candidates, evidence):
        return {
            int(candidate["id"]): (0.95 if "PI3K" in candidate["text"] or "AKT" in candidate["text"] else 0.1)
            for candidate in candidates
        }


def test_decision_scoring_and_expansion(tmp_path):
    root = _workspace(tmp_path)
    config = Sag2Config.from_env(root, {"dbPath": "index.sqlite", "baseUrl": "http://example.invalid/v1", "maxHops": 1})
    index = Sag2Index(config)
    index.index_paths(["docs"])
    retriever = Sag2Retriever(config, index=index, scorer=_FakeScorer())
    response = asyncio.run(retriever.search("Which drug activates AKT?", top_k=2))
    assert response.mode == "sag2"
    assert response.results
    assert response.results[0].score >= 0.9


class _FakeAPI:
    def __init__(self, cwd: Path):
        self.cwd = cwd
        self.config = {"dbPath": "index.sqlite", "baseUrl": ""}
        self.tools = {}
        self.commands = {}

    def register_tool(self, name=None, description="", parameters=None, **kwargs):
        def decorator(function):
            self.tools[name] = function
            return function

        return decorator

    def register_command(self, name, description="", handler=None):
        def decorator(function):
            self.commands[name] = function
            return function

        if handler is not None:
            self.commands[name] = handler
            return handler
        return decorator


def test_plugin_tools(tmp_path):
    import importlib.util

    plugin_path = Path(__file__).resolve().parents[1] / "plugins" / "sag2" / "main.py"
    spec = importlib.util.spec_from_file_location("sag2_plugin", plugin_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    setup = module.setup

    root = _workspace(tmp_path)
    api = _FakeAPI(root)
    setup(api)
    assert {"sag2_index", "sag2_search", "sag2_status"} <= set(api.tools)
    indexed = asyncio.run(api.tools["sag2_index"]("call-1", {"paths": ["docs"]}, None, None))
    assert "2 篇文档" in indexed
    found = asyncio.run(api.tools["sag2_search"]("call-2", {"query": "PI3K", "top_k": 3}, None, None))
    assert "a.md" in found
    status = asyncio.run(api.tools["sag2_status"]("call-3", {}, None, None))
    assert "2 篇文档" in status
