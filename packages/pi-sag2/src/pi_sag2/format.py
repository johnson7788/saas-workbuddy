"""Markdown rendering for tool results."""

from __future__ import annotations

from .retrieval import SearchResponse


def _excerpt(text: str, limit: int = 700) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def format_search(response: SearchResponse, *, excerpt_chars: int = 700) -> str:
    if not response.results:
        return "SAG2 没有找到匹配段落。先确认索引已建立，或换一个更具体的关键词。"
    lines = [f"SAG2 检索：{response.query}", f"模式：{response.mode}　耗时：{response.elapsed_ms} ms"]
    if response.degraded:
        lines.append(f"降级：{response.degraded}")
    if response.terms:
        lines.append("扩展词：" + "、".join(response.terms[:12]))
    lines.append("")
    for number, result in enumerate(response.results, 1):
        header = f"[{number}] {result.citation()}　{result.title}"
        if result.heading:
            header += f"　· {result.heading}"
        lines.append(header)
        lines.append(f"score={result.score:.4f}　bm25_rank={result.bm25_rank + 1}　hop={result.hop}")
        lines.append(_excerpt(result.text, excerpt_chars))
        lines.append("")
    return "\n".join(lines).rstrip()
