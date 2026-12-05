"""Text extraction, sentence-preserving chunks and lexical tokens."""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import jieba
import regex

jieba.setLogLevel(logging.WARNING)
jieba.finalseg.re_skip = re.compile(r"([a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*%?)")
TOKENIZER = jieba.Tokenizer()

TEXT_SUFFIXES = {
    ".md",
    ".markdown",
    ".txt",
    ".rst",
    ".py",
    ".json",
    ".jsonl",
    ".csv",
    ".tsv",
    ".yaml",
    ".yml",
    ".toml",
    ".html",
    ".htm",
    ".sql",
}
PDF_SUFFIXES = {".pdf"}
HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
SENTENCE = re.compile(r"(?<=[。！？!?；;.])\s+")
STOPWORDS = set(
    "的 了 是 在 和 与 或 哪 什么 哪个 哪些 如何 怎么 为什么 是否 这 那 一个 一种 请 我 你 他 它 吗 呢 吧 地 得 "
    "the a an of in on at to for and or is are was were be by with from which what who how when "
    "where does do did that this it as".split()
)
HAS_SEPARATOR = re.compile(r"[._-]")
SEPARATORS = re.compile(r"[._-]")
HAS_LATIN = re.compile(r"[a-z]")
HAS_CONTENT = regex.compile(r"[\p{L}\p{N}]")


@lru_cache(maxsize=8192)
def _cached_tokenize(text: str) -> tuple[str, ...]:
    words = []
    for word in TOKENIZER.cut(unicodedata.normalize("NFKC", text).lower(), HMM=True):
        if HAS_SEPARATOR.search(word):
            words.extend(
                part for part in SEPARATORS.split(word) if len(part) >= 2 and HAS_LATIN.search(part)
            )
        for length in (2, 3):
            if len(word) > length:
                words.extend(
                    word[index : index + length]
                    for index in range(len(word) - length + 1)
                    if TOKENIZER.FREQ.get(word[index : index + length], 0) > 0
                )
        words.append(word)
    return tuple(word for word in words if HAS_CONTENT.search(word) and word not in STOPWORDS)


def tokenize(text: str) -> list[str]:
    return list(_cached_tokenize(text))


def index_text(text: str) -> str:
    return " ".join(tokenize(text))


def match_query(text: str) -> str:
    terms = list(dict.fromkeys(tokenize(text)))[:80]
    return " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)

@dataclass(frozen=True)
class ChunkDraft:
    text: str
    heading: str = ""
    page: int | None = None
    start_line: int = 1
    end_line: int = 1


def _clean(text: str) -> str:
    return text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")


def _sentence_split(text: str) -> list[str]:
    parts = SENTENCE.split(text)
    return [part for part in parts if part]


def _hard_split(text: str, target: int) -> list[str]:
    return [text[start : start + target] for start in range(0, len(text), target)]


def chunk_body(body: str, target: int, *, heading: str = "", page: int | None = None, base_line: int = 1) -> list[ChunkDraft]:
    """Pack paragraphs/sentences into chunks no longer than ``target``.

    Line numbers are approximate but monotonic: they are derived from newlines
    before the chunk in the source body, which is enough for ``path#Lx``
    citations in a tool result.
    """

    body = _clean(body)
    if not body.strip():
        return []
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", body):
        paragraph = paragraph.strip("\n")
        if not paragraph.strip():
            continue
        if len(paragraph) <= target:
            units.append(paragraph)
            continue
        for sentence in _sentence_split(paragraph):
            if len(sentence) <= target:
                units.append(sentence)
            else:
                units.extend(_hard_split(sentence, target))

    chunks: list[ChunkDraft] = []
    buffer = ""
    buffer_offset = 0
    cursor = 0
    for unit in units:
        position = body.find(unit, cursor)
        if position < 0:
            position = cursor
        cursor = position + len(unit)
        candidate = f"{buffer}\n\n{unit}".strip() if buffer else unit
        if buffer and len(candidate) > target:
            start = base_line + body[:buffer_offset].count("\n")
            end = start + buffer.count("\n")
            chunks.append(ChunkDraft(buffer.strip(), heading, page, start, end))
            buffer = unit
            buffer_offset = position
        else:
            if not buffer:
                buffer_offset = position
            buffer = candidate
    if buffer:
        start = base_line + body[:buffer_offset].count("\n")
        end = start + buffer.count("\n")
        chunks.append(ChunkDraft(buffer.strip(), heading, page, start, end))
    return chunks


def _markdown_sections(text: str) -> list[tuple[str, str, int]]:
    """Return ``(heading_path, body, start_line)`` sections."""

    sections: list[tuple[str, str, int]] = []
    stack: list[tuple[int, str]] = []
    body: list[str] = []
    start_line = 1
    in_fence = False

    def flush() -> None:
        nonlocal body
        if body:
            sections.append((" > ".join(name for _, name in stack), "\n".join(body), start_line))
        body = []

    for number, line in enumerate(text.splitlines(), 1):
        if FENCE.match(line):
            in_fence = not in_fence
        match = None if in_fence else HEADING.match(line)
        if match:
            flush()
            level = len(match.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, match.group(2).strip()))
            start_line = number + 1
        else:
            body.append(line)
    flush()
    return sections


def read_document(path: Path, target: int = 2200) -> tuple[str, list[ChunkDraft]]:
    """Extract ``(title, chunks)`` from Markdown, text, code or PDF."""

    suffix = path.suffix.lower()
    if suffix in PDF_SUFFIXES:
        try:
            from pypdf import PdfReader
        except ImportError as error:  # pragma: no cover - dependency is declared
            raise ValueError("PDF support needs pypdf: pip install pypdf") from error
        reader = PdfReader(str(path))
        title = str((reader.metadata or {}).get("/Title") or path.stem).strip()
        chunks: list[ChunkDraft] = []
        for page_number, page in enumerate(reader.pages, 1):
            text = _clean(page.extract_text() or "")
            chunks.extend(chunk_body(text, target, heading=f"page {page_number}", page=page_number))
        return title, chunks

    if suffix not in TEXT_SUFFIXES:
        raise ValueError(f"unsupported file type: {suffix or path.name}")

    text = _clean(path.read_text(encoding="utf-8", errors="replace"))
    if suffix in {".md", ".markdown"}:
        title = path.stem
        for line in text.splitlines():
            match = HEADING.match(line)
            if match and len(match.group(1)) == 1:
                title = match.group(2).strip()
                break
        chunks = []
        for heading, body, start_line in _markdown_sections(text):
            chunks.extend(chunk_body(body, target, heading=heading, base_line=start_line))
        return title, chunks

    return path.stem, chunk_body(text, target, base_line=1)
