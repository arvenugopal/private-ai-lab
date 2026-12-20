"""Load local files and split them into overlapping, citable chunks."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".md", ".txt", ".pdf", ".rst", ".csv", ".json", ".yaml", ".yml"}
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass(frozen=True)
class Section:
    text: str
    source: str  # file name shown in citations
    location: str  # "page 3" or a markdown heading


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    source: str
    location: str
    text: str


def doc_id_for(source: str, content: bytes) -> str:
    return hashlib.sha256(source.encode() + b"\0" + content).hexdigest()[:16]


def read_sections(name: str, data: bytes) -> list[Section]:
    """Turn raw file bytes into sections that keep a page or heading for citations."""
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"unsupported file type {suffix or '(none)'}; use {sorted(SUPPORTED)}")
    if suffix == ".pdf":
        return _pdf_sections(name, data)
    text = data.decode("utf-8", errors="replace")
    if suffix == ".md":
        return _markdown_sections(name, text)
    return [Section(text, name, "")] if text.strip() else []


def _pdf_sections(name: str, data: bytes) -> list[Section]:
    import io

    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    out = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            out.append(Section(text, name, f"page {i}"))
    return out


def _markdown_sections(name: str, text: str) -> list[Section]:
    out: list[Section] = []
    heading, buf = "", []
    for line in text.splitlines():
        m = _HEADING.match(line)
        if m:
            if "".join(buf).strip():
                out.append(Section("\n".join(buf).strip(), name, heading))
            heading, buf = m.group(2).strip(), [line]
        else:
            buf.append(line)
    if "".join(buf).strip():
        out.append(Section("\n".join(buf).strip(), name, heading))
    return out


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split on paragraph, then sentence, boundaries; hard-cut only as a last resort."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    text = re.sub(r"[ \t]+", " ", text).strip()
    if len(text) <= size:
        return [text] if text else []
    pieces: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= size:
            pieces.append(para)
            continue
        for sent in re.split(r"(?<=[.!?])\s+", para):
            while len(sent) > size:
                pieces.append(sent[:size])
                sent = sent[size - overlap :]
            if sent:
                pieces.append(sent)
    chunks: list[str] = []
    cur = ""
    for p in pieces:
        if cur and len(cur) + 1 + len(p) > size:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            # start the tail on a word boundary
            tail = tail[tail.find(" ") + 1 :] if " " in tail else tail
            cur = f"{tail} {p}".strip() if tail else p
            if len(cur) > size:
                cur = p
        else:
            cur = f"{cur}\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks


def chunk_document(name: str, data: bytes, size: int, overlap: int) -> tuple[str, list[Chunk]]:
    did = doc_id_for(name, data)
    chunks: list[Chunk] = []
    for sec in read_sections(name, data):
        for piece in split_text(sec.text, size, overlap):
            cid = f"{did}-{len(chunks):04d}"
            chunks.append(Chunk(cid, did, sec.source, sec.location, piece))
    return did, chunks
