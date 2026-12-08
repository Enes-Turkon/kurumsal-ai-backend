from __future__ import annotations

import re


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?…])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _split_words(text: str, limit: int) -> list[str]:
    out: list[str] = []
    buf = ""
    for word in text.split():
        cand = f"{buf} {word}".strip() if buf else word
        if len(cand) <= limit:
            buf = cand
        else:
            if buf:
                out.append(buf)
            buf = word if len(word) <= limit else word[:limit]
    if buf:
        out.append(buf)
    return out


def _tail_overlap(text: str, overlap_chars: int) -> str:
    if overlap_chars <= 0 or not text:
        return ""
    raw = text[-overlap_chars:].strip()
    if not raw:
        return ""
    if len(text) > overlap_chars and not text[-overlap_chars - 1].isspace() and " " in raw:
        raw = raw.split(" ", 1)[1].strip()
    return raw


def build_chunks(
    title: str | None,
    content: str | None,
    max_chars: int = 650,
    overlap_chars: int = 90,
) -> list[str]:
    clean_title = (title or "").strip()
    clean_content = (content or "").strip()
    if not clean_content and not clean_title:
        return []

    prefix = f"[{clean_title}]\n" if clean_title else ""
    body_budget = max(120, max_chars - len(prefix))
    safe_overlap = min(max(0, overlap_chars), body_budget // 3)

    if not clean_content:
        return [prefix.rstrip()]

    raw_paragraphs = [p.strip() for p in clean_content.split("\n\n") if p.strip()]
    units: list[str] = []

    for para in raw_paragraphs:
        if len(para) <= body_budget:
            units.append(para)
        else:
            current = ""
            for sent in _split_sentences(para):
                sent_pieces = _split_words(sent, body_budget) if len(sent) > body_budget else [sent]
                for piece in sent_pieces:
                    cand = f"{current} {piece}".strip() if current else piece
                    if len(cand) <= body_budget:
                        current = cand
                    else:
                        if current:
                            units.append(current)
                        current = piece
            if current:
                units.append(current)

    chunks: list[str] = []
    buffer = ""

    for unit in units:
        if not buffer:
            buffer = unit
            continue

        joiner = "\n\n"
        if len(buffer) + len(joiner) + len(unit) <= body_budget:
            buffer = f"{buffer}{joiner}{unit}"
        else:
            chunks.append(f"{prefix}{buffer}")
            overlap = _tail_overlap(buffer, safe_overlap)
            cand_next = f"{overlap}\n\n{unit}".strip() if overlap else unit
            if len(cand_next) <= body_budget:
                buffer = cand_next
            else:
                buffer = unit

    if buffer:
        chunks.append(f"{prefix}{buffer}")

    return chunks
