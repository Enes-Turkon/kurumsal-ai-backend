from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.knowledge import KnowledgeChunk, KnowledgeItem


@dataclass
class MatchedChunk:
    chunk_id: int
    knowledge_item_id: int
    title: str
    chunk_index: int
    chunk_text: str
    cosine_distance: float


def fetch_nearest_chunks(
    db: Session,
    query_embedding: Sequence[float],
    limit: int = 5,
    max_distance: float | None = None,
) -> list[MatchedChunk]:
    if not query_embedding or len(query_embedding) != 768:
        raise ValueError("query_embedding 768 boyutlu olmalidir.")

    safe_limit = max(1, min(limit, 20))
    distance_expr = KnowledgeChunk.embedding.cosine_distance(list(query_embedding)).label(
        "cosine_distance"
    )

    stmt = (
        select(
            KnowledgeChunk.id.label("chunk_id"),
            KnowledgeChunk.knowledge_item_id,
            KnowledgeItem.title,
            KnowledgeChunk.chunk_index,
            KnowledgeChunk.chunk_text,
            distance_expr,
        )
        .join(KnowledgeItem, KnowledgeItem.id == KnowledgeChunk.knowledge_item_id)
        .where(KnowledgeChunk.embedding.isnot(None))
    )

    if max_distance is not None:
        stmt = stmt.where(distance_expr <= max_distance)

    stmt = stmt.order_by(distance_expr.asc(), KnowledgeChunk.chunk_index.asc()).limit(safe_limit)

    rows = db.execute(stmt).all()
    return [
        MatchedChunk(
            chunk_id=row.chunk_id,
            knowledge_item_id=row.knowledge_item_id,
            title=row.title,
            chunk_index=row.chunk_index,
            chunk_text=row.chunk_text,
            cosine_distance=float(row.cosine_distance),
        )
        for row in rows
    ]
