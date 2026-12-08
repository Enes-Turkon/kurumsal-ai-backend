from __future__ import annotations

from sqlalchemy.orm import Session

from app.models.knowledge import KnowledgeChunk, KnowledgeItem
from app.services.chunker import build_chunks
from app.services.rag_service import try_generate_embedding


async def sync_knowledge_chunks(
    db: Session,
    item: KnowledgeItem,
    max_chars: int = 650,
    overlap_chars: int = 90,
) -> list[KnowledgeChunk]:
    """
    KnowledgeItem icerigini build_chunks ile parcalara boler, her parca icin
    try_generate_embedding ile vektor uretir ve KnowledgeChunk satirlarini gunceller.
    """
    if item.id is None:
        db.flush()

    db.query(KnowledgeChunk).filter(KnowledgeChunk.knowledge_item_id == item.id).delete(
        synchronize_session=False
    )

    chunk_texts = build_chunks(
        title=item.title,
        content=item.content,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )

    created_chunks: list[KnowledgeChunk] = []
    for idx, chunk_text in enumerate(chunk_texts):
        chunk_embedding = await try_generate_embedding(title=None, content=chunk_text)
        chunk = KnowledgeChunk(
            knowledge_item_id=item.id,
            chunk_index=idx,
            chunk_text=chunk_text,
            embedding=chunk_embedding,
        )
        db.add(chunk)
        created_chunks.append(chunk)

    db.flush()
    return created_chunks
