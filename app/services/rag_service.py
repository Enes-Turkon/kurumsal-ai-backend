from sqlalchemy.orm import Session
from app.models.knowledge import KnowledgeItem
from app.services.embedding_service import get_embedding
from app.services.ollama_service import ask_ollama


def fetch_semantic_items(
    db: Session,
    query_vector: list[float],
    limit: int = 5,
) -> list[KnowledgeItem]:
    return (
        db.query(KnowledgeItem)
        .filter(KnowledgeItem.embedding.isnot(None))
        .order_by(KnowledgeItem.embedding.cosine_distance(query_vector))
        .limit(limit)
        .all()
    )


def build_context_text(items: list[KnowledgeItem], max_chars: int = 3000) -> str:
    chunks: list[str] = []
    total = 0

    for item in items:
        block = f"[{item.id}] {item.title}: {item.content.strip()}"
        if total + len(block) > max_chars:
            remaining = max_chars - total
            if remaining > 50:
                chunks.append(block[:remaining] + "...")
            break
        chunks.append(block)
        total += len(block)

    return "\n\n".join(chunks)


async def ask_with_db_context(
    db: Session,
    question: str,
    model: str | None = None,
    limit: int = 5,
) -> dict:
    query_vector = await get_embedding(question)
    items = fetch_semantic_items(db=db, query_vector=query_vector, limit=limit)
    context_text = build_context_text(items=items)

    prompt = (
        "Asagidaki semantik olarak en yakin veritabani kayitlarini baglam olarak kullan. "
        "Yaniti yalnizca verilen kayitlardaki bilgilere dayandir; "
        "baglamda olmayan bir bilgiyi uydurma ve eksikse bunu acikca belirt.\n\n"
        f"BAGLAM KAYITLARI:\n{context_text if context_text else 'Kayit bulunamadi.'}\n\n"
        f"SORU:\n{question}"
    )

    ollama_result = await ask_ollama(prompt=prompt, model=model)
    return {
        "model": ollama_result["model"],
        "answer": ollama_result["response"],
        "used_record_ids": [item.id for item in items],
    }
def _build_embedding_source(title: str | None, content: str | None) -> str:
    parts = [part.strip() for part in (title or "", content or "") if part and part.strip()]
    return "\n\n".join(parts)


async def try_generate_embedding(title: str | None, content: str | None) -> list[float] | None:
    source_text = _build_embedding_source(title, content)
    if not source_text:
        return None
    try:
        return await get_embedding(text=source_text, model=OLLAMA_EMBED_MODEL)
    except Exception:
        return None
