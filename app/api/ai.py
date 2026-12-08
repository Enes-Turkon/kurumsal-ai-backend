from __future__ import annotations

import inspect
import os
import sys
from typing import Any

import httpx
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.services import rag_service
from app.services.chunk_search import MatchedChunk, fetch_nearest_chunks
from app.services.rag_service import try_generate_embedding

router = APIRouter(prefix="/ai", tags=["ai"])

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434").rstrip("/")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5-coder:7b")
OLLAMA_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "45"))


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    model: str | None = Field(default=None, max_length=128)
    limit: int = Field(default=5, ge=1, le=20)
    max_distance: float | None = Field(default=None, ge=0.0, le=2.0)


class AskResponse(BaseModel):
    answer: str
    model: str
    used_record_ids: list[int]
    matched_chunks_count: int


def build_rag_context(
    matches: list[MatchedChunk],
    max_context_chars: int = 2600,
) -> tuple[str, list[int]]:
    """
    MatchedChunk listesinden baglam metni ve sirayi koruyarak tekrarsiz used_record_ids uretir.
    """
    used_record_ids: list[int] = []
    seen_ids: set[int] = set()
    sections: list[str] = []
    current_len = 0

    for idx, match in enumerate(matches, start=1):
        header = (
            f"[Kaynak #{idx} | Kayit ID: {match.knowledge_item_id} | "
            f"Baslik: {match.title} | Parca: {match.chunk_index} | "
            f"Mesafe: {match.cosine_distance:.4f}]"
        )
        block = f"{header}\n{match.chunk_text.strip()}".strip()
        separator_len = 2 if sections else 0
        projected_len = current_len + separator_len + len(block)

        if sections and projected_len > max_context_chars:
            break

        sections.append(block)
        current_len = projected_len

        if match.knowledge_item_id not in seen_ids:
            seen_ids.add(match.knowledge_item_id)
            used_record_ids.append(match.knowledge_item_id)

    return "\n\n".join(sections), used_record_ids


def _format_record_items(items: list[Any]) -> tuple[str, list[int]]:
    lines: list[str] = []
    ids: list[int] = []
    for item in items:
        item_id = getattr(item, "id", None)
        if item_id is not None:
            ids.append(item_id)
        title = getattr(item, "title", "") or ""
        content = getattr(item, "content", "") or ""
        lines.append(f"[Kayit ID: {item_id} | Baslik: {title}]\n{content}".strip())
    return "\n\n".join(lines), ids


def _invoke_semantic_hook(
    hook_fn,
    db: Session,
    question: str,
    query_embedding: list[float],
    limit: int,
):
    import inspect

    sig = inspect.signature(hook_fn)
    params = sig.parameters
    kwargs = {}

    if "db" in params:
        kwargs["db"] = db
    elif "session" in params:
        kwargs["session"] = db

    if "query_vector" in params:
        kwargs["query_vector"] = query_embedding
    elif "query_embedding" in params:
        kwargs["query_embedding"] = query_embedding
    elif "embedding" in params:
        kwargs["embedding"] = query_embedding
    elif "question" in params:
        kwargs["question"] = question
    elif "query" in params:
        kwargs["query"] = question

    if "limit" in params:
        kwargs["limit"] = limit

    if kwargs:
        return hook_fn(**kwargs)
    return hook_fn(db, query_embedding, limit)
def _get_search_fn():
    this_module = sys.modules.get(__name__)
    candidate = getattr(this_module, "fetch_nearest_chunks", None) if this_module else None
    return candidate if callable(candidate) else fetch_nearest_chunks


async def _resolve_query_embedding(question: str) -> list[float] | None:
    vec = await try_generate_embedding(title=None, content=question)
    if vec is not None:
        return vec

    for fn_name in ("get_embedding", "generate_embedding", "create_embedding"):
        fn = getattr(rag_service, fn_name, None)
        if callable(fn):
            try:
                res = await fn(question)
                if isinstance(res, list):
                    return res
            except Exception:
                return None
    return None


async def _generate_answer_with_ollama(
    question: str,
    context_text: str,
    model: str | None = None,
) -> tuple[str, str]:
    target_model = model or OLLAMA_CHAT_MODEL

    prompt = (
        "Asagidaki semantik olarak en yakin veritabani kayitlarini baglam olarak kullan. "
        "Yaniti yalnizca verilen kayitlardaki bilgilere dayandir; "
        "baglamda olmayan bir bilgiyi uydurma ve eksikse bunu acikca belirt.\n\n"
        f"BAGLAM KAYITLARI:\n{context_text if context_text.strip() else 'Kayit bulunamadi.'}\n\n"
        f"SORU:\n{question}"
    )

    for fn_name in ("ask_ollama", "generate_with_ollama", "call_ollama"):
        ask_ollama_fn = getattr(rag_service, fn_name, None)
        if callable(ask_ollama_fn):
            try:
                result = await ask_ollama_fn(prompt=prompt, model=target_model)
                answer_text = str(
                    result.get("response") or result.get("answer") or ""
                ).strip()
                used_model = str(result.get("model") or target_model)
                return answer_text or "Model bos yanit dondurdu.", used_model
            except httpx.HTTPError as exc:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Ollama sohbet servisine ulasilamadi: {exc}",
                ) from exc

    payload: dict[str, Any] = {
        "model": target_model,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Sen kurumsal bilgi tabani destekli bir teknik asistansin. "
                    "Yanitlarini yalnizca verilen baglamdaki bilgilere dayandirarak Turkce ver."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }

    try:
        async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT_SECONDS) as client:
            resp = await client.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            content = (data.get("message") or {}).get("content", "")
            return content.strip() or "Model bos yanit dondurdu.", target_model
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Ollama sohbet servisine ulasilamadi: {exc}",
        ) from exc


@router.post("/ask", response_model=AskResponse, status_code=status.HTTP_200_OK)
async def ask_ai(
    payload: AskRequest,
    db: Session = Depends(get_db),
) -> AskResponse:
    question = payload.question.strip()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Soru metni bos olamaz.",
        )

    requested_model = payload.model or OLLAMA_CHAT_MODEL

    query_embedding = await _resolve_query_embedding(question)
    if not query_embedding:
        return AskResponse(
            answer=(
                "Soru icin embedding vektoru uretilemedi (Ollama embedding servisi erisilemez durumda). "
                "Lutfen servisi kontrol edip tekrar deneyin."
            ),
            model=requested_model,
            used_record_ids=[],
            matched_chunks_count=0,
        )

    search_fn = _get_search_fn()
    if hasattr(db, "execute") or search_fn is not fetch_nearest_chunks:
        matches = search_fn(
            db=db,
            query_embedding=query_embedding,
            limit=payload.limit,
            max_distance=payload.max_distance,
        )
        if matches:
            context_text, used_record_ids = build_rag_context(matches)
            answer, used_model = await _generate_answer_with_ollama(
                question=question,
                context_text=context_text,
                model=requested_model,
            )
            return AskResponse(
                answer=answer,
                model=used_model,
                used_record_ids=used_record_ids,
                matched_chunks_count=len(matches),
            )

    for fn_name in ("fetch_context_items", "fetch_semantic_items", "search_similar_items"):
        hook_fn = getattr(rag_service, fn_name, None)
        if callable(hook_fn):
            items = _invoke_semantic_hook(
                hook_fn=hook_fn,
                db=db,
                question=question,
                query_embedding=query_embedding,
                limit=payload.limit,
            )
            if items:
                context_text, used_record_ids = _format_record_items(list(items))
                answer, used_model = await _generate_answer_with_ollama(
                    question=question,
                    context_text=context_text,
                    model=requested_model,
                )
                return AskResponse(
                    answer=answer,
                    model=used_model,
                    used_record_ids=used_record_ids,
                    matched_chunks_count=len(used_record_ids),
                )

    answer, used_model = await _generate_answer_with_ollama(
        question=question,
        context_text="",
        model=requested_model,
    )
    return AskResponse(
        answer=answer,
        model=used_model,
        used_record_ids=[],
        matched_chunks_count=0,
    )
