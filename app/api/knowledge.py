from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.knowledge import KnowledgeItem
from app.services.chunk_indexer import sync_knowledge_chunks
from app.services.rag_service import try_generate_embedding

router = APIRouter(prefix="/knowledge", tags=["knowledge"])


class KnowledgeCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)
    content: str = Field(..., min_length=1)


class KnowledgeUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=255)
    content: str | None = Field(default=None, min_length=1)


class KnowledgeResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    content: str
    created_at: datetime | None = None


@router.post("", response_model=KnowledgeResponse, status_code=status.HTTP_201_CREATED)
async def create_knowledge_item(
    payload: KnowledgeCreate,
    db: Session = Depends(get_db),
) -> KnowledgeItem:
    item = KnowledgeItem(
        title=payload.title.strip(),
        content=payload.content.strip(),
    )
    item.embedding = await try_generate_embedding(title=item.title, content=item.content)

    db.add(item)
    db.flush()

    await sync_knowledge_chunks(db, item)

    db.commit()
    db.refresh(item)
    return item


@router.get("", response_model=list[KnowledgeResponse])
def list_knowledge_items(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[KnowledgeItem]:
    stmt = select(KnowledgeItem).order_by(KnowledgeItem.id.desc()).offset(offset).limit(limit)
    return list(db.execute(stmt).scalars().all())


@router.get("/{item_id}", response_model=KnowledgeResponse)
def get_knowledge_item(
    item_id: int,
    db: Session = Depends(get_db),
) -> KnowledgeItem:
    item = db.get(KnowledgeItem, item_id)
    if item is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Kayit bulunamadi.")
    return item


@router.patch("/{item_id}", response_model=KnowledgeResponse)
async def update_knowledge_item(
    item_id: int,
    payload: KnowledgeUpdate,
    db: Session = Depends(get_db),
) -> KnowledgeItem:
    item = db.get(KnowledgeItem, item_id)
    if item is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Kayit bulunamadi.")

    update_data: dict[str, Any] = payload.model_dump(exclude_unset=True)
    text_changed = False

    if "title" in update_data and update_data["title"] is not None:
        new_title = update_data["title"].strip()
        if new_title != item.title:
            item.title = new_title
            text_changed = True

    if "content" in update_data and update_data["content"] is not None:
        new_content = update_data["content"].strip()
        if new_content != item.content:
            item.content = new_content
            text_changed = True

    if text_changed:
        item.embedding = await try_generate_embedding(title=item.title, content=item.content)
        await sync_knowledge_chunks(db, item)

    db.commit()
    db.refresh(item)
    return item
