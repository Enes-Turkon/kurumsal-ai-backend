from __future__ import annotations

import argparse
import asyncio
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import SessionLocal
from app.models.knowledge import KnowledgeChunk
from app.services.rag_service import try_generate_embedding


async def run_backfill(
    db: Session,
    batch_size: int = 20,
    commit_every: int = 10,
    limit: int | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    safe_batch = max(1, min(batch_size, 100))
    safe_commit = max(1, commit_every)

    stmt = (
        select(KnowledgeChunk)
        .where(KnowledgeChunk.embedding.is_(None))
        .order_by(KnowledgeChunk.id.asc())
    )
    if limit is not None and limit > 0:
        stmt = stmt.limit(limit)
    else:
        stmt = stmt.limit(safe_batch)

    chunks = list(db.execute(stmt).scalars().all())
    stats = {
        "scanned": len(chunks),
        "updated": 0,
        "skipped_or_failed": 0,
    }

    if dry_run or not chunks:
        return stats

    pending_commits = 0
    for chunk in chunks:
        vec = await try_generate_embedding(title=None, content=chunk.chunk_text)
        if vec is not None and len(vec) == 768:
            chunk.embedding = vec
            stats["updated"] += 1
            pending_commits += 1
        else:
            stats["skipped_or_failed"] += 1

        if pending_commits >= safe_commit:
            db.commit()
            pending_commits = 0

    if pending_commits > 0:
        db.commit()

    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="knowledge_chunks tablosunda embedding degeri NULL olan parcalari doldurur."
    )
    parser.add_argument("--batch-size", type=int, default=20, help="Tek seferde cekilecek maksimum parca sayisi.")
    parser.add_argument("--commit-every", type=int, default=10, help="Kac guncellemede bir db.commit yapilacagi.")
    parser.add_argument("--limit", type=int, default=None, help="Toplam islenecek parca siniri (opsiyonel).")
    parser.add_argument("--dry-run", action="store_true", help="Guncelleme yapmadan yalnizca sayimi gosterir.")
    return parser.parse_args()


async def _main() -> None:
    args = parse_args()
    db = SessionLocal()
    try:
        result = await run_backfill(
            db=db,
            batch_size=args.batch_size,
            commit_every=args.commit_every,
            limit=args.limit,
            dry_run=args.dry_run,
        )
        print(
            f"Backfill tamamlandi -> taranan: {result['scanned']}, "
            f"guncellenen: {result['updated']}, atlanan/basarisiz: {result['skipped_or_failed']}"
        )
    finally:
        db.close()


if __name__ == "__main__":
    asyncio.run(_main())
