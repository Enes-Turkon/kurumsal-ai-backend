import asyncio
from types import SimpleNamespace

from scripts import backfill_knowledge_chunks as backfill_module
from scripts.backfill_knowledge_chunks import run_backfill


class DummyScalarsResult:
    def __init__(self, items):
        self._items = items

    def all(self):
        return list(self._items)


class DummyExecuteResult:
    def __init__(self, items):
        self._items = items

    def scalars(self):
        return DummyScalarsResult(self._items)


class DummyBackfillSession:
    def __init__(self, chunks):
        self._chunks = list(chunks)
        self.commit_count = 0

    def execute(self, stmt):
        return DummyExecuteResult(self._chunks)

    def commit(self):
        self.commit_count += 1


def test_run_backfill_dry_run_makes_no_embedding_calls_or_commits(monkeypatch):
    chunks = [
        SimpleNamespace(id=1, chunk_text="Parca 1", embedding=None),
        SimpleNamespace(id=2, chunk_text="Parca 2", embedding=None),
    ]
    db = DummyBackfillSession(chunks)
    calls = []

    async def fake_try_generate_embedding(title=None, content=None):
        calls.append((title, content))
        return [0.1] * 768

    monkeypatch.setattr(backfill_module, "try_generate_embedding", fake_try_generate_embedding)

    stats = asyncio.run(run_backfill(db, batch_size=20, commit_every=10, dry_run=True))

    assert stats == {"scanned": 2, "updated": 0, "skipped_or_failed": 0}
    assert calls == []
    assert db.commit_count == 0
    assert all(c.embedding is None for c in chunks)


def test_run_backfill_partial_commits_and_continues_after_ollama_failure(monkeypatch):
    chunks = [
        SimpleNamespace(id=10, chunk_text="Gecerli parca 1", embedding=None),
        SimpleNamespace(id=11, chunk_text="Hatali parca (Ollama None)", embedding=None),
        SimpleNamespace(id=12, chunk_text="Gecerli parca 2", embedding=None),
        SimpleNamespace(id=13, chunk_text="Gecerli parca 3", embedding=None),
        SimpleNamespace(id=14, chunk_text="Gecerli parca 4", embedding=None),
    ]
    db = DummyBackfillSession(chunks)
    seen_texts = []

    async def fake_try_generate_embedding(title=None, content=None):
        seen_texts.append(content)
        if "Hatali parca" in (content or ""):
            return None
        return [0.5] * 768

    monkeypatch.setattr(backfill_module, "try_generate_embedding", fake_try_generate_embedding)

    # 4 basarili guncelleme var; commit_every=2 ile 2 parcali commit beklenir
    stats = asyncio.run(run_backfill(db, batch_size=20, commit_every=2, dry_run=False))

    assert len(seen_texts) == 5
    assert stats == {"scanned": 5, "updated": 4, "skipped_or_failed": 1}
    assert db.commit_count == 2

    assert chunks[0].embedding is not None and len(chunks[0].embedding) == 768
    assert chunks[1].embedding is None
    assert chunks[2].embedding is not None and len(chunks[2].embedding) == 768
    assert chunks[3].embedding is not None and len(chunks[3].embedding) == 768
    assert chunks[4].embedding is not None and len(chunks[4].embedding) == 768
