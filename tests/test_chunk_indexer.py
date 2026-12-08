import asyncio
from types import SimpleNamespace

from app.services import chunk_indexer as chunk_indexer_module
from app.services.chunk_indexer import sync_knowledge_chunks


class DummyDeleteQuery:
    def __init__(self, store, deleted_log):
        self._store = store
        self._deleted_log = deleted_log
        self._target_item_id = None

    def filter(self, *args, **kwargs):
        # KnowledgeChunk.knowledge_item_id == item.id ifadesini yakalamaya calis
        for expr in args:
            right = getattr(expr, "right", None)
            val = getattr(right, "value", None)
            if val is not None:
                self._target_item_id = val
        return self

    def delete(self, synchronize_session=False):
        target = self._target_item_id
        before = len(self._store)
        if target is not None:
            removed = [c for c in self._store if getattr(c, "knowledge_item_id", None) == target]
            self._store[:] = [c for c in self._store if getattr(c, "knowledge_item_id", None) != target]
        else:
            removed = list(self._store)
            self._store.clear()
        self._deleted_log.extend(removed)
        return before - len(self._store)


class DummyChunkDB:
    def __init__(self):
        self.chunks = []
        self.deleted_chunks = []
        self.flushed = False
        self._next_id = 1

    def query(self, model):
        return DummyDeleteQuery(self.chunks, self.deleted_chunks)

    def add(self, obj):
        if getattr(obj, "id", None) is None:
            obj.id = self._next_id
            self._next_id += 1
        self.chunks.append(obj)

    def flush(self):
        self.flushed = True


def test_sync_knowledge_chunks_creates_ordered_chunks_and_replaces_old(monkeypatch):
    db = DummyChunkDB()
    old_chunk = SimpleNamespace(
        id=99,
        knowledge_item_id=7,
        chunk_index=0,
        chunk_text="[Eski Baslik]\nEski parca metni",
        embedding=[0.9] * 768,
    )
    other_item_chunk = SimpleNamespace(
        id=100,
        knowledge_item_id=8,
        chunk_index=0,
        chunk_text="[Baska Kayit]\nDokunulmamali",
        embedding=[0.4] * 768,
    )
    db.chunks.extend([old_chunk, other_item_chunk])

    item = SimpleNamespace(
        id=7,
        title="RAG Rehberi",
        content=(
            "Ilk paragraf kosinus mesafesi hakkinda bilgi verir.\n\n"
            + ("Uzun teknik aciklama cumlesi. " * 35)
        ),
    )

    def fake_build_chunks(title, content, max_chars=650, overlap_chars=90):
        return [
            f"[{title}]\nParca sifir metni",
            f"[{title}]\nParca bir metni",
            f"[{title}]\nParca iki metni",
        ]

    embedded_inputs = []

    async def fake_try_generate_embedding(title=None, content=None):
        embedded_inputs.append((title, content))
        val = float(len(embedded_inputs)) / 10.0
        return [val] * 768

    monkeypatch.setattr(chunk_indexer_module, "build_chunks", fake_build_chunks)
    monkeypatch.setattr(chunk_indexer_module, "try_generate_embedding", fake_try_generate_embedding)

    created = asyncio.run(sync_knowledge_chunks(db, item, max_chars=500, overlap_chars=50))

    # Eski parca (item_id=7) silinmis olmali, baska kaydin parcasi (item_id=8) durmali
    assert old_chunk not in db.chunks
    assert other_item_chunk in db.chunks
    assert len(db.deleted_chunks) == 1
    assert db.deleted_chunks[0].id == 99

    # Yeni parcalar sirali ve vektorlu olusturulmus olmali
    assert len(created) == 3
    assert [c.chunk_index for c in created] == [0, 1, 2]
    assert all(c.knowledge_item_id == 7 for c in created)
    assert all(isinstance(c.embedding, list) and len(c.embedding) == 768 for c in created)
    assert len(embedded_inputs) == 3
    assert db.flushed is True


def test_sync_knowledge_chunks_does_not_block_on_embedding_failure(monkeypatch):
    db = DummyChunkDB()
    item = SimpleNamespace(
        id=12,
        title="Ollama Offline Notu",
        content="Ollama servisi kapali olsa bile parcalar kaydedilmeli.",
    )

    monkeypatch.setattr(
        chunk_indexer_module,
        "build_chunks",
        lambda title, content, max_chars=650, overlap_chars=90: [
            "[Ollama Offline Notu]\nBirinci parca",
            "[Ollama Offline Notu]\nIkinci parca",
        ],
    )

    async def failing_try_generate_embedding(title=None, content=None):
        return None

    monkeypatch.setattr(
        chunk_indexer_module, "try_generate_embedding", failing_try_generate_embedding
    )

    created = asyncio.run(sync_knowledge_chunks(db, item))

    assert len(created) == 2
    assert len(db.chunks) == 2
    assert [c.chunk_index for c in created] == [0, 1]
    assert all(c.chunk_text for c in created)
    assert all(c.embedding is None for c in created)
    assert db.flushed is True
