from types import SimpleNamespace
from pgvector.sqlalchemy import Vector
from sqlalchemy import column, literal_column
import pytest

from app.services import chunk_search as chunk_search_module
from app.services.chunk_search import MatchedChunk, fetch_nearest_chunks


class FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return list(self._rows)


class FakeExecuteSession:
    def __init__(self, rows):
        self._rows = rows
        self.last_stmt = None

    def execute(self, stmt):
        self.last_stmt = stmt
        return FakeResult(self._rows)


@pytest.mark.parametrize("bad_embedding", [[], [0.1] * 384, [0.1] * 767, [0.1] * 769])
def test_fetch_nearest_chunks_rejects_invalid_dimension(bad_embedding):
    dummy_db = FakeExecuteSession([])
    with pytest.raises(ValueError, match="768 boyutlu"):
        fetch_nearest_chunks(dummy_db, bad_embedding, limit=3)


def test_fetch_nearest_chunks_returns_matched_chunks(monkeypatch):
    fake_col = column("embedding", Vector(768))
    captured_vectors = []

    def fake_cosine_distance(query_vec):
        captured_vectors.append(query_vec)
        return literal_column("cosine_distance")

    monkeypatch.setattr(fake_col, "cosine_distance", fake_cosine_distance, raising=False)
    monkeypatch.setattr(chunk_search_module.KnowledgeChunk, "embedding", fake_col)

    sample_rows = [
        SimpleNamespace(
            chunk_id=11,
            knowledge_item_id=3,
            title="pgvector Rehberi",
            chunk_index=0,
            chunk_text="[pgvector Rehberi]\nHNSW indeksi kosinus aramasini hizlandirir.",
            cosine_distance="0.1425",
        ),
        SimpleNamespace(
            chunk_id=12,
            knowledge_item_id=5,
            title="Ollama Embedding",
            chunk_index=1,
            chunk_text="[Ollama Embedding]\nnomic-embed-text 768 boyutlu vektor uretir.",
            cosine_distance=0.281,
        ),
    ]
    fake_db = FakeExecuteSession(sample_rows)
    query_vec = [0.25] * 768

    results = fetch_nearest_chunks(fake_db, query_vec, limit=2, max_distance=0.5)

    assert len(results) == 2
    assert captured_vectors == [query_vec]
    assert all(isinstance(item, MatchedChunk) for item in results)

    first = results[0]
    assert first.chunk_id == 11
    assert first.knowledge_item_id == 3
    assert first.title == "pgvector Rehberi"
    assert first.chunk_index == 0
    assert "HNSW indeksi" in first.chunk_text
    assert isinstance(first.cosine_distance, float)
    assert first.cosine_distance == pytest.approx(0.1425)

    second = results[1]
    assert second.chunk_id == 12
    assert second.knowledge_item_id == 5
    assert isinstance(second.cosine_distance, float)
    assert second.cosine_distance == pytest.approx(0.281)
