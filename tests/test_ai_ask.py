from types import SimpleNamespace
import httpx
from fastapi.testclient import TestClient
import pytest

from app.api import ai as ai_router_module
from app.main import app
from app.services import rag_service

ASK_PATH = "/ai/ask"


class DummyQuery:
    def __init__(self, items):
        self._items = items

    def filter(self, *args, **kwargs):
        return self

    def order_by(self, *args, **kwargs):
        return self

    def limit(self, n: int):
        self._items = self._items[:n]
        return self

    def all(self):
        return list(self._items)


class DummySession:
    def __init__(self, items):
        self._items = items

    def query(self, *args, **kwargs):
        return DummyQuery(self._items)

    def close(self):
        pass


@pytest.fixture
def client():
    sample_items = [
        SimpleNamespace(
            id=1,
            title="pgvector Kurulumu",
            content="PostgreSQL pgvector uzantisi kosinus mesafesiyle semantik arama yapar.",
            embedding=[0.1] * 768,
        ),
        SimpleNamespace(
            id=2,
            title="Ollama Embedding",
            content="nomic-embed-text modeli 768 boyutlu vektor uretir.",
            embedding=[0.2] * 768,
        ),
    ]

    def override_get_db():
        db = DummySession(sample_items)
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[ai_router_module.get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_ai_ask_semantic_search_with_mocks(client, monkeypatch):
    captured = {}

    async def fake_embed(text: str, model: str | None = None) -> list[float]:
        captured["embedded_question"] = text
        return [0.15] * 768

    def fake_fetch_context_items(db, question: str = "", limit: int = 5, *args, **kwargs):
        captured["question"] = question
        captured["limit"] = limit
        return db._items[:limit]

    async def fake_ollama(*args, **kwargs) -> dict:
        prompt = kwargs.get("prompt") or (args[0] if args else "")
        model = kwargs.get("model") if "model" in kwargs else (args[1] if len(args) > 1 else None)
        captured["prompt"] = prompt
        captured["requested_model"] = model
        return {
            "model": model or "qwen2.5-coder:7b",
            "response": "pgvector kosinus mesafesiyle benzer kayitlari bulur ve nomic-embed-text 768 boyutlu vektor uretir.",
        }

    for attr_name in ("get_embedding", "generate_embedding", "create_embedding"):
        if hasattr(rag_service, attr_name):
            monkeypatch.setattr(rag_service, attr_name, fake_embed)

    for attr_name in ("fetch_context_items", "fetch_semantic_items", "search_similar_items"):
        if hasattr(rag_service, attr_name):
            monkeypatch.setattr(rag_service, attr_name, fake_fetch_context_items)

    for attr_name in ("ask_ollama", "generate_with_ollama", "call_ollama"):
        if hasattr(rag_service, attr_name):
            monkeypatch.setattr(rag_service, attr_name, fake_ollama)

    response = client.post(
        ASK_PATH,
        json={
            "question": "Semantik arama nasil calisir?",
            "model": "qwen2.5-coder:7b",
            "limit": 2,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "qwen2.5-coder:7b"
    assert "pgvector" in body["answer"]
    if "used_record_ids" in body:
        assert body["used_record_ids"] == [1, 2]
    assert captured.get("prompt") is not None


def test_ai_ask_validation_error_on_empty_question(client):
    response = client.post(ASK_PATH, json={"question": "", "limit": 5})
    assert response.status_code == 422


def test_ai_ask_returns_502_on_httpx_error(client, monkeypatch):
    def fake_fetch_context_items(db, question: str = "", limit: int = 5, *args, **kwargs):
        return []

    async def failing_ollama(*args, **kwargs):
        raise httpx.ConnectError("Ollama servisine baglanilamadi")

    for attr_name in ("fetch_context_items", "fetch_semantic_items", "search_similar_items"):
        if hasattr(rag_service, attr_name):
            monkeypatch.setattr(rag_service, attr_name, fake_fetch_context_items)

    patched = False
    for attr_name in ("ask_ollama", "generate_with_ollama", "call_ollama"):
        if hasattr(rag_service, attr_name):
            monkeypatch.setattr(rag_service, attr_name, failing_ollama)
            patched = True

    assert patched, "rag_service icinde yamalanacak Ollama fonksiyonu bulunamadi"

    response = client.post(
        ASK_PATH,
        json={
            "question": "Ollama baglantisi koparsa ne olur?",
            "model": "qwen2.5-coder:7b",
            "limit": 3,
        },
    )

    assert response.status_code == 502
