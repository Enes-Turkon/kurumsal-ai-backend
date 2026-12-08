import os
import httpx

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://172.17.0.1:11434")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")


async def get_embedding(text: str, model: str | None = None) -> list[float]:
    target_model = model or EMBED_MODEL
    url = f"{OLLAMA_BASE_URL}/api/embed"
    payload = {
        "model": target_model,
        "input": text,
    }

    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(url, json=payload)
        response.raise_for_status()
        data = response.json()

    embeddings = data.get("embeddings") or []
    if not embeddings or not embeddings[0]:
        raise ValueError("Ollama embedding yaniti bos dondu.")
    return embeddings[0]
