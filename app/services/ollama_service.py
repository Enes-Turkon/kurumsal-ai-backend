import os
import httpx

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL", "http://host.docker.internal:11434"
).rstrip("/")
DEFAULT_MODEL = (
    os.getenv("OLLAMA_CHAT_MODEL")
    or os.getenv("OLLAMA_MODEL")
    or "qwen2.5-coder:7b"
)


async def ask_ollama(prompt: str, model: str | None = None) -> dict:
    target_model = model or DEFAULT_MODEL
    url = f"{OLLAMA_BASE_URL}/api/chat"
    payload = {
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

    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(url, json=payload)
        response.raise_for_status()
        data = response.json()

    content = (data.get("message") or {}).get("content")
    if content is None:
        content = data.get("response", "")

    return {
        "model": data.get("model", target_model),
        "response": content,
    }
