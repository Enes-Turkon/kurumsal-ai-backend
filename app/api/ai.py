import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from app.services.ollama_service import ask_ollama

router = APIRouter(prefix="/ai", tags=["Yerel AI"])


class PromptRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    model: str | None = Field(default=None)


@router.post("/generate")
async def generate_text(req: PromptRequest):
    try:
        return await ask_ollama(prompt=req.prompt, model=req.model)
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Ollama servisine ulasilamadi: {exc}",
        ) from exc
