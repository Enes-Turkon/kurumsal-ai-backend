from datetime import datetime
from pydantic import BaseModel, Field

class DocumentCreate(BaseModel):
    title: str = Field(..., min_length=3, max_length=200, example="2026 Mevzuat Özeti")
    category: str = Field(default="Genel", example="Hukuk")
    content: str = Field(..., min_length=10, example="Doküman içeriği buraya gelir...")

class DocumentResponse(DocumentCreate):
    id: int
    created_at: datetime

    class Config:
        from_attributes = True
