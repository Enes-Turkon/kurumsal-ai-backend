from datetime import datetime
from pydantic import BaseModel, Field, ConfigDict

class DocumentCreate(BaseModel):
    title: str = Field(
        ...,
        min_length=3,
        max_length=200,
        json_schema_extra={"examples": ["2026 Mevzuat Özeti"]}
    )
    category: str = Field(
        default="Genel",
        json_schema_extra={"examples": ["Hukuk"]}
    )
    content: str = Field(
        ...,
        min_length=10,
        json_schema_extra={"examples": ["Doküman içeriği buraya gelir..."]}
    )

class DocumentResponse(DocumentCreate):
    id: int
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
