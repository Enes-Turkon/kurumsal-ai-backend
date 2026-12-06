from fastapi import FastAPI, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import List, Optional

from app.core.database import Base, engine, get_db
from app.models.document import Document
from app.schemas.document import DocumentCreate, DocumentResponse

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="Kurumsal AI & Doküman Sistemi API",
    description="Yerel AI ve RAG altyapısı için çekirdek backend servisi",
    version="0.1.0"
)

@app.get("/health", tags=["Sistem"])
def health_check():
    return {"status": "aktif", "servis": "kurumsal-ai-backend"}

@app.post("/documents/", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED, tags=["Dokümanlar"])
def create_document(doc: DocumentCreate, db: Session = Depends(get_db)):
    yeni_dokuman = Document(**doc.model_dump())
    db.add(yeni_dokuman)
    db.commit()
    db.refresh(yeni_dokuman)
    return yeni_dokuman

@app.get("/documents/", response_model=List[DocumentResponse], tags=["Dokümanlar"])
def list_documents(
    category: Optional[str] = None,
    skip: int = 0,
    limit: int = 20,
    db: Session = Depends(get_db)
):
    query = db.query(Document)
    if category:
        query = query.filter(Document.category == category)
    return query.offset(skip).limit(limit).all()

@app.get("/documents/{doc_id}", response_model=DocumentResponse, tags=["Dokümanlar"])
def get_document(doc_id: int, db: Session = Depends(get_db)):
    dokuman = db.query(Document).filter(Document.id == doc_id).first()
    if not dokuman:
        raise HTTPException(status_code=404, detail="Doküman bulunamadı")
    return dokuman

@app.put("/documents/{doc_id}", response_model=DocumentResponse, tags=["Dokümanlar"])
def update_document(doc_id: int, doc: DocumentCreate, db: Session = Depends(get_db)):
    dokuman = db.query(Document).filter(Document.id == doc_id).first()
    if not dokuman:
        raise HTTPException(status_code=404, detail="Doküman bulunamadı")
    for key, value in doc.model_dump().items():
        setattr(dokuman, key, value)
    db.commit()
    db.refresh(dokuman)
    return dokuman

@app.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Dokümanlar"])
def delete_document(doc_id: int, db: Session = Depends(get_db)):
    dokuman = db.query(Document).filter(Document.id == doc_id).first()
    if not dokuman:
        raise HTTPException(status_code=404, detail="Doküman bulunamadı")
    db.delete(dokuman)
    db.commit()
    return None
