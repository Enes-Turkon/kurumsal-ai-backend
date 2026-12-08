from fastapi.middleware.cors import CORSMiddleware
from app.api.knowledge import router as knowledge_router
from fastapi import FastAPI, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import List, Optional

from app.core.database import Base, engine, get_db
from app.models.document import Document
from app.models.user import User
from app.schemas.document import DocumentCreate, DocumentResponse
from app.schemas.auth import UserRegister, UserResponse, TokenResponse
from app.services.security import hash_password, verify_password, create_access_token
from app.api.deps import get_current_user, require_admin

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="Kurumsal AI & Doküman Sistemi API",
    description="JWT yetkilendirmeli çekirdek backend servisi",
    version="0.2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["Sistem"])
def health_check():
    return {"status": "aktif", "servis": "kurumsal-ai-backend", "surum": "0.2.0"}

@app.post("/auth/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED, tags=["Kimlik"])
def register_user(user_in: UserRegister, db: Session = Depends(get_db)):
    existing = db.query(User).filter(User.username == user_in.username).first()
    if existing:
        raise HTTPException(status_code=400, detail="Bu kullanıcı adı zaten kayıtlı")

    new_user = User(
        username=user_in.username,
        hashed_password=hash_password(user_in.password),
        role=user_in.role
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return new_user

@app.post("/auth/login", response_model=TokenResponse, tags=["Kimlik"])
def login_user(user_in: UserRegister, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.username == user_in.username).first()
    if not user or not verify_password(user_in.password, user.hashed_password):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Kullanıcı adı veya şifre hatalı")

    token = create_access_token(subject=user.username, role=user.role)
    return {"access_token": token, "token_type": "bearer"}

@app.post("/documents/", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED, tags=["Dokümanlar"])
def create_document(
    doc: DocumentCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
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
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    query = db.query(Document)
    if category:
        query = query.filter(Document.category == category)
    return query.offset(skip).limit(limit).all()

@app.get("/documents/{doc_id}", response_model=DocumentResponse, tags=["Dokümanlar"])
def get_document(
    doc_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    dokuman = db.query(Document).filter(Document.id == doc_id).first()
    if not dokuman:
        raise HTTPException(status_code=404, detail="Doküman bulunamadı")
    return dokuman

@app.put("/documents/{doc_id}", response_model=DocumentResponse, tags=["Dokümanlar"])
def update_document(
    doc_id: int,
    doc: DocumentCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin)
):
    dokuman = db.query(Document).filter(Document.id == doc_id).first()
    if not dokuman:
        raise HTTPException(status_code=404, detail="Doküman bulunamadı")
    for key, value in doc.model_dump().items():
        setattr(dokuman, key, value)
    db.commit()
    db.refresh(dokuman)
    return dokuman

@app.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Dokümanlar"])
def delete_document(
    doc_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin)
):
    dokuman = db.query(Document).filter(Document.id == doc_id).first()
    if not dokuman:
        raise HTTPException(status_code=404, detail="Doküman bulunamadı")
    db.delete(dokuman)
    db.commit()
    return None

from app.api.ai import router as ai_router
app.include_router(ai_router)
app.include_router(knowledge_router)
