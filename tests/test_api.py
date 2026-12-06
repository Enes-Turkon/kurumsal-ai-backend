import os
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

os.environ["DATABASE_URL"] = "sqlite:///./test_sistem.db"
os.environ["JWT_SECRET_KEY"] = "test-gizli-anahtari"

from app.core.database import Base, get_db
from app.main import app

TEST_DB_URL = "sqlite:///./test_sistem.db"
engine = create_engine(TEST_DB_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()

app.dependency_overrides[get_db] = override_get_db
client = TestClient(app)

@pytest.fixture(autouse=True)
def setup_db():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)

def test_health_check():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "aktif"

def test_auth_and_admin_role_flow():
    # Normal kullanıcı kaydı ve girişi
    client.post("/auth/register", json={"username": "ogrenci1", "password": "secret123", "role": "user"})
    user_login = client.post("/auth/login", json={"username": "ogrenci1", "password": "secret123"})
    user_token = user_login.json()["access_token"]
    user_headers = {"Authorization": f"Bearer {user_token}"}

    # Doküman oluşturma (kimliği doğrulanmış kullanıcı yapabilir)
    create_res = client.post(
        "/documents/",
        json={"title": "Mevzuat Notu", "category": "Hukuk", "content": "Bu bir test doküman içeriğidir."},
        headers=user_headers
    )
    assert create_res.status_code == 201
    doc_id = create_res.json()["id"]

    # Normal kullanıcı silmeye çalışırsa 403 almalı
    delete_as_user = client.delete(f"/documents/{doc_id}", headers=user_headers)
    assert delete_as_user.status_code == 403

    # Admin kaydı, girişi ve silme işlemi
    client.post("/auth/register", json={"username": "admin1", "password": "adminpassword", "role": "admin"})
    admin_token = client.post("/auth/login", json={"username": "admin1", "password": "adminpassword"}).json()["access_token"]
    admin_headers = {"Authorization": f"Bearer {admin_token}"}

    delete_as_admin = client.delete(f"/documents/{doc_id}", headers=admin_headers)
    assert delete_as_admin.status_code == 204
