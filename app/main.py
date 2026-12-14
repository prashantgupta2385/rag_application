from fastapi import FastAPI
from sqlalchemy import text

from app.api.routes import router
from app.db.database import engine
from app.db.models import Base

app = FastAPI(
    title="RAG Application",
    description="Our first Retrieval Augmented Generation application",
    version="1.0.0"
)

app.include_router(router, prefix="/api")


@app.on_event("startup")
def on_startup():
    with engine.connect() as connection:
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        connection.commit()
    Base.metadata.create_all(bind=engine)


@app.get("/")
async def home():
    return {
        "message": "Welcome to our RAG application!",
        "status": "running"
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy"
    }