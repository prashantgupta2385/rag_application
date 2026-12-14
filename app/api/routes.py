from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.services.generation import generate
from app.services.ingestion import ingest_pdf
from app.services.retrieval import retrieve

router = APIRouter()


class IngestRequest(BaseModel):
    file_path: str


class QueryRequest(BaseModel):
    query: str
    top_k: int = 4


@router.get("/health")
def health():
    return {"status": "ok"}


@router.post("/ingest")
def ingest(request: IngestRequest):
    try:
        return ingest_pdf(request.file_path)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="File not found")
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))


@router.post("/query")
def query(request: QueryRequest):
    contexts = retrieve(request.query, top_k=request.top_k)
    answer = generate(request.query, contexts)

    return {
        "answer": answer,
        "sources": contexts
    }
