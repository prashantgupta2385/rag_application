from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.services.agent_loop import retrieve_with_retry
from app.services.generation import generate, generate_direct
from app.services.guardrails import check_groundedness
from app.services.ingestion import ingest_pdf
from app.services.routing import route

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
    lane = route(request.query)

    if lane == "direct":
        return {
            "answer": generate_direct(request.query),
            "lane": lane,
            "sources": []
        }

    result = retrieve_with_retry(request.query, top_k=request.top_k)
    safe_contexts = result["contexts"]

    answer = generate(request.query, safe_contexts)
    grounded = check_groundedness(answer, safe_contexts)

    return {
        "answer": answer,
        "lane": lane,
        "sources": safe_contexts,
        "grounded": grounded,
        "blocked_sources": result["blocked_count"],
        "retrieval_attempts": result["attempts"]
    }
