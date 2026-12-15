from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.services.generation import generate, generate_direct
from app.services.guardrails import check_groundedness
from app.services.ingestion import ingest_pdf
from app.services.reranking import rerank
from app.services.retrieval import retrieve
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

    candidates = retrieve(request.query, top_k=request.top_k, candidate_pool=request.top_k * 5)

    safe_candidates = [c for c in candidates if not c["flagged"]]
    blocked_count = len(candidates) - len(safe_candidates)

    safe_contexts = rerank(request.query, safe_candidates, top_k=request.top_k)

    answer = generate(request.query, safe_contexts)
    grounded = check_groundedness(answer, safe_contexts)

    return {
        "answer": answer,
        "lane": lane,
        "sources": safe_contexts,
        "grounded": grounded,
        "blocked_sources": blocked_count
    }
