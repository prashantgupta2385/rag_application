from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.services.agent_loop import retrieve_with_retry
from app.services.generation import generate, generate_direct
from app.services.grading import grade_relevance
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
    graded_contexts = grade_relevance(request.query, result["contexts"])

    if not graded_contexts:
        return {
            "answer": "I don't have relevant information in the documents to answer that.",
            "lane": lane,
            "sources": [],
            "grounded": False,
            "blocked_sources": result["blocked_count"],
            "retrieval_attempts": result["attempts"]
        }

    answer = generate(request.query, graded_contexts)
    grounded = check_groundedness(answer, graded_contexts)

    return {
        "answer": answer,
        "lane": lane,
        "sources": graded_contexts,
        "grounded": grounded,
        "blocked_sources": result["blocked_count"],
        "retrieval_attempts": result["attempts"]
    }
