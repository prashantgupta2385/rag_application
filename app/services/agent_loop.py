import json
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from app.services.reranking import rerank
from app.services.retrieval import retrieve

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL_NAME = os.getenv("GEMINI_GENERATION_MODEL", "gemini-3.8-flash")

MAX_ATTEMPTS = 2

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "sufficient": {"type": "boolean"},
        "rewritten_query": {"type": "string"}
    },
    "required": ["sufficient", "rewritten_query"]
}

JUDGE_PROMPT = (
    "A user asked a question and these passages were retrieved to answer it. "
    "Judge whether the passages contain enough information to answer the "
    "question. If not, rewrite the query with different wording or more "
    "specific terms that might retrieve better passages; otherwise repeat "
    "the original query back as rewritten_query.\n\n"
    "Question: {query}\n\nPassages:\n{passages}"
)


def retrieve_with_retry(query: str, top_k: int) -> dict:

    current_query = query

    for attempt in range(1, MAX_ATTEMPTS + 1):

        candidates = retrieve(current_query, top_k=top_k, candidate_pool=top_k * 5)
        safe_candidates = [c for c in candidates if not c["flagged"]]
        blocked_count = len(candidates) - len(safe_candidates)
        contexts = rerank(current_query, safe_candidates, top_k=top_k)

        if attempt == MAX_ATTEMPTS or not contexts:
            return {"contexts": contexts, "attempts": attempt, "blocked_count": blocked_count}

        passages = "\n\n".join(c["content"] for c in contexts)

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=JUDGE_PROMPT.format(query=query, passages=passages),
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=JUDGE_SCHEMA
            )
        )

        verdict = json.loads(response.text)

        if verdict["sufficient"]:
            return {"contexts": contexts, "attempts": attempt, "blocked_count": blocked_count}

        current_query = verdict["rewritten_query"]

    return {"contexts": contexts, "attempts": attempt, "blocked_count": blocked_count}
