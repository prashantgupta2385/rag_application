import json
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL_NAME = os.getenv("GEMINI_GENERATION_MODEL", "gemini-3.8-flash")

SCORE_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "index": {"type": "integer"},
            "score": {"type": "integer"}
        },
        "required": ["index", "score"]
    }
}


def rerank(query: str, candidates: list[dict], top_k: int) -> list[dict]:

    if not candidates:
        return []

    numbered = "\n\n".join(
        f"[{i}] {c['content']}" for i, c in enumerate(candidates)
    )

    prompt = (
        "Score how relevant each numbered passage is to the query, "
        "0 (irrelevant) to 100 (directly answers it). "
        f"Query: {query}\n\nPassages:\n{numbered}"
    )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=SCORE_SCHEMA
        )
    )

    scores = {item["index"]: item["score"] for item in json.loads(response.text)}

    ranked = sorted(
        enumerate(candidates),
        key=lambda pair: scores.get(pair[0], 0),
        reverse=True
    )

    return [candidate for _, candidate in ranked[:top_k]]
