import json
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL_NAME = os.getenv("GEMINI_GENERATION_MODEL", "gemini-3.8-flash")

GRADE_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "index": {"type": "integer"},
            "relevant": {"type": "boolean"}
        },
        "required": ["index", "relevant"]
    }
}


def grade_relevance(query: str, contexts: list[dict]) -> list[dict]:
    """Keep only the chunks that actually help answer the query.

    CRAG-style per-chunk grading: a chunk can rank high on vector
    similarity yet still be irrelevant to the specific question asked.
    This is a second, independent check beyond the agentic loop's
    whole-set sufficiency judgment.
    """
    if not contexts:
        return []

    numbered = "\n\n".join(
        f"[{i}] {c['content']}" for i, c in enumerate(contexts)
    )

    prompt = (
        "For each numbered passage, decide if it's relevant to answering "
        f"the query.\n\nQuery: {query}\n\nPassages:\n{numbered}"
    )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=GRADE_SCHEMA
        )
    )

    relevant_indexes = {
        item["index"] for item in json.loads(response.text) if item["relevant"]
    }

    return [c for i, c in enumerate(contexts) if i in relevant_indexes]
