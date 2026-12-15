import json
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL_NAME = os.getenv("GEMINI_GENERATION_MODEL", "gemini-3.8-flash")

LANE_SCHEMA = {
    "type": "object",
    "properties": {
        "lane": {"type": "string", "enum": ["retrieval", "direct"]}
    },
    "required": ["lane"]
}

ROUTING_PROMPT = (
    "Classify the query into one lane.\n"
    "- 'retrieval': needs looking up specific information from a document "
    "(facts, details, anything document-specific).\n"
    "- 'direct': general knowledge, greetings, math, or anything answerable "
    "without looking anything up.\n"
    "Query: {query}"
)


def route(query: str) -> str:

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=ROUTING_PROMPT.format(query=query),
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=LANE_SCHEMA
        )
    )

    return json.loads(response.text)["lane"]
