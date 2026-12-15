import os

from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL_NAME = os.getenv("GEMINI_GENERATION_MODEL", "gemini-3.8-flash")


def generate(query: str, contexts: list[dict]) -> str:

    if not contexts:
        return "I don't have enough information in the documents to answer that."

    context_block = "\n\n".join(
        f"[Source: {c['document_name']}, page {c['page_number']}]\n{c['content']}"
        for c in contexts
    )

    prompt = (
        "Answer the question using only the context below. "
        "If the context does not contain the answer, say you don't know.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {query}"
    )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text


def generate_direct(query: str) -> str:

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=query
    )

    return response.text
