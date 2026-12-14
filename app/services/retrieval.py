from app.db.database import SessionLocal
from app.db.models import Document, DocumentChunk
from app.services.embeddings import generate_embedding


def retrieve(query: str, top_k: int) -> list[dict]:

    query_embedding = generate_embedding(query)

    with SessionLocal() as session:

        rows = (
            session.query(
                DocumentChunk,
                DocumentChunk.embedding.cosine_distance(query_embedding).label("distance"),
                Document.document_name
            )
            .join(Document, Document.id == DocumentChunk.document_id)
            .filter(DocumentChunk.embedding.isnot(None))
            .order_by("distance")
            .limit(top_k)
            .all()
        )

        return [
            {
                "chunk_id": chunk.id,
                "document_id": chunk.document_id,
                "document_name": document_name,
                "page_number": chunk.page_number,
                "content": chunk.content,
                "score": 1 - distance,
                "flagged": chunk.flagged
            }
            for chunk, distance, document_name in rows
        ]
