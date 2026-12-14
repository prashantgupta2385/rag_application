import os

from app.db.database import SessionLocal
from app.db.models import Document, DocumentChunk
from app.services.chunking import create_chunks
from app.services.document_loader import extract_text_from_pdf
from app.services.embeddings import generate_embedding
from app.services.guardrails import scan_for_injection


def ingest_pdf(file_path: str) -> dict:

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"No such file: '{file_path}'")

    pages = extract_text_from_pdf(file_path)

    if not pages:
        raise ValueError("No extractable text found in PDF")

    document_name = os.path.basename(file_path)

    with SessionLocal() as session:

        document = Document(
            document_name=document_name,
            file_path=file_path,
            total_pages=len(pages)
        )
        session.add(document)
        session.flush()

        chunk_count = 0
        flagged_count = 0

        for page in pages:

            chunks = create_chunks(text=page["content"])

            for index, chunk_text in enumerate(chunks):

                embedding = generate_embedding(chunk_text)
                matched_patterns = scan_for_injection(chunk_text)

                if matched_patterns:
                    flagged_count += 1

                session.add(DocumentChunk(
                    document_id=document.id,
                    page_number=page["page_number"],
                    chunk_index=index,
                    content=chunk_text,
                    embedding=embedding,
                    flagged=bool(matched_patterns)
                ))
                chunk_count += 1

        session.commit()

        return {
            "document_id": document.id,
            "document_name": document_name,
            "total_pages": len(pages),
            "total_chunks": chunk_count,
            "flagged_chunks": flagged_count
        }
