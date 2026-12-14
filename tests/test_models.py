
from sqlalchemy import select

from app.db.database import SessionLocal
from app.db.models import Document, DocumentChunk


def main():
    with SessionLocal() as session:

        documents = session.scalars(
            select(Document)
        ).all()

        print("Total documents:", len(documents))

        chunks = session.scalars(
            select(DocumentChunk)
        ).all()

        print("Total chunks:", len(chunks))


if __name__ == "__main__":
    main()
