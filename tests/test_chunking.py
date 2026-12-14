from app.services.document_loader import extract_text_from_pdf
from app.services.chunking import create_chunks

pdf_path = "documents/python_guide.pdf"

pages = extract_text_from_pdf(pdf_path)

all_chunks = []

for page in pages:

    chunks = create_chunks(
        text=page["content"],
        chunk_size=1000,
        overlap=200
    )

    for index, chunk in enumerate(chunks):

        all_chunks.append({
            "document_name": "python_guide.pdf",
            "page_number": page["page_number"],
            "chunk_index": index,
            "content": chunk
        })


print("Total chunks:", len(all_chunks))

for chunk in all_chunks[:3]:

    print("\n------------------------")
    print("Page:", chunk["page_number"])
    print("Chunk:", chunk["chunk_index"])
    print("Content:", chunk["content"])