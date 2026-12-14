from app.services.document_loader import extract_text_from_pdf

pdf_path = "documents/python_guide.pdf"

pages = extract_text_from_pdf(pdf_path)

print(f"Total extracted pages: {len(pages)}")

for page in pages:

    print(f"\nPage: {page['page_number']}")
    print(page["content"][:300])