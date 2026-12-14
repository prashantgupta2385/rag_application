from app.services.ingestion import ingest_pdf


def main():

    result = ingest_pdf(
        file_path="documents/python_guide.pdf"
    )

    print("Ingestion successful!")
    print(result)


if __name__ == "__main__":
    main()