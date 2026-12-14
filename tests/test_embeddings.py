from app.services.embeddings import generate_embedding


text = "Python supports multithreading."

embedding = generate_embedding(text)

print("Embedding dimensions:", len(embedding))
print("First 10 values:", embedding[:10])