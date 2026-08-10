from embeddings import (
    load_embedding_model,
    read_pdf,
    create_chunks,
    create_embeddings
)

from vector_store import (
    create_collection,
    store_documents
)

print("Building database...")

embedding_model = load_embedding_model()

text = read_pdf()

chunks = create_chunks(text)

embeddings = create_embeddings(
    embedding_model,
    chunks
)

collection = create_collection()

store_documents(
    collection,
    chunks
)

print("Database created successfully!")