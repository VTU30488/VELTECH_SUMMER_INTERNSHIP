# embeddings.py

from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

from config import PDF_PATH
from config import EMBEDDING_MODEL
from config import CHUNK_SIZE


def load_embedding_model():

    print("Loading Embedding Model...")

    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Embedding Model Loaded")

    return model


def read_pdf():

    reader = PdfReader(PDF_PATH)

    text = ""

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text

    print("Characters:", len(text))

    return text


def create_chunks(text):

    chunks = [
        text[i:i + CHUNK_SIZE]
        for i in range(0, len(text), CHUNK_SIZE)
    ]

    print("Chunks:", len(chunks))

    return chunks


def create_embeddings(model, chunks):

    embeddings = model.encode(chunks)

    print("Embedding Shape:", embeddings.shape)

    return embeddings
if __name__ == "__main__":
    model = load_embedding_model()
    text = read_pdf()
    chunks = create_chunks(text)
    embeddings = create_embeddings(model, chunks)