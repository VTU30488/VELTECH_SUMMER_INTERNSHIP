# vector_store.py

import chromadb

from config import DB_PATH
from config import COLLECTION_NAME


def create_collection():

    client = chromadb.PersistentClient(path=DB_PATH)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME
    )

    return collection


def store_documents(collection, chunks):

    if collection.count() > 0:
        print("Documents already exist.")
        return

    for i, chunk in enumerate(chunks):

        collection.add(
            ids=[str(i)],
            documents=[chunk]
        )

    print("Documents Stored Successfully")
    print("Total Documents:", collection.count())


def retrieve_documents(collection, question):

    results = collection.query(
        query_texts=[question],
        n_results=3
    )

    return "\n".join(results["documents"][0])