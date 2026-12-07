from document_loader import load_documents
from chunk_documents import chunk_documents

documents = load_documents("/Users/s5284664/RAG/research-rag/lessons/lesson06")

chunks = chunk_documents(
    documents,
    chunk_size=150,
    overlap=30
)

print("\nOriginal document:")

for document in documents:

    if document["metadata"]["filename"] == "remote_work_policy.txt":

        print(repr(document["content"]))


print("\nChunked document:")

for chunk in chunks:

    if chunk["metadata"]["filename"] == "remote_work_policy.txt":

        print(repr(chunk["content"]))