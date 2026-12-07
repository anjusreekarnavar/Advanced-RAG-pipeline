import chromadb
from sentence_transformers import SentenceTransformer

from document_loader import load_documents
from chunk_documents import chunk_documents

documents=load_documents("/Users/s5284664/RAG/research-rag/lessons/lesson06")

chunks=chunk_documents(documents,chunk_size=150,overlap=30)

texts=[chunk["content"] for chunk in chunks]
metadatas=[chunk["metadata"] for chunk in chunks]
print("\nContent before indexing:")

for text, metadata in zip(texts, metadatas):

    if metadata["filename"] == "remote_work_policy.txt":
        print(repr(text))

ids=[f"chunk_{i}" for i in range(len(chunks))]

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)
embeddings = model.encode(
    texts,
    normalize_embeddings=True,
    show_progress_bar=True
)
client = chromadb.PersistentClient(
    path="./chroma_db"
)
collection = client.get_or_create_collection(
    name="enterprise_documents",
    metadata={"hnsw:space": "cosine"}
)
collection.upsert(
    ids=ids,
    documents=texts,
    embeddings=embeddings.tolist(),
    metadatas=metadatas
)

print("Document records:", len(documents))
print("Total chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)
print("Stored records:", collection.count())



