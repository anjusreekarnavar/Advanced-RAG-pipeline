from document_loader import load_documents
from chunk_documents import chunk_documents
from uuid import uuid4

def index_documents(directory,model,collection):
    documents=load_documents(str(directory))
    chunks=chunk_documents(documents,chunk_size=150,overlap=30)
    if not chunks:
        raise ValueError("No extractable text found")
    texts=[chunk["content"] for chunk in chunks]
    metadatas=[chunk["metadata"] for chunk in chunks]
    ids=[str(uuid4()) for chunk in chunks]
    embeddings=model.encode(texts,normalize_embeddings=True)
    collection.upsert(ids=ids,documents=texts,metadatas=metadatas,embeddings=embeddings.tolist())
    return len(chunks)