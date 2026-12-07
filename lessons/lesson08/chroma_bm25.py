import chromadb
from rank_bm25 import BM25Okapi
import numpy as np
import re
stop_words = {
    "a", "an", "the", "is", "are",
    "was", "were", "what", "which",
    "how", "does", "do", "did",
    "of", "to", "in", "for",
    "and", "or", "it", "this", "that"
}

def tokenize(text):

    tokens = re.findall(r"\b\w+(?:-\w+)*\b", text.lower())
    return[token
           for token in tokens
           if token not in stop_words]

client = chromadb.PersistentClient(
    path="/Users/s5284664/RAG/research-rag/lessons/lesson06/chroma_db"
)

collection=client.get_collection(name="enterprise_documents")

records=collection.get(include=["documents","metadatas"])

documents=records["documents"]
metadatas=records["metadatas"]
ids=records["ids"]

print("Total chunks:", len(documents))

tokenized_documents=[tokenize(document) for document in documents]

bm25 = BM25Okapi(tokenized_documents)

print("BM25 corpus size:", bm25.corpus_size)
print("Average document length:", bm25.avgdl)
question = input("\nEnter your question: ")

tokenized_question = tokenize(question)

print("Tokenized question",tokenized_question)

scores=bm25.get_scores(tokenized_question)
top_indices=np.argsort(scores)[::-1]

top_indices=[index for index in top_indices if scores[index]>0][:3]

print("\nTop relevant chunks:")

if not top_indices:
    print("No relevant documents found.")

for index in top_indices:

    metadata = metadatas[index]

    print("\n-----------------------------")
    print("ID:", ids[index])
    print("Filename:", metadata["filename"])
    print("Page:", metadata.get("page", "N/A"))
    print("Chunk index:", metadata["chunk_index"])
    print("BM25 score:", round(scores[index], 4))
    print("Content:", documents[index])