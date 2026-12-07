import chromadb
from rank_bm25 import BM25Okapi
import numpy as np
import re
from sentence_transformers import SentenceTransformer   
stop_words = {
    "a", "an", "the", "is", "are",
    "was", "were", "what", "which",
    "how", "does", "do", "did",
    "of", "to", "in", "for",
    "and", "or", "it", "this", "that"
}
model=SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
    )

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

question_embedding=model.encode(question,normalize_embeddings=True)
dense_results=collection.query(
    query_embeddings=[question_embedding.tolist()],
    n_results=3,
    include=["documents","metadatas","distances"]
)

tokenized_question = tokenize(question)

print("Tokenized question",tokenized_question)

scores=bm25.get_scores(tokenized_question)
top_indices=np.argsort(scores)[::-1]

top_indices=[index for index in top_indices if scores[index]>0][:3]

print("\nTop relevant chunks:")

if not top_indices:
    print("No relevant documents found.")

print("\n===== SPARSE RETRIEVAL =====")

for index in top_indices:

    metadata = metadatas[index]

    print("\n-----------------------------")
    print("ID:", ids[index])
    print("Filename:", metadata["filename"])
    print("Page:", metadata.get("page", "N/A"))
    print("Chunk index:", metadata["chunk_index"])
    print("BM25 score:", round(scores[index], 4))
    print("Content:", documents[index])
for rank, index in enumerate(top_indices, start=1):
    print("Rank:", rank)

print("\n===== DENSE RETRIEVAL =====")

for rank, (chunk_id, document, metadata, distance) in enumerate(
    zip(
        dense_results["ids"][0],
        dense_results["documents"][0],
        dense_results["metadatas"][0],
        dense_results["distances"][0]
    ),
    start=1
):

    print("\nRank:", rank)
    print("ID:", chunk_id)
    print("Filename:", metadata["filename"])
    print("Similarity:", round(1 - distance, 4))