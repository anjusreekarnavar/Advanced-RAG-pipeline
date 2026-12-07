import chromadb
from rank_bm25 import BM25Okapi
import numpy as np
import re
import torch
from sentence_transformers import SentenceTransformer,CrossEncoder

reranker = CrossEncoder(
    "BAAI/bge-reranker-base",
    device="cpu"
)

print("Cross-encoder loaded successfully.")


def reciprocal_rank_function(rankings,k=60):
    rrf_scores={}
    for ranking in rankings:
        for rank,chunk_id in enumerate(ranking,start=1):
            score=1/(k+rank)
            rrf_scores[chunk_id]=(rrf_scores.get(chunk_id,0)+score)
    return sorted(rrf_scores.items(),key=lambda item:item[1],reverse=True)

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

document_lookup={chunk_id:{
    "content":document,"metadata":metadata}
    for chunk_id , document ,metadata in zip(ids,documents,metadatas)
                 
                 }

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

dense_ranked_ids = dense_results["ids"][0]

sparse_ranked_ids = [
    ids[index]
    for index in top_indices
]

print("Dense ranking:", dense_ranked_ids)
print("Sparse ranking:", sparse_ranked_ids)

fused_results=reciprocal_rank_function([dense_ranked_ids, sparse_ranked_ids],k=60)

pairs=[(question,document_lookup[chunk_id]["content"]) for chunk_id,_ in fused_results]
print("\n===== CROSS-ENCODER INPUT =====")


print("Total pairs:", len(pairs))
reranking_scores = reranker.predict(pairs)



for index, (query, content) in enumerate(pairs, start=1):

    print("\nPair:", index)
    print("Question:", query)
    print("Document:", content[:150])

print("\n===== HYBRID RETRIEVAL =====")

for rank, (chunk_id,score) in enumerate(fused_results[:3],start=1):
    document=document_lookup[chunk_id]
    metadata=document["metadata"]

    print("\n-----------------------------")
    print("Rank:", rank)
    print("ID:", chunk_id)
    print("Filename:", metadata["filename"])
    print("Page:", metadata.get("page", "N/A"))
    print("Chunk index:", metadata["chunk_index"])
    print("RRF score:", round(score, 6))
    print("Content:", document["content"])
print("\n===== CROSS-ENCODER SCORES =====")

for (chunk_id, rrf_score), rerank_score in zip(
    fused_results, reranking_scores
):

    print("\nID:", chunk_id)
    print("RRF score:", round(rrf_score, 6))
    print("Cross-encoder score:", round(float(rerank_score), 4))

reranked_results = [
    (chunk_id, rrf_score, float(rerank_score))
    for (chunk_id, rrf_score), rerank_score
    in zip(fused_results, reranking_scores)
]
reranked_results = sorted(
    reranked_results,
    key=lambda item: item[2],
    reverse=True
)
threshold=0.3
filtered_results = [
    (chunk_id, rrf_score, rerank_score)
    for chunk_id, rrf_score, rerank_score in reranked_results
    if rerank_score >= threshold
]
print("\n===== RERANKED RETRIEVAL =====")

for rank, (chunk_id, rrf_score, rerank_score) in enumerate(
    reranked_results[:3],
    start=1
):

    document = document_lookup[chunk_id]
    metadata = document["metadata"]

    print("\n-----------------------------")
    print("Rank:", rank)
    print("ID:", chunk_id)
    print("Filename:", metadata["filename"])
    print("Page:", metadata.get("page", "N/A"))
    print("Chunk index:", metadata["chunk_index"])
    print("RRF score:", round(rrf_score, 6))
    print("Cross-encoder score:", round(rerank_score, 6))
    print("Content:", document["content"])

print("\n===== FILTERED RETRIEVAL =====")

print("Threshold:", threshold)
print("Candidates before filtering:", len(reranked_results))
print("Candidates after filtering:", len(filtered_results))

if not filtered_results:
    print("I don't know based on the provided context.")

else:

    for rank, (chunk_id, rrf_score, rerank_score) in enumerate(
        filtered_results[:3],
        start=1
    ):

        document = document_lookup[chunk_id]
        metadata = document["metadata"]

        print("\n-----------------------------")
        print("Rank:", rank)
        print("ID:", chunk_id)
        print("Filename:", metadata["filename"])
        print("Page:", metadata.get("page", "N/A"))
        print("RRF score:", round(rrf_score, 6))
        print("Cross-encoder score:", round(rerank_score, 6))
        print("Content:", document["content"])
