import chromadb
from sentence_transformers import SentenceTransformer,CrossEncoder
import re
import numpy as np
from rank_bm25 import BM25Okapi


model=SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2")

client=chromadb.PersistentClient(path="../lesson06/chroma_db")

collection=client.get_collection(
    name="enterprise_documents")
records=collection.get(include=["documents"])
documents=records["documents"]
ids=records["ids"]

stop_words = {
    "a", "an", "the", "is", "are",
    "was", "were", "what", "which",
    "how", "does", "do", "did",
    "of", "to", "in", "for", "and",
    "or", "it", "this", "that"
}
reranker = CrossEncoder(
    "BAAI/bge-reranker-base",
    device="cpu"
)
def tokenize(text):
    tokens=re.findall(r"\b\w+\b",text.lower())
    return [token for token in tokens
            if token not in stop_words]

def dense_retrieve(question,k=3):
    question_embedding=model.encode(question,normalize_embeddings=True)
    results=collection.query(query_embeddings=[question_embedding.tolist()],n_results=k,include=["distances"])

    retrieved_ids=results["ids"][0]
    return retrieved_ids

def bm25_retrieve(question,k=3):
    tokenized_question=tokenize(question)
    scores=bm25.get_scores(tokenized_question)
    ranked_indices=np.argsort(scores)[::-1]
    retrieved_ids=[ids[index] for index in ranked_indices if scores[index]>0][:k]
    return retrieved_ids

tokenized_corpus=[tokenize(document) for document in documents]
bm25=BM25Okapi(tokenized_corpus)
document_lookup = {
    chunk_id: document
    for chunk_id, document in zip(ids, documents)
}

def reciprocal_rank_fusion(rankings,rrf_k=60):
    rrf_scores={}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking,start=1):
            score=1/(rank+rrf_k)
            rrf_scores[chunk_id]=rrf_scores.get(chunk_id,0)+score
    return sorted(rrf_scores.items(),key=lambda item:item[1],reverse=True)
def hybrid_retrieve(question,k=3,candidate_k=10,rrf_k=60):
    dense_ids=dense_retrieve(question,k=candidate_k)
    sparse_ids=bm25_retrieve(question,k=candidate_k)
    fused_results=reciprocal_rank_fusion([dense_ids,sparse_ids],rrf_k=rrf_k)
    retrieved_ids=[chunk_id 
                   for chunk_id, score in fused_results][:k]
    return retrieved_ids
def reranked_retrieve(
    question,
    k=3,
    candidate_k=10,
    rrf_k=60
):

    dense_ids = dense_retrieve(
        question,
        candidate_k
    )

    sparse_ids = bm25_retrieve(
        question,
        candidate_k
    )

    fused_results = reciprocal_rank_fusion(
        [dense_ids, sparse_ids],
        rrf_k=rrf_k
    )

    if not fused_results:
        return []

    pairs = [
        (question, document_lookup[chunk_id])
        for chunk_id, score in fused_results
    ]

    reranking_scores = reranker.predict(pairs)

    if not np.isfinite(reranking_scores).all():
        raise ValueError(
            "Cross-encoder returned invalid scores"
        )

    reranked_results = [
        (chunk_id, float(rerank_score))
        for (chunk_id, rrf_score), rerank_score
        in zip(fused_results, reranking_scores)
    ]

    reranked_results = sorted(
        reranked_results,
        key=lambda item: item[1],
        reverse=True
    )

    retrieved_ids = [
        chunk_id
        for chunk_id, score in reranked_results
    ][:k]

    return retrieved_ids
   
