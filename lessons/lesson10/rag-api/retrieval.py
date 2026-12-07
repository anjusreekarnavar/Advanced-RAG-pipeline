import re
import numpy as np

from rank_bm25 import BM25Okapi


STOP_WORDS = {
    "a", "an", "the", "is", "are", "was",
    "were", "what", "which", "how", "does",
    "do", "did", "of", "to", "in", "for",
    "and", "or", "it", "this", "that"
}


def tokenize(text):

    tokens = re.findall(
        r"\b\w+(?:-\w+)*\b",
        text.lower()
    )

    return [
        token for token in tokens
        if token not in STOP_WORDS
    ]


def reciprocal_rank_fusion(rankings, k=60):

    scores = {}

    for ranking in rankings:

        for rank, chunk_id in enumerate(ranking, start=1):

            scores[chunk_id] = (
                scores.get(chunk_id, 0)
                + 1 / (k + rank)
            )

    return sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )
def retrieve(question,model,collection,top_k=3,strategy="hybrid",reranker=None,filename=None):
    candidate_k=max(10,top_k)
    metadata_filter=({"filename":filename} if filename else None)
    records=collection.get(where=metadata_filter,include=["documents","metadatas"])
    ids=records["ids"]
    documents=records["documents"]
    metadatas=records["metadatas"]

    if not ids:
        return []
    documents_lookup={chunk_id:{"content":content,"metadata":metadata} for chunk_id,content,metadata in zip(ids,documents,metadatas)}
    # dense retrieval
    embedding=model.encode(question,normalize_embeddings=True)
    dense_results = collection.query(
    query_embeddings=[embedding.tolist()],
    n_results=min(candidate_k, len(ids)),
    where=metadata_filter,
    include=["distances"]
)
    dense_ids=dense_results["ids"][0]
    dense_scores={
        chunk_id:1-distance for chunk_id,distance in zip(dense_results["ids"][0],dense_results["distances"][0])
    }
    if strategy == "dense":

        ranked = [
            (chunk_id, dense_scores[chunk_id])
            for chunk_id in dense_ids
        ]

    else:

        # BM25 retrieval

        bm25 = BM25Okapi([
            tokenize(doc) for doc in documents
        ])

        sparse_scores = bm25.get_scores(
            tokenize(question)
        )

        sparse_indices = np.argsort(
            sparse_scores
        )[::-1]

        sparse_ids = [
            ids[i] for i in sparse_indices
            if sparse_scores[i] > 0
        ][:candidate_k]

        # Reciprocal Rank Fusion

        ranked = reciprocal_rank_fusion([
            dense_ids,
            sparse_ids
        ])

        # Optional reranking

        if strategy == "reranked":

            pairs = [
                (
                    question,
                    documents_lookup[chunk_id]["content"]
                )
                for chunk_id, _ in ranked
            ]

            scores = reranker.predict(pairs)

            if not np.all(np.isfinite(scores)):
                raise RuntimeError(
                    "Invalid reranking scores"
                )

            ranked = sorted(
                [
                    (chunk_id, float(score))
                    for (chunk_id, _), score
                    in zip(ranked, scores)
                ],
                key=lambda item: item[1],
                reverse=True
            )

    results = []

    for chunk_id, score in ranked[:top_k]:

            document = documents_lookup[chunk_id]
            metadata = document["metadata"]

            results.append({
            "chunk_id": chunk_id,
            "filename": metadata["filename"],
            "page": metadata.get("page"),
            "content": document["content"],
            "score": float(score)
        })

    return results
