import math
def precision_at_k(retrieved_ids,relevant_ids,k):

    if k<=0:
        raise ValueError("k must be greater than 0")
    retrieved_at_k=retrieved_ids[:k]
    relevant_retrieved=set(retrieved_at_k) & set(relevant_ids)
    return len(relevant_retrieved)/k
def recall_at_k(retrieved_ids,relevant_ids,k):

    if k<=0:
        raise ValueError("k must be greater than 0")
    if not relevant_ids:
        return None
    retrieved_at_k=retrieved_ids[:k]
    relevant_retrieved=set(retrieved_at_k) & set(relevant_ids)
    return len(relevant_retrieved)/len(relevant_ids)


def reciprocal_rank(retrieved_ids,relevant_ids,k):
    if k<=0:
        raise ValueError("k must be greater than 0")

    if not relevant_ids:
        return None
    relevant_set=set(relevant_ids)
    retrieved_at_k=retrieved_ids[:k]

    for rank, chunk_id in enumerate(retrieved_at_k, start=1):
        if chunk_id in relevant_set:
            return 1/rank
    return 0.0
def discounted_cumulative_gain(relevance_scores,k):
    if k<=-0:
        raise ValueError("k must be greater than 0")
    dcg=0.0
    for rank,relevance in enumerate(relevance_scores[:k],start=1):
        dcg+=relevance/math.log2(rank+1)
    return dcg
def ndcg_at_k(retrieved_ids,relevant_ids,k):

    if k<=0:
        raise ValueError("k must be positive")
    if not relevant_ids:
        return None
    relevant_set=set(relevant_ids)
    retrieved_at_k=retrieved_ids[:k]
    relevance_scores=[]
    seen=set()
    for chunk_id in retrieved_at_k:
        if chunk_id in relevant_set and chunk_id not in seen:
            relevance_scores.append(1)
            seen.add(chunk_id)
        else:
            relevance_scores.append(0)
        seen.add(chunk_id)
    dcg=discounted_cumulative_gain(relevance_scores,k)
    ideal_relevance_scores=[1]*min(len(relevant_ids),k)
    idcg=discounted_cumulative_gain(ideal_relevance_scores,k)
    return dcg/idcg 


if __name__ == "__main__":
    relevant_ids = [
        "chunk_3",
        "chunk_6",
        "chunk_18",
        "chunk_34"
    ]

    retrieved_ids = [
        "chunk_6",
        "chunk_83",
        "chunk_18"
    ]

    k = 3

    precision = precision_at_k(
        retrieved_ids, relevant_ids, k
    )

    recall = recall_at_k(
        retrieved_ids, relevant_ids, k
    )

    print("Retrieved chunks:", retrieved_ids)
    print("Relevant chunks:", relevant_ids)

    print(f"Precision@{k}:", round(precision, 4))
    print(f"Recall@{k}:", round(recall, 4))