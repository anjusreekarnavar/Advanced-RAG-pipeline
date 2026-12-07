from evaluation_dataset import evaluation_dataset
from retrieval_metrics import (precision_at_k, recall_at_k, reciprocal_rank, ndcg_at_k)

from retrievers import dense_retrieve,bm25_retrieve, hybrid_retrieve, reranked_retrieve

retrievers={"Dense retrieval":dense_retrieve,"BM25 retrieval":bm25_retrieve,"Hybrid retrieval":hybrid_retrieve,"Reranked retrieval":reranked_retrieve}

k=3
for sample in evaluation_dataset:
    question=sample["question"]
    relevant_ids=sample["relevant_chunks"]

    if not relevant_ids:
        continue
    print("\n" + "=" *60)
    print("Question ID:", sample["id"])
    print("Question:", question)
    print("Relevant chunks:", relevant_ids)
    for name, retriever in retrievers.items():
        retrieved_ids=retriever(question,k)
        precision=precision_at_k(retrieved_ids,relevant_ids,k)
        recall=recall_at_k(retrieved_ids,relevant_ids,k)
        rr=reciprocal_rank(retrieved_ids,relevant_ids,k)
        ndcg=ndcg_at_k(retrieved_ids,relevant_ids,k)

       
        print(f"{name}:")
        print("Retrieved chunks:", retrieved_ids)
        print(f"Precision@:", round(precision,4))
        print(f"Recall@:", round(recall,4))
        print(f"Reciprocal Rank@:", round(rr,4))
        print(f"nDCG@:", round(ndcg,4))
