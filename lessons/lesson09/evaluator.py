from evaluation_dataset import evaluation_dataset
from retrieval_metrics import ( precision_at_k, recall_at_k, reciprocal_rank, ndcg_at_k)

def evaluate_retriever(retriever,k=3):
    precision_scores=[]
    recall_scores=[]
    rr_scores=[]
    ndcg_scores=[]

    for sample in evaluation_dataset:
        question=sample["question"]
        relevant_ids=sample["relevant_chunks"]
        if not relevant_ids:
            continue
        retrieved_ids=retriever(question,k)
      
        precision=precision_at_k(retrieved_ids,relevant_ids,k)
        recall=recall_at_k(retrieved_ids,relevant_ids,k)
        rr=reciprocal_rank(retrieved_ids,relevant_ids,k)
        ndcg=ndcg_at_k(retrieved_ids,relevant_ids,k)
        precision_scores.append(precision)
        recall_scores.append(recall)
        rr_scores.append(rr)
        ndcg_scores.append(ndcg)

    return{
        "precision": sum(precision_scores) / len(precision_scores) if precision_scores else 0,
        "recall": sum(recall_scores) / len(recall_scores) if recall_scores else 0,
        "reciprocal_rank": sum(rr_scores) / len(rr_scores) if rr_scores else 0,
        "ndcg": sum(ndcg_scores) / len(ndcg_scores) if ndcg_scores else 0
    }