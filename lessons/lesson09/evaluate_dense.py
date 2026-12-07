import chromadb
from sentence_transformers import SentenceTransformer
from evaluation_dataset import evaluation_dataset
from retrieval_metrics import precision_at_k, recall_at_k,reciprocal_rank,ndcg_at_k

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

client = chromadb.PersistentClient(
    path="/Users/s5284664/RAG/research-rag/lessons/lesson06/chroma_db"
)

collection = client.get_collection(
    name="enterprise_documents"
)

k = 3
precision_scores=[]
recall_scores=[]
rr_scores=[]
ndcg_scores=[]

for sample in evaluation_dataset:

    question=sample["question"]
    relevant_ids=sample["relevant_chunks"]

    question_embedding=model.encode(question,normalize_embeddings=True)
    results=collection.query(
        query_embeddings=[question_embedding.tolist()],
        n_results=k,
        include=["distances"])
    retrieved_ids=results["ids"][0]
    precision=precision_at_k(retrieved_ids,relevant_ids,k)
    recall=recall_at_k(retrieved_ids,relevant_ids,k)
    rr=reciprocal_rank(retrieved_ids,relevant_ids,k)
    ndcg=ndcg_at_k(retrieved_ids,relevant_ids,k)
    if relevant_ids:
        precision_scores.append(precision)
        recall_scores.append(recall)
        rr_scores.append(rr)
        ndcg_scores.append(ndcg)

    print("\n------------------------")
    print("Question ID:", sample["id"])
    print("Question:", question)
    print("Retrieved chunks:", retrieved_ids)
    print("Relevant chunks:", relevant_ids)

    print(f"Precision@{k}:", round(precision, 4))

    if recall is not None:
        print(f"Recall@{k}:", round(recall, 4))
    else:
        print(f"Recall@{k}: N/A")

    if rr is not None:
        print(f"Reciprocal Rank@{k}:", round(rr, 4))
    else:
        print(f"Reciprocal Rank@{k}: N/A")
    if ndcg is not None:
        print(f"nDCG@{k}:", round(ndcg, 4))
    else:
        print(f"nDCG@{k}: N/A")
mean_precision=sum(precision_scores)/len(precision_scores)
mean_recall=sum(recall_scores)/len(recall_scores)
mrr=sum(rr_scores)/len(rr_scores)
mean_ndcg = sum(ndcg_scores) / len(ndcg_scores)
print("\n===== EVALUATION SUMMARY =====")

print("Total questions:", len(evaluation_dataset))

print("Answerable questions:", len(precision_scores))

print(f"Mean Precision@{k}:", round(mean_precision, 4))

print(f"Mean Recall@{k}:", round(mean_recall, 4))
print(f"MRR@{k}:", round(mrr, 4))
print(f"Mean nDCG@{k}:", round(mean_ndcg, 4))

