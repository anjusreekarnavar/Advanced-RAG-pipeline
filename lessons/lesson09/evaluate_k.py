import chromadb

from sentence_transformers import SentenceTransformer

from evaluation_dataset import evaluation_dataset

from retrieval_metrics import (
    precision_at_k,
    recall_at_k
)
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

client = chromadb.PersistentClient(
    path="../lesson06/chroma_db"
)

collection = client.get_collection(
    name="enterprise_documents"
)

k_values = [1, 2, 3, 5, 10]

max_k = max(k_values)

evaluation_results={
    k:{
        "precision":[],
        "recall":[]
    }
    for k in k_values
    }
for sample in evaluation_dataset:
    question=sample["question"]
    relevant_ids=sample["relevant_chunks"]
    if not relevant_ids:
        continue
    question_embedding=model.encode(question,normalize_embeddings=True)

    results=collection.query(query_embeddings=[question_embedding.tolist()],n_results=max_k,include=["distances"])

    retrieved_ids=results["ids"][0]

    for k in k_values:

        precision=precision_at_k(retrieved_ids,relevant_ids,k)
        recall=recall_at_k(retrieved_ids,relevant_ids,k)

        evaluation_results[k]["precision"].append(precision)
        evaluation_results[k]["recall"].append(recall)

print("\n===== K VALUE EVALUATION =====")

print(f"{'K':<5}{'Mean Precision':<20}{'Mean Recall':<20}")

for k in k_values:

    precision_scores=evaluation_results[k]["precision"]
    recall_scores=evaluation_results[k]["recall"]

    mean_precision=(sum(precision_scores)/len(precision_scores))

    mean_recall=(sum(recall_scores)/len(recall_scores))
    print(
        f"{k:<5}"
        f"{mean_precision:<20.4f}"
        f"{mean_recall:<20.4f}"
    )