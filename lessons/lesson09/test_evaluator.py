from evaluator import evaluate_retriever
def mock_retriever(question,k):
    return["chunk_1","chunk_2","chunk_0"][:k]
results=evaluate_retriever(mock_retriever,k=3)

for metric,score in results.items():
    print(f"{metric}: {score:.4f}")