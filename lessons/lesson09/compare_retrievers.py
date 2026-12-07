from evaluator import evaluate_retriever
from retrievers import dense_retrieve,bm25_retrieve,hybrid_retrieve,reranked_retrieve

retrievers={"Dense retrieval":dense_retrieve,"BM25 retrieval":bm25_retrieve,"Hybrid retrieval":hybrid_retrieve,"Reranked retrieval":reranked_retrieve}

for name, retriever in retrievers.items():
    results=evaluate_retriever(retriever,k=3)
    print(f"\n======{name.upper()}====")
    for metric, score in results.items():
        print(f"{metric}: {round(score,4)}")
