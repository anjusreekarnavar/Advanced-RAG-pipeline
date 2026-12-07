from sentence_transformers import CrossEncoder
import numpy as np

reranker = CrossEncoder(
    "BAAI/bge-reranker-base",
    device="cpu"
)

pairs = [
    (
        "What is the capital of France?",
        "Paris is the capital of France."
    ),
    (
        "What is the capital of France?",
        "Employees receive 20 days of annual leave."
    )
]

scores = reranker.predict(pairs)

print("Scores:", scores)
print("Finite scores:", np.isfinite(scores))