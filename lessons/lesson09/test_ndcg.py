from retrieval_metrics import ndcg_at_k

relevant_ids = [
    "chunk_3",
    "chunk_6",
    "chunk_18",
    "chunk_34"
]

test_cases = [
    ["chunk_6", "chunk_18", "chunk_3"],
    ["chunk_6", "chunk_18", "chunk_83"],
    ["chunk_6", "chunk_83", "chunk_18"],
    ["chunk_83", "chunk_24", "chunk_18"],
    ["chunk_83", "chunk_24", "chunk_71"]
]

for retrieved_ids in test_cases:

    score = ndcg_at_k(
        retrieved_ids,
        relevant_ids,
        k=3
    )

    print("Retrieved:", retrieved_ids)
    print("nDCG@3:", round(score, 4))
    print()