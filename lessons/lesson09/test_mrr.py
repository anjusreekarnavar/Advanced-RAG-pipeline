from retrieval_metrics import reciprocal_rank

relevant_ids = [
    "chunk_3",
    "chunk_6",
    "chunk_18",
    "chunk_34"
]

test_cases = [
    ["chunk_6", "chunk_83", "chunk_18"],
    ["chunk_83", "chunk_6", "chunk_18"],
    ["chunk_83", "chunk_24", "chunk_18"],
    ["chunk_83", "chunk_24", "chunk_71"]
]

scores=[]
for retrieved_ids in test_cases:

    rr=reciprocal_rank(retrieved_ids, relevant_ids, k=3)
    scores.append(rr)

    scores.append(rr)

    print("Retrieved",retrieved_ids)
    print("Reciprocal Rank:",round(rr,4))
    print()
mrr=sum(scores)/len(scores)
print("Mean Reciprocal Rank:",round(mrr,4))