import json
from evaluation_dataset import evaluation_dataset
from retrievers import hybrid_retrieve

from generator import (build_context,generate_answer)

evaluation_results=[]
k=3

for sample in evaluation_dataset:
    question=sample["question"]
    expected_answer=sample["expected_answer"]
    retrieved_ids=hybrid_retrieve(question,k)
    context,source_registry=build_context(retrieved_ids)
    answer = generate_answer(question,context)
    result = {
        "id": sample["id"],
        "question": question,
        "question_type": sample["question_type"],
        "expected_answer": expected_answer,
        "relevant_chunks": sample["relevant_chunks"],
        "retrieved_ids": retrieved_ids,
        "retrieved_context": context,
        "source_registry": source_registry,
        "generated_answer": answer
    }
    evaluation_results.append(result)

    print("\n" + "=" * 60)

    print("Question ID:", sample["id"])
    print("Question:", question)
    print("Retrieved IDs:", retrieved_ids)
    print("Expected answer:", expected_answer)
    print("Generated answer:", answer)

with open("generation_results.json", "w") as file:

    json.dump(
        evaluation_results,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\n===== EVALUATION SUMMARY =====")

print("Total questions:", len(evaluation_results))
print("Results saved to generation_results.json")