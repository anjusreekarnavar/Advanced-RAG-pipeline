import json
from sentence_transformers import SentenceTransformer   

from generation_metrics import exact_match,token_metrics,semantic_similarity,answer_relevance
from reverse_question import adjusted_answer_relevance
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

with open("generation_results.json", "r") as file:
    results = json.load(file)

em_scores = []
precision_scores = []
recall_scores = []
f1_scores = []
similarity_scores = []
direct_relevance_scores = []
adjusted_relevance_scores = []
noncommittal_count=0
for result in results:

    prediction = result["generated_answer"]
    ground_truth = result["expected_answer"]

    em = exact_match(prediction, ground_truth)

    em_scores.append(em)
    precision, recall, f1 = token_metrics(prediction, ground_truth)
    precision_scores.append(precision)
    recall_scores.append(recall)
    f1_scores.append(f1)

    similarity = semantic_similarity(prediction, ground_truth, model)
    similarity_scores.append(similarity)
    question=result["question"]
    direct_relevance= answer_relevance(
        question,
        prediction,
        model)
    (
        adjusted_relevance,
        reverse_questions,
        reverse_similarities,
        noncommittal
    ) = adjusted_answer_relevance(
        question,
        prediction,
        model
    )
    if noncommittal:
        noncommittal_count+=1
    if result["question_type"]!="out_of_corpus":
        direct_relevance_scores.append(direct_relevance)
        adjusted_relevance_scores.append(adjusted_relevance)

    print("\n" + "=" * 60)
    print("Question ID:", result["id"])
    print("Question:", result["question"])
    print("Expected answer:", ground_truth)
    print("Generated answer:", prediction)
    print("Exact Match:", em)
    print("Token Precision:", round(precision, 4))

    print("Token Recall:", round(recall, 4))

    print("Token F1:", round(f1, 4))
    print(
    "Semantic Similarity:",
    round(similarity, 4)
)
    print(
    "Direct Answer Relevance:",
    round(direct_relevance, 4)
)

    print(
    "Adjusted Answer Relevance:",
    round(adjusted_relevance, 4)
)

    print("Noncommittal:", noncommittal)

    if result["question_type"] == "out_of_corpus":
        print("Excluded from mean answer relevance")

mean_em = sum(em_scores) / len(em_scores)
mean_precision = sum(precision_scores) / len(precision_scores)
mean_recall = sum(recall_scores) / len(recall_scores)
mean_f1 = sum(f1_scores) / len(f1_scores)
mean_similarity = (
    sum(similarity_scores)
    / len(similarity_scores)
)
mean_direct_relevance = (
    sum(direct_relevance_scores)
    / len(direct_relevance_scores)
)

mean_adjusted_relevance = (
    sum(adjusted_relevance_scores)
    / len(adjusted_relevance_scores)
)

print("\n===== EVALUATION SUMMARY =====")
print("Total questions:", len(results))
print("Exact matches:", sum(em_scores))
print("Mean Exact Match:", round(mean_em, 4))
print("Mean Token Precision:", round(mean_precision, 4))

print("Mean Token Recall:", round(mean_recall, 4))

print("Mean Token F1:", round(mean_f1, 4))
print(
    "Mean Semantic Similarity:",
    round(mean_similarity, 4)
)
print(
    "Answerable Questions:",
    len(direct_relevance_scores)
)

print(
    "Mean Direct Answer Relevance:",
    round(mean_direct_relevance, 4)
)

print(
    "Mean Adjusted Answer Relevance:",
    round(mean_adjusted_relevance, 4)
)

print(
    "Noncommittal Answers:",
    noncommittal_count
)