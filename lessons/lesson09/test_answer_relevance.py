from sentence_transformers import SentenceTransformer

from reverse_question import reverse_question_relevance

from generation_metrics import answer_relevance


model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

question = "How many days can employees work remotely?"

answer = (
    "Employees can work remotely up to three "
    "days per week with manager approval."
)

relevance, reverse_questions, similarities = (
    reverse_question_relevance(
        question,
        answer,
        model,
        n=3
    )
)

direct_relevance = answer_relevance(
    question,
    answer,
    model
)

print("Original question:", question)

print("Generated answer:", answer)

print("\nReconstructed questions:")

for index, (reverse_question, similarity) in enumerate(
    zip(reverse_questions, similarities),
    start=1
):

    print(f"\nQuestion {index}: {reverse_question}")

    print("Similarity:", round(float(similarity), 4))

print("\n===== RELEVANCE COMPARISON =====")

print(
    "Direct relevance:",
    round(direct_relevance, 4)
)

print(
    "Reverse-question relevance:",
    round(relevance, 4)
)