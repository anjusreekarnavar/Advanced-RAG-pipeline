from sentence_transformers import SentenceTransformer

from generation_metrics import (
    exact_match,
    token_metrics,
    semantic_similarity
)

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

ground_truth = (
    "Employees can work remotely up to three "
    "days per week with manager approval."
)

predictions = [

    "Employees can work remotely up to three days per week with manager approval.",

    "Staff are permitted to work from home for a maximum of three days each week if their manager approves.",

    "Employees can work remotely up to five days per week with manager approval.",

    "Employees cannot work remotely.",

    "Employees receive 20 days of annual leave."
]

for prediction in predictions:

    em = exact_match(
        prediction,
        ground_truth
    )

    precision, recall, f1 = token_metrics(
        prediction,
        ground_truth
    )

    similarity = semantic_similarity(
        prediction,
        ground_truth,
        model
    )

    print("\nPrediction:", prediction)

    print("Exact Match:", em)

    print("Token F1:", round(f1, 4))

    print("Semantic Similarity:", round(similarity, 4))