from faithfulness import evaluate_faithfulness


context = (
    "Employees can work remotely up to three "
    "days per week with manager approval."
)


answers = {

    "Faithful answer":
        "Employees can work remotely up to three days per week with manager approval.",

    "Incomplete but faithful answer":
        "Employees can work remotely up to three days per week.",

    "Incorrect numerical answer":
        "Employees can work remotely up to five days per week with manager approval.",

    "Partially hallucinated answer":
        "Employees can work remotely up to three days per week with manager approval. They also receive a $200 monthly internet allowance.",

    "Contradictory answer":
        "Employees cannot work remotely.",

    "Completely unsupported answer":
        "Employees receive a $200 monthly internet allowance.",

    "Abstention":
        "I don't know based on the provided context."
}


for answer_type, answer in answers.items():

    result = evaluate_faithfulness(
        answer,
        context
    )

    print("\n" + "=" * 60)

    print("Answer type:", answer_type)

    print("Answer:", answer)

    for item in result["evaluations"]:

        print("\nClaim:", item["claim"])

        print("Label:", item["label"])

        for label, score in item["scores"].items():

            print(f"{label}: {score:.4f}")

    print("\nTotal claims:", result["total_claims"])

    print("Supported:", result["supported_claims"])

    print("Contradicted:", result["contradicted_claims"])

    print("Unsupported:", result["unsupported_claims"])

    metrics = [
        "faithfulness",
        "contradiction_rate",
        "unsupported_claim_rate",
        "ungrounded_claim_rate"
    ]

    for metric in metrics:

        value = result[metric]

        if value is None:

            print(f"{metric}: N/A")

        else:

            print(f"{metric}: {value:.4f}")