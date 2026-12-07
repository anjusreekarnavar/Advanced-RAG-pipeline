from nli_verifier import verify_claim


premise = (
    "Employees can work remotely up to "
    "three days per week with manager approval."
)


hypotheses = [

    "Employees are permitted to work remotely.",

    "Employees can work remotely up to three days per week.",

    "Employees can work remotely up to five days per week.",

    "Employees cannot work remotely.",

    "Manager approval is required for remote work.",

    "Employees can work remotely without manager approval.",

    "Employees receive a $200 monthly internet allowance.",

    "Paris is the capital of France."
]


for hypothesis in hypotheses:

    label, scores = verify_claim(
        premise,
        hypothesis
    )

    print("\n" + "=" * 60)

    print("Premise:", premise)

    print("Hypothesis:", hypothesis)

    print("Predicted label:", label)

    for name, score in scores.items():

        print(f"{name}: {score:.4f}")