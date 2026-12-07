from claim_extraction import extract_claims


answers = {

    "Faithful answer":
        "Employees can work remotely up to three days per week with manager approval.",

    "Incorrect numerical answer":
        "Employees can work remotely up to five days per week with manager approval.",

    "Partially hallucinated answer":
        "Employees can work remotely up to three days per week with manager approval. They also receive a $200 monthly internet allowance.",

    "Contradictory answer":
        "Employees cannot work remotely.",

    "Technical answer":
        "NeRF samples coordinates along camera rays, predicts colour and volume density using a neural network, and composites these values into an image using differentiable volume rendering.",

    "Abstention":
        "I don't know based on the provided context."
}


for answer_type, answer in answers.items():

    claims = extract_claims(answer)

    print("\n" + "=" * 60)

    print("Answer type:", answer_type)

    print("Answer:", answer)

    print("\nExtracted claims:")

    for index, claim in enumerate(
        claims,
        start=1
    ):

        print(f"{index}. {claim}")

    print("\nTotal claims:", len(claims))