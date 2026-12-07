from completeness import evaluate_completeness
from required_facts import required_facts

facts = required_facts["q1"]

answers = {
    "Complete answer":
        "Employees can work remotely up to three days per week with manager approval.",

    "Missing condition":
        "Employees can work remotely up to three days per week.",

    "Incorrect numerical value":
        "Employees can work remotely up to five days per week with manager approval.",

    "Short answer":
        "Three days.",

    "Contradictory answer":
        "Employees cannot work remotely."
}

for answer_type, answer in answers.items():

    score, evaluations = evaluate_completeness(
        answer,
        facts
    )

    print("\n" + "=" * 60)
    print("Answer type:", answer_type)
    print("Answer:", answer)

    for item in evaluations:

        fact_id = item["id"]

        print("\nFact:", facts[fact_id - 1])
        print("Covered:", item["covered"])
        print("Evidence:", item.get("evidence", ""))
        print("Reason:", item["reason"])

    print("\nCompleteness:", round(score, 4))