from sentence_transformers import SentenceTransformer

from generation_metrics import answer_relevance

from reverse_question import reverse_question_relevance


model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

question = "How many days can employees work remotely?"

answers = {

    "Correct detailed answer":
        "Employees can work remotely up to three days per week with manager approval.",

    "Incorrect numerical answer":
        "Employees can work remotely up to five days per week.",

    "Correct short answer":
        "Three days.",

    "General statement":
        "Remote working is becoming increasingly popular among employees.",

    "Different policy":
        "Employees receive 20 days of annual leave.",

    "Unrelated answer":
        "Paris is the capital of France.",

    "Repeated question":
        "How many days can employees work remotely?",

    "Abstention":
        "I don't know based on the provided context."
}


for answer_type, answer in answers.items():

    direct_score = answer_relevance(
        question,
        answer,
        model
    )

    print("\n" + "=" * 60)

    print("Answer type:", answer_type)

    print("Answer:", answer)

    print(
        "Direct relevance:",
        round(direct_score, 4)
    )

    try:

        reverse_score, reverse_questions, similarities = (
            reverse_question_relevance(
                question,
                answer,
                model,
                n=3
            )
        )

        print("\nReconstructed questions:")

        for q, similarity in zip(
            reverse_questions,
            similarities
        ):

            print(
                f"- {q}: {float(similarity):.4f}"
            )

        print(
            "\nReverse relevance:",
            round(reverse_score, 4)
        )

        print(
            "Difference:",
            round(reverse_score - direct_score, 4)
        )

    except (ValueError, KeyError, TypeError) as error:

        print("Reverse evaluation failed:", error)