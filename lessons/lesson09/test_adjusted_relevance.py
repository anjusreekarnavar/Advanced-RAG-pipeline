from sentence_transformers import SentenceTransformer

from reverse_question import adjusted_answer_relevance


model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

question = "How many days can employees work remotely?"

answers = [

    "Employees can work remotely up to three days per week with manager approval.",

    "Employees can work remotely up to five days per week.",

    "Three days.",

    "How many days can employees work remotely?",

    "I don't know based on the provided context.",

    ""
]

for answer in answers:

    relevance, questions, similarities, noncommittal = (
        adjusted_answer_relevance(
            question,
            answer,
            model
        )
    )

    print("\n" + "=" * 60)

    print("Answer:", repr(answer))

    print("Noncommittal:", noncommittal)

    print(
        "Adjusted relevance:",
        round(relevance, 4)
    )

    print(
        "Reconstructed questions:",
        len(questions)
    )