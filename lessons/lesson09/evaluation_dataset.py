evaluation_dataset = [
    {
        "id": "q1",
        "question": "How many days can employees work remotely?",
        "expected_answer": (
            "Employees can work remotely up to three "
            "days per week with manager approval."
        ),
        "relevant_chunks": ["chunk_1"],
        "question_type": "direct"
    },
    {
        "id": "q2",
        "question": "Am I allowed to do my job from home?",
        "expected_answer": (
            "Employees can work remotely up to three "
            "days per week with manager approval."
        ),
        "relevant_chunks": ["chunk_1"],
        "question_type": "semantic"
    },
    {
        "id": "q3",
        "question": "What is the professional development allowance?",
        "expected_answer": (
            "Employees can request up to $1,500 "
            "annually for approved training."
        ),
        "relevant_chunks": ["chunk_2"],
        "question_type": "keyword"
    },
    {
        "id": "q4",
        "question": "Is multi-factor authentication mandatory?",
        "expected_answer": (
            "Employees must use multi-factor "
            "authentication when accessing company systems."
        ),
        "relevant_chunks": ["chunk_0"],
        "question_type": "direct"
    },
    {
        "id": "q5",
        "question": "How does NeRF use volume rendering?",
        "expected_answer": (
            "NeRF samples coordinates along camera rays, "
            "predicts colour and volume density using a neural "
            "network, and composites these values into an image "
            "using differentiable volume rendering."
        ),
        "relevant_chunks": [
            "chunk_3",
            "chunk_6",
            "chunk_18",
            "chunk_34"
        ],
        "question_type": "technical"
    },
    {
        "id": "q6",
        "question": "What is the capital of Australia?",
        "expected_answer": (
            "I don't know based on the provided context."
        ),
        "relevant_chunks": [],
        "question_type": "out_of_corpus"
    }
]
if __name__ == "__main__":

    print("Total questions:", len(evaluation_dataset))

    for sample in evaluation_dataset:

        print("\n------------------------")
        print("ID:", sample["id"])
        print("Question:", sample["question"])
        print("Type:", sample["question_type"])
        print("Expected answer:", sample["expected_answer"])
        print("Relevant chunks:", sample["relevant_chunks"])