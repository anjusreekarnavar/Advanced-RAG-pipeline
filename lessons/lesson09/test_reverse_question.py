from reverse_question import (
    generate_reverse_questions
)

answer = (
    "Employees can work remotely up to three "
    "days per week with manager approval."
)

questions = generate_reverse_questions(
    answer,
    n=3
)

print("Answer:", answer)

print("\nReconstructed questions:")

for index, question in enumerate(
    questions,
    start=1
):

    print(f"{index}. {question}")