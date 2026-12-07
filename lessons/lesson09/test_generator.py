from generator import build_context, build_prompt, generate_answer
from retrievers import hybrid_retrieve

question = "How many days can employees work remotely?"

retrieved_ids = hybrid_retrieve(question, k=3)

context, source_registry = build_context(retrieved_ids)

prompt = build_prompt(question, context)

print("===== QUESTION =====")
print(question)

print("\n===== RETRIEVED IDS =====")
print(retrieved_ids)

print("\n===== PROMPT =====")
print(prompt)

answer = generate_answer(question, context)

print("\n===== GENERATED ANSWER =====")
print(answer)

print("\n===== EXPECTED ANSWER =====")
print(
    "Employees can work remotely up to three days "
    "per week with manager approval."
)