import json
from ollama import chat
import numpy as np
from generation_metrics import normalize_answer
def generate_reverse_questions(answer,n=3,model_name="qwen2.5:3b"):
    
    prompt = f"""
    Generate {n} different questions that can be
    answered using the answer provided below.

    Instructions:
    - Each question must be answerable from the answer.
    - Do not introduce additional information.
    - Return exactly {n} questions.
    - Return only a JSON object.
    - Do not include explanations.

    Example output:

    {{
    "questions": [
        "Question one?",
        "Question two?",
        "Question three?"
    ]
    }}

    Answer:
    {answer}
    """
    response=chat(model=model_name,messages=[{
            "role":"user",
            "content":prompt
    }],
    format="json",
    options={"temperature":0.0})
    data=json.loads(response.message.content)
    questions=data["questions"]


    if (
        not isinstance(questions, list)
        or len(questions) != n
        or not all(
            isinstance(q, str) and q.strip()
            for q in questions
        )
    ):
        raise ValueError(
            "Invalid reconstructed questions"
        )

    return questions
def reverse_question_relevance(
    question,
    answer,
    model,
    n=3,
    model_name="qwen2.5:3b"
):

    reverse_questions = generate_reverse_questions(
        answer,
        n=n,
        model_name=model_name
    )

    all_questions = [question] + reverse_questions

    embeddings = model.encode(
        all_questions,
        normalize_embeddings=True
    )

    original_embedding = embeddings[0]

    reverse_embeddings = embeddings[1:]

    similarities = np.dot(
        reverse_embeddings,
        original_embedding
    )

    relevance = float(np.mean(similarities))

    return relevance, reverse_questions, similarities

def is_noncommittal(question,answer):
    normalized_question=normalize_answer(question)
    normalized_answer=normalize_answer(answer)
    noncommittal_answers = {
        "i don't know",
        "i don't know based on the provided context",
        "i do not know",
        "there is insufficient information",
        "i cannot answer based on the available information",
        "i'm not sure"
    }
    if not normalized_answer:
        return True

    if normalized_answer == normalized_question:
        return True

    if normalized_answer in noncommittal_answers:
        return True

    return False
def adjusted_answer_relevance(question,answer,model,n=3,model_name="qwen2.5:3b"):

    if is_noncommittal(question,answer):
        return 0.0, [], [], True
    relevance, reverse_questions, similarities = (reverse_question_relevance(
        question,
        answer,
        model,
        n=n,
        model_name=model_name
    )
    )

    return relevance, reverse_questions, similarities, False