import re
from collections import Counter
import numpy as np
def normalize_answer(text):
    text=text.lower()
    text=re.sub(r"\[\d+\]","",text)
    text=" ".join(text.split())
    text=text.rstrip(".?!").strip()
    return text

def exact_match(prediction,ground_truth):
    normalized_prediction=normalize_answer(prediction)
    normalized_ground_truth=normalize_answer(ground_truth)
    return int(normalized_prediction==normalized_ground_truth)

def token_metrics(prediction,ground_truth):
    prediction_tokens=normalize_answer(prediction).split()
    ground_truth_tokens=normalize_answer(ground_truth).split()
    if not prediction_tokens or not ground_truth_tokens:
        score=float(prediction_tokens==ground_truth_tokens)
        return score,score,score
    prediction_counts=Counter(prediction_tokens)
    ground_truth_counts=Counter(ground_truth_tokens)
    common=prediction_counts & ground_truth_counts
    num_matches=sum(common.values())
    precision=num_matches/len(prediction_tokens)
    recall=num_matches/len(ground_truth_tokens)
    if precision+recall==0:
        f1=0.0
    else:
        f1=2*(precision*recall)/(precision+recall)
    return precision,recall,f1
def semantic_similarity(prediction,ground_truth,model):
    prediction=normalize_answer(prediction)
    ground_truth=normalize_answer(ground_truth)
    embeddings=model.encode([prediction,ground_truth],normalize_embeddings=True)
    precision_embedding=embeddings[0]
    ground_truth_embedding=embeddings[1]
    similarity=np.dot(precision_embedding,ground_truth_embedding)
    return float(similarity)

def answer_relevance(question,answer,model):
    return semantic_similarity(question,answer,model)
