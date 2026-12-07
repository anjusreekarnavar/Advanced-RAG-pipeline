from sentence_transformers import SentenceTransformer
from ollama import chat
import numpy as np

# 1. Our knowledge base
documents = [
    "Image restoration recovers high-quality images from degraded observations.",
    "CNNs can remove image noise by learning mappings between noisy and clean images.",
    "Image super-resolution reconstructs high-resolution images from low-resolution inputs.",
    "Image deblurring recovers sharp images from blurred observations."
]

model=SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu")

question="What is the capital of Australia?"
question_embedding=model.encode(question,normalize_embeddings=True)

document_embedding=model.encode(documents,normalize_embeddings=True)
scores = document_embedding @ question_embedding
top_indices = np.argsort(scores)[::-1][:2]

for i, score in enumerate(scores):
    print(f"Document {i}: {score:.4f}")

threshhold=0.4
retrieved_documents = [
    documents[i]
    for i in top_indices
    if scores[i] >= threshhold
]

context="\n".join(retrieved_documents)

prompt=f"""
You are a question-answering assistant.

Rules:
1. Answer using ONLY the information in the context.
2. Do not use your own knowledge.
3. If the context does not contain the answer,
   respond exactly:
   I don't know based on the provided context.
4. Do not add explanations or corrections when
   the answer is unavailable.

Context:{context}
Question: {question}
"""
if not retrieved_documents:
    print("I don't know based on the provided context.")

else:

    response=chat(model="qwen2.5:3b", messages=[{"role": "user", "content": prompt}])

    print("\n Retrieved documents")
    for document in retrieved_documents:
        print("-",document)

    print("\n Generated answer")
    print(response.message.content)