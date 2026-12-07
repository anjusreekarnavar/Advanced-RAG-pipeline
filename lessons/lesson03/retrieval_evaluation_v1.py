import re

from sentence_transformers import SentenceTransformer
import numpy as np


def sentence_chunk_text(text, chunk_size=40, overlap=1):
    if chunk_size <= 0 or overlap < 0:
        raise ValueError("Invalid chunk size or overlap")

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())

    chunks = []
    current_chunk = []
    current_size = 0

    for sentence in sentences:
        sentence_size = len(sentence.split())

        if current_chunk and current_size + sentence_size > chunk_size:
            chunks.append(" ".join(current_chunk))

            # Keep the last 'overlap' sentences
            current_chunk = (
                current_chunk[-overlap:].copy()
                if overlap > 0 else []
            )
            current_size = sum(
                len(s.split()) for s in current_chunk
            )

            # Drop oldest overlapping sentences if necessary
            while (
                current_chunk
                and current_size + sentence_size > chunk_size
            ):
                removed = current_chunk.pop(0)
                current_size -= len(removed.split())

        current_chunk.append(sentence)
        current_size += sentence_size

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks
document = """
Image restoration aims to recover high-quality images from
degraded observations. Common degradation types include
noise, blur, low resolution, and missing image regions.

Image denoising removes unwanted noise from images.
Convolutional neural networks can learn mappings between
noisy images and clean images.

Image deblurring attempts to recover sharp images from
blurred observations. Deep learning models can estimate
sharp image structures.

Image super-resolution reconstructs high-resolution images
from low-resolution inputs. Transformer-based methods can
capture long-range dependencies for image restoration.

Image inpainting reconstructs missing image regions using
surrounding visual information.
"""

chunks = sentence_chunk_text(
    document,
    chunk_size=40
)

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i}:")
    print(chunk)
    print("Words:", len(chunk.split()))

print("\nTotal chunks:", len(chunks))


model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

questions = [
    "How can image resolution be improved?",
    "How do CNNs remove noise?",
    "What is image restoration?"
]

expected_chunks=[2,1,0]

chunk_embeddings=model.encode(chunks,normalize_embeddings=True)

correct_at_1=0
correct_at_3=0


for question, expected_chunk in zip(questions, expected_chunks):

    question_embedding=model.encode(question,normalize_embeddings=True)
    scores=chunk_embeddings @ question_embedding
    ranked_indices=np.argsort(scores)[::-1]

    top_1=ranked_indices[:1]
    top_3=ranked_indices[:3]

    correct_at_1+=int(expected_chunk in top_1)
    correct_at_3+=int(expected_chunk in top_3)

    print(f"\nQuestion: {question}")
    print(f"Expected chunk: {expected_chunk}")
    print(f"Retrieved chunks (ranked):", ranked_indices.tolist())
    print("Similarity scores:", np.round(scores, 4))


print(f"\nRecall@1: {correct_at_1 / len(questions):.2f}")
print(f"Recall@3: {correct_at_3 / len(questions):.2f}")