import re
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

from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

query = "How can deep learning improve image resolution?"

# Generate embeddings for sentence-aware chunks
chunk_embeddings = model.encode(
    chunks,
    normalize_embeddings=True
)

# Generate query embedding
query_embedding = model.encode(
    query,
    normalize_embeddings=True
)

# Calculate cosine similarity
scores = chunk_embeddings @ query_embedding

# Rank chunks
top_indices = np.argsort(scores)[::-1]

print("\nRetrieval results:")

for rank, index in enumerate(top_indices, start=1):
    print(f"\nRank: {rank}")
    
