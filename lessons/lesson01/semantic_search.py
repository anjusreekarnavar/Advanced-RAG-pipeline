from sentence_transformers import SentenceTransformer
import numpy as np

# Our document collection
documents = [
    "CNNs remove Gaussian noise from images.",
    "Transformers are used for machine translation.",
    "Deep learning restores blurry photographs.",
    "Diffusion models generate realistic images.",
    "Kubernetes manages containerized applications.",
    "Image super-resolution improves spatial resolution.",
    "Neural networks reconstruct missing image regions."
]

# Load embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

# Generate document embeddings
doc_embeddings = model.encode(
    documents,
    normalize_embeddings=True
)

# User question
query = "How can machine learning increase image resolution?"

# Generate query embedding
query_embedding = model.encode(
    query,
    normalize_embeddings=True
)

# Compute cosine similarity
scores = doc_embeddings @ query_embedding

# Retrieve the 3 highest-scoring documents
top_k = 3
top_indices = np.argsort(scores)[::-1][:top_k]

print("\nQuestion:", query)
print("\nTop matching documents:\n")

for rank, index in enumerate(top_indices, start=1):
    print(f"Rank: {rank}")
    print(f"Score: {scores[index]:.4f}")
    print(f"Document: {documents[index]}")
    print()
