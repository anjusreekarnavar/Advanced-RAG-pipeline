from sentence_transformers import SentenceTransformer

# Load a pretrained embedding model
model = SentenceTransformer(
    "/Users/s5284664/RAG/research-rag/lessons/lesson01/all-MiniLM-L6-v2"
)

sentences = [
    "Deep learning removes noise from images.",
    "Neural networks improve noisy photographs.",
    "Kubernetes manages containerized applications."
]

# Generate embeddings
embeddings = model.encode(sentences)

print("Embedding shape:", embeddings.shape)
print("First embedding:", embeddings[0][:10])
