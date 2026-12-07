from sentence_transformers import SentenceTransformer

print("Downloading/loading model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

sentences = [
    "Deep learning removes noise from images.",
    "Neural networks improve noisy photographs.",
    "Kubernetes manages containerized applications."
]

embeddings = model.encode(sentences)

print("Model loaded successfully!")
print("Embedding shape:", embeddings.shape)
print("First 10 values:", embeddings[0][:10])
