from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

sentences = [
    "A neural network removes noise from photographs.",
    "Deep learning is used for image denoising.",
    "A convolutional network restores corrupted images."
]

embeddings = model.encode(sentences)

similarity_matrix = util.cos_sim(
    embeddings,
    embeddings
)

print("Cosine similarity matrix:")
print(similarity_matrix)

print("\nSimilarity between sentence 1 and 2:")
print(similarity_matrix[0][1].item())

print("\nSimilarity between sentence 1 and 3:")
print(similarity_matrix[0][2].item())
