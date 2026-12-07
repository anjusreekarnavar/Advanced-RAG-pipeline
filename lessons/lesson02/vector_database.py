import chromadb
from sentence_transformers import SentenceTransformer
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)
client=chromadb.PersistentClient(path="./chromadb")

collection=client.get_or_create_collection(name="research_documenst",metadata={"hnsw:space":"cosine"})

documents = [
    "CNNs are effective for image denoising.",
    "Transformers can restore degraded images.",
    "Diffusion models generate high-quality images.",
    "Image super-resolution improves image resolution.",
    "Neural networks can reconstruct missing image regions."
]
embeddings = model.encode(
    documents,
    normalize_embeddings=True
).tolist()

collection.upsert(ids=[f"doc_{i}" for i in range(len(documents))],
    documents=documents,
    embeddings=embeddings
)

print("Documents stored:", collection.count())

query="How can machine learning model improve image resolution?"

query_embedding= model.encode(
    [query],
    normalize_embeddings=True
).tolist()

results=collection.query(query_embeddings=query_embedding, n_results=3)

# Display results
for i in range(len(results["documents"][0])):
    document = results["documents"][0][i]
    distance = results["distances"][0][i]

    print(f"\nRank: {i + 1}")
    print(f"Document: {document}")
    print(f"Distance: {distance:.4f}")
    print(f"Similarity: {1 - distance:.4f}")


