import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)
client=chromadb.PersistentClient(
    path="./chroma_db"
)

collection=client.get_collection(name="enterprise_documents")
question=input("Enter your question: ")

question_embedding=model.encode(question,normalize_embeddings=True)

results=collection.query(query_embeddings=[question_embedding.tolist()],n_results=3,include=["documents","metadatas","distances"])

for text, metadata, distance in zip(
    results["documents"][0],
    results["metadatas"][0],
    results["distances"][0]
):

    similarity = 1 - distance

    print("\n-----------------------------")
    print("Filename:", metadata["filename"])
    print("Page:", metadata.get("page", "N/A"))
    print("Chunk index:", metadata["chunk_index"])
    print("Similarity:", round(similarity, 4))
    print("Content:", text)

