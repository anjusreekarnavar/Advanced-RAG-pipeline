import chromadb
from sentence_transformers import SentenceTransformer
from ollama import chat
threshold=0.4
retrieved_documents=[]
documents = [
    "Image restoration recovers high-quality images from degraded observations.",
    "CNNs can remove image noise by learning mappings between noisy and clean images.",
    "Image super-resolution reconstructs high-resolution images from low-resolution inputs.",
    "Image deblurring recovers sharp images from blurred observations."
]
model=SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu")
embeddings=model.encode(documents,normalize_embeddings=True)
client=chromadb.PersistentClient(path="./chroma_db")
collection=client.get_or_create_collection(name="research_documents",
                                           metadata={"hnsw:space":"cosine"})
collection.upsert(ids=[f"doc_{i}" for i in range(len(documents))],
                  documents=documents, embeddings=embeddings.tolist())
question = "whats teh capital of Australia?"

question_embedding=model.encode(question,normalize_embeddings=True)

results=collection.query(query_embeddings=[question_embedding.tolist()],
                         n_results=2,include=["documents","distances"])


for document, distance in zip(
    results["documents"][0], results["distances"][0]):
    similarity=1-distance
    if similarity>=threshold:
        retrieved_documents.append(document)
print("\n Retrieved documents", retrieved_documents)
if not retrieved_documents:
    print("\n Generated answer")
    print("I dont know based on the provided context.")
else:
    print("\n Documents found, Proceeding to Ollama")
    context="\n".join(retrieved_documents)

    prompt=f"""
    Answer the question using only the context provided. If the answer is not in the context, respond with "I don't know based on the provided context.
    Do not use your own knowledge.
    context:{context}
    Question: {question}
    """
    response=chat(model="qwen2.5:3b",
                  messages=[
                      {"role": "user", "content": prompt}
                  ])
    print("\n Genearted answer:")
    print(response.message.content)

for document in retrieved_documents:
    print(f"\n Document: {document}")
#for document,distance in zip(results["documents"][0],results["distances"][0]):
    #similarity=1-distance
    #print(f"\n Document:{document}")
    #print(f"Cosine similarity:{similarity:.4f}")
