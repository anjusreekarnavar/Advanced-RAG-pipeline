import chromadb
from sentence_transformers import SentenceTransformer
from ollama import chat

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)
client = chromadb.PersistentClient(
    path="./chroma_db"
)
collection = client.get_collection(name="enterprise_documents")
question=input("Enter your question: ")

question_embedding=model.encode(question,normalize_embeddings=True)

results=collection.query(query_embeddings=[question_embedding.tolist()],n_results=3,include=["documents","metadatas","distances"])

context_parts=[]
sources=[]
threshold=0.4

for text, metadata, distance in zip(
    results["documents"][0],
    results["metadatas"][0],
    results["distances"][0]
):
    similarity = 1 - distance
    if similarity<threshold:
        continue
    source = metadata["filename"]

    if "page" in metadata:
        source += f", page {metadata['page']}"

    source_id = len(sources) + 1

    context_parts.append(
        f"[{source_id}] Source: {source}\n{text}"
    )

    sources.append(source)

# 7. Generate answer
if not context_parts:

    print("I don't know based on the provided context.")

else:

    context = "\n\n".join(context_parts)

    prompt = f"""
Answer the question using only the provided context.

Cite supporting sources using their reference
numbers, such as [1] or [2].

If the context does not contain the answer,
say you don't know.

Context:
{context}

Question:
{question}

Answer:
"""

    response = chat(
        model="qwen2.5:3b",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    print("\nAnswer:")
    print(response.message.content)

    print("\nRetrieved sources:")

    for i, source in enumerate(sources, start=1):
        print(f"[{i}] {source}")
