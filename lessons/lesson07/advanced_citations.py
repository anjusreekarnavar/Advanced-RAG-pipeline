import chromadb
from sentence_transformers import SentenceTransformer
from ollama import chat
import re



model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

client = chromadb.PersistentClient(
    path="/Users/s5284664/RAG/research-rag/lessons/lesson06/chroma_db"
)

collection = client.get_collection(
    name="enterprise_documents"
)

records=collection.get(include=["metadatas"])

filenames=sorted({
    metadata["filename"]
    for metadata in records["metadatas"]


})
print("\n Available documents")
print("0. All documents")

for index, filename in enumerate(filenames,start=1):
    print(f"{index}. {filename}")

selection=input("\nSelect documents (e.g 1,4 or 0 for all):")

selected_indices=[int(value.strip()) for value in selection.split(",")]

metadata_filter = None

if selected_indices != [0]:

    if any(
        index < 1 or index > len(filenames)
        for index in selected_indices
    ):
        raise ValueError("Invalid document selection")

    selected_files = [
        filenames[index - 1]
        for index in selected_indices
    ]

    if len(selected_files) == 1:

        metadata_filter = {
            "filename": selected_files[0]
        }

    else:

        metadata_filter = {
            "filename": {
                "$in": selected_files
            }
        }

print("Applied filter:", metadata_filter)

question = input("Enter your question: ")


question_embedding = model.encode(
    question,
    normalize_embeddings=True
)

#results = collection.query(
   # query_embeddings=[question_embedding.tolist()],
  #  n_results=3,
  #  where={
   #     "$or":[
   #     {"file_type":".pdf"},
   #     {"filename":"remote_work_policy.txt"}
     
   # ]},
   # include=["documents", "metadatas", "distances"]
#)
results = collection.query(
    query_embeddings=[question_embedding.tolist()],
    n_results=3,
    where=metadata_filter,
    include=["documents", "metadatas", "distances"]
)


source_registry = {}
context_parts = []

threshold = 0.4

for text, metadata, distance in zip(
    results["documents"][0],
    results["metadatas"][0],
    results["distances"][0]
):

    similarity = 1 - distance

    if similarity < threshold:
        continue

    source_id = len(source_registry) + 1

    source_registry[source_id] = {
        "filename": metadata["filename"],
        "page": metadata.get("page", "N/A"),
        "chunk_index": metadata["chunk_index"],
        "similarity": round(similarity, 4),
        "content": text
    }

    context_parts.append(
        f"[{source_id}]\n"
        f"Source: {metadata['filename']}\n"
        f"Content: {text}"
    )

print("\nSource registry:")

for source_id, source in source_registry.items():
    print(source_id, source)
if not context_parts:
    print("I don't know based on the provided context.")
    exit()

context = "\n\n".join(context_parts)

prompt = f"""
Answer the question using only the provided context.

Rules:
- Cite supporting sources using their reference numbers.
- Use citations in the format [1], [2], etc.
- Do not invent citation numbers.
- If the context does not contain the answer, say you don't know.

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

answer = response.message.content

print("\nAnswer:")
print(answer)

citation_ids = re.findall(r"\[(\d+)\]", answer)

citation_ids = {
    int(citation_id)
    for citation_id in citation_ids
}

print("\nExtracted citation IDs:", citation_ids)
valid_citations = set(source_registry.keys())

invalid_citations = citation_ids - valid_citations

if invalid_citations:
    print("Invalid citations:", invalid_citations)

elif not citation_ids:
    print("No citations found.")

else:
    print("All citation IDs are valid.")
print("\nCited sources:")

for citation_id in sorted(citation_ids):

    if citation_id not in source_registry:
        continue

    source = source_registry[citation_id]

    print(f"\n[{citation_id}]")
    print("Filename:", source["filename"])
    print("Page:", source["page"])
    print("Chunk index:", source["chunk_index"])
    print("Similarity:", source["similarity"])