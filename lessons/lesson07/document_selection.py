import chromadb
from sentence_transformers import SentenceTransformer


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


for text, metadata, distance in zip(
    results["documents"][0],
    results["metadatas"][0],
    results["distances"][0]
):
    print("\n-----------------------------")
    print("Filename:", metadata["filename"])
    print("Page:", metadata.get("page", "N/A"))
    print("Similarity:", round(1 - distance, 4))
    print("Content:", text)
