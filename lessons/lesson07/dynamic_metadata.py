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

question = input("Enter your question: ")
file_types=input("Enter files types(pdf,txt,docx,md,all): ")

question_embedding = model.encode(
    question,
    normalize_embeddings=True
)
metadata_filter = None

if file_types.strip().lower() != "all":

    extensions = [
        "." + extension.strip().lower().lstrip(".")
        for extension in file_types.split(",")
        if extension.strip()
    ]

    if not extensions or any(
        ext not in [".pdf", ".txt", ".docx", ".md"]
        for ext in extensions
    ):
        raise ValueError("Invalid file type")

    if len(extensions) == 1:

        metadata_filter = {
            "file_type": extensions[0]
        }

    else:

        metadata_filter = {
            "file_type": {
                "$in": extensions
            }
        }

print("Applied filter:", metadata_filter)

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
