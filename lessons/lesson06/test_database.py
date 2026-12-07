import chromadb

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(
    name="enterprise_documents"
)

results = collection.get(
    where={"filename": "remote_work_policy.txt"},
    include=["documents", "metadatas"]
)

for document, metadata in zip(
    results["documents"],
    results["metadatas"]
):
    print("\nStored document:")
    print(repr(document))

    print("\nMetadata:")
    print(metadata)