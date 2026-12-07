import chromadb


client=chromadb.PersistentClient(path="../lesson06/chroma_db")

collection=client.get_collection(name="enterprise_documents")

results=collection.get(include=["metadatas"])

print("Total records:",len(results["ids"]))

document_counts={}

for metadata in results["metadatas"]:
    filename=metadata["filename"]
    if filename not in document_counts:
        document_counts[filename]=1
    else:
        document_counts[filename]+=1
print("Total documents:",len(document_counts))
for filename,count in document_counts.items():
    print(f"{filename}: {count} chunks")
    