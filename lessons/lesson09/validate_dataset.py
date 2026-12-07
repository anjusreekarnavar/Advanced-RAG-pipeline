import chromadb
from evaluation_dataset import evaluation_dataset

client=chromadb.PersistentClient(path="/Users/s5284664/RAG/research-rag/lessons/lesson06/chroma_db")
collection=client.get_collection("enterprise_documents"
                                 )
records=collection.get(include=["metadatas"])
available_ids=set(records["ids"])

print("Total stored chunks",len(available_ids))
print("Total evaluation questions",len(evaluation_dataset))


valid_questions=0

for sample in evaluation_dataset:
    expected_ids=set(sample["relevant_chunks"])
    missing_ids=expected_ids-available_ids
    print("\n------------------------")
    print("Question ID:",sample["id"])
    print("Question:",sample["question"])
    print("Expected chunks",expected_ids)

    if missing_ids:
        print("Missing chunks",missing_ids)
        print("Status: INVALID")
    else:
        print("Status: VALID")
        valid_questions+=1

print("\n===== VALIDATION SUMMARY =====")

print("Total questions:", len(evaluation_dataset))
print("Valid questions:", valid_questions)
print("Invalid questions:",
      len(evaluation_dataset) - valid_questions)