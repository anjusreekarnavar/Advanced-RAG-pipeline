from rank_bm25 import BM25Okapi
import numpy as np

documents = [
    "Employees can work remotely up to three days per week.",
    "Employees receive 20 days of annual leave.",
    "Multi-factor authentication is mandatory.",
    "ERR-5037 indicates a database connection timeout.",
    "ERR-5038 indicates an authentication failure.",
    "Neural radiance fields represent three-dimensional scenes."
]

tokenized_documents = [
    document.lower().split()
    for document in documents
]

print("Tokenized documents:")

for document in tokenized_documents:
    print(document)

bm25 = BM25Okapi(tokenized_documents)

print("\nCorpus statistics:")

print("Total documents:", bm25.corpus_size)
print("Average document length:", bm25.avgdl)
print("Document lengths:", bm25.doc_len)

print("\nIDF values:")

for term in ["err-5037", "err-5038", "employees", "database"]:
    print(term, ":", bm25.idf.get(term, 0))

print("\nTerm frequencies in document 4:")

print(bm25.doc_freqs[3])

question=input("\n Enter your question")
tokenized_question = question.lower().split()
print("\nTokenized question:",tokenized_question)

scores = bm25.get_scores(tokenized_question)

print("\nBM25 scores:")

for document, score in zip(documents, scores):
    print(f"{score:.4f}: {document}")

top_indices=np.argsort(scores)[::-1][:3]
print("\nTop 3 documents:")

for index in top_indices:
    print("Document:", documents[index])
    print("BM25 score:", round(scores[index], 4))
    print("----------------------")