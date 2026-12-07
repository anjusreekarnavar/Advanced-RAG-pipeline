from rank_bm25 import BM25Okapi
import numpy as np
import re


# 1. Define the documents
documents = [
    "Employees can work remotely up to three days per week.",
    "Employees receive 20 days of annual leave.",
    "Multi-factor authentication is mandatory.",
    "ERR-5037 indicates a database connection timeout.",
    "ERR-5038 indicates an authentication failure.",
    "Neural radiance fields represent three-dimensional scenes."
]
stop_words = {
    "a", "an", "the", "is", "are",
    "was", "were", "what", "which",
    "how", "does", "do", "did",
    "of", "to", "in", "for",
    "and", "or", "it", "this", "that"
}



def tokenize(text):

    tokens = re.findall(
        r"\b\w+(?:-\w+)*\b",
        text.lower()
    )

    filtered_tokens = [
        token
        for token in tokens
        if token not in stop_words
    ]

    return filtered_tokens


# 3. Tokenise all documents
tokenized_documents = [
    tokenize(document)
    for document in documents
]

print("Tokenized documents:")

for document in tokenized_documents:
    print(document)


# 4. Initialise BM25
bm25 = BM25Okapi(tokenized_documents)


# 5. Accept and tokenise the question
question = input("\nEnter your question: ")

tokenized_question = tokenize(question)

print("Tokenized question:", tokenized_question)


# 6. Calculate BM25 scores
scores = bm25.get_scores(tokenized_question)

print("\nBM25 scores:")

for document, score in zip(documents, scores):
    print(f"{score:.4f}: {document}")


# 7. Rank documents in descending order
top_indices = np.argsort(scores)[::-1]


# 8. Filter zero-score and negative-score documents
top_indices = [
    index
    for index in top_indices
    if scores[index] > 0
][:3]


# 9. Display retrieved documents
print("\nTop relevant documents:")

if not top_indices:
    print("No relevant documents found.")

else:
    for index in top_indices:
        print("Document:", documents[index])
        print("BM25 score:", round(scores[index], 4))
        print("-----------------------------")
