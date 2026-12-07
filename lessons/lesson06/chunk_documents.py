from tracemalloc import start

from document_loader import load_documents

def chunk_documents(documents,chunk_size=150,overlap=30):

    if chunk_size<=0 or overlap <0 or overlap>= chunk_size:
        raise ValueError("Invalid chunk_size or overlap values.")
    chunks=[]
    for document in documents:
        words=document["content"].split()
        step=chunk_size-overlap

        for start in range(0,len(words),step):
            chunk_words=words[start:start+chunk_size]
            chunk={"content":" ".join(chunk_words),
		        "metadata":{**document["metadata"],"chunk_index":len(chunks)
                    }
                }
            chunks.append(chunk)
            if start+chunk_size>=len(words):
                break
    
    return chunks
if __name__ == "__main__":

    documents = load_documents("/Users/s5284664/RAG/research-rag/lessons/lesson06")

    chunks = chunk_documents(documents)

    print("Original document records:", len(documents))
    print("Total chunks:", len(chunks))

    for chunk in chunks[:5]:

        print("\n-----------------------------")
        print("Metadata:", chunk["metadata"])
        print("Words:", len(chunk["content"].split()))
        print("Content:", chunk["content"])