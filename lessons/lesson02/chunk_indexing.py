import chromadb
from sentence_transformers import SentenceTransformer

def chunk_text(text, chunk_size=30, overlap=5):
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap")

    words = text.split()
    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + chunk_size])
        chunks.append(chunk)

        if start + chunk_size >= len(words):
            break

    return chunks

document = """
Image restoration aims to recover high-quality images from
degraded observations. Common degradation types include
noise, blur, low resolution, and missing image regions.

Image denoising removes unwanted noise from images.
Convolutional neural networks can learn mappings between
noisy images and clean images.

Image deblurring attempts to recover sharp images from
blurred observations. Deep learning models can estimate
sharp image structures.

Image super-resolution reconstructs high-resolution images
from low-resolution inputs. Transformer-based methods can
capture long-range dependencies for image restoration.

Image inpainting reconstructs missing image regions using
surrounding visual information.
"""

chunks=chunk_text(document,chunk_size=30,overlap=5)

print("Number of chunks",len(chunks))

# 2. Generate embeddings
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

embeddings=model.encode(chunks,normalize_embeddings=True).tolist()

client=chromadb.PersistentClient(path='./chroma_db')

collection=client.get_or_create_collection(name="research_chunks",metadata={"hnsw:space":"cosine"})

collection.upsert(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings,
    metadatas=[
        {
            "source": "image_restoration_notes",
            "chunk_index": i
        }
        for i in range(len(chunks))
    ]
)
print("Stored chunks:",collection.count())

query="How can deep learning improve image resolution?"

query_embedding=model.encode([query],normalize_embeddings=True).tolist()

results=collection.query(query_embeddings=query_embedding,n_results=3,
	include=["documents","metadatas","distances"])

for i, (doc, metadata, distance) in enumerate(
    zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ),
    start=1
):
    print(f"\nRank: {i}")
    print(f"Similarity: {1 - distance:.4f}")
    print(f"Source: {metadata['source']}")
    print(f"Chunk index: {metadata['chunk_index']}")
    print(f"Text: {doc}")
