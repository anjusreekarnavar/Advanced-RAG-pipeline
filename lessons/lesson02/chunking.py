def chunk_text(text, chunk_size=20, overlap=5):
    """
    Split text into overlapping word chunks.

    chunk_size: maximum words per chunk
    overlap: repeated words between adjacent chunks
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be >= 0 and < chunk_size"
        )

    words = text.split()

    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        end = start + chunk_size

        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        if end >= len(words):
            break

    return chunks


document = """
Image restoration is an important research area in computer
vision. Deep learning models are increasingly used for
image denoising, deblurring, super-resolution, and inpainting.

Convolutional neural networks learn image features through
convolutional operations. Transformer architectures use
attention mechanisms to capture relationships between
different image regions.

Diffusion models have also been applied to image restoration.
They learn iterative denoising processes and can generate
high-quality restored images.
"""

chunks = chunk_text(
    document,
    chunk_size=20,
    overlap=5
)

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i + 1}:")
    print(chunk)

print(f"\nTotal chunks: {len(chunks)}")
