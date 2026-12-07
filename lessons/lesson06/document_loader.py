from pathlib import Path
import pymupdf
from docx import Document

def load_documents(directory):
    documents=[]
    for file_path in Path(directory).iterdir():
        if not file_path.is_file():
            continue
        extension=file_path.suffix.lower()
        if extension in [".txt",".md"]:
            text=file_path.read_text(encoding="utf-8")
            documents.append({
                "content": text,
                "metadata": {
                    "filename": file_path.name,
                    "file_type": extension,
                    "source": str(file_path.resolve())
                }
            })
        elif extension==".pdf":
            with pymupdf.open(file_path) as pdf:
                for pagenumber,page in enumerate(pdf,start=1):
                    text=page.get_text("text")
                    if not text.strip():
                        continue
                    documents.append({
                        "content": text,
                        "metadata": {
                            "filename": file_path.name,
                            "file_type": extension,
                            "source": str(file_path.resolve()),
                            "page": pagenumber
                        }
                    })
        elif extension==".docx":
            word_document=Document(file_path)
            paragraphs=[paragraph.text for paragraph in word_document.paragraphs if paragraph.text.strip()]
            text="\n".join(paragraphs)
            if not text.strip():
                continue
            documents.append({
                "content": text,
                "metadata": {
                    "filename": file_path.name,
                    "file_type": extension,
                    "source": str(file_path.resolve())
                }
            })
            
    return documents
if __name__ == "__main__":

    documents = load_documents("/Users/s5284664/RAG/research-rag/lessons/lesson06")

    for document in documents:

        print("\n-----------------------------")
        print("Filename:", document["metadata"]["filename"])
        print("Page:", document["metadata"].get("page", "N/A"))
        print("Characters:", len(document["content"]))

    print("\nTotal document records:", len(documents))
