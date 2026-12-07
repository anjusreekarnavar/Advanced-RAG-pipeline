from pathlib import Path
# Reading text document from a file using pathlib

document_dir=Path("/Users/s5284664/RAG/research-rag/lessons/lesson06")

#file_path = Path("remote_work_policy.txt")

#text = file_path.read_text(encoding="utf-8")

files=list(document_dir.iterdir())
for file_path in files:

    if file_path.suffix.lower() not in [".txt", ".md"]:
        continue
    text = file_path.read_text(encoding="utf-8")


    print("Filename:", file_path.name)
    print("Number of words:", len(text.split()))
    print("file type", file_path.suffix)
    print("Content:", text)

