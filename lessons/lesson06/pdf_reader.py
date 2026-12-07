from pathlib import Path
import pymupdf

pdf_path=Path('/Users/s5284664/RAG/research-rag/lessons/lesson06/pdfdocument.pdf')
with pymupdf.open(pdf_path) as pdf:

	print("Total pages:",len(pdf))
	for pagenumber,page in enumerate(pdf,start=1):
		text=page.get_text("text")
		print(f"\nPage {pagenumber}:----")
		print(text[:500])
	
