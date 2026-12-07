from fastapi import FastAPI , UploadFile, File,HTTPException
from pathlib import Path

app=FastAPI()

UPLOAD_DIR=Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

MAX_FILE_SIZE = 10 * 1024 * 1024

@app.post("/upload", status_code=201)
async def upload_document(file:UploadFile=File(...)):
    filename=Path(file.filename or "").name
    extension=Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="unsupported file type")
    content=await file.read(MAX_FILE_SIZE+1)
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File exceeds 10 MB limit"
        )
    file_path=UPLOAD_DIR/filename
    if file_path.exists():
        raise HTTPException(
            status_code=409,
            detail="File with the same name already exists"
        )
    file_path.write_bytes(content)
    return {"filename": filename,"content_type": file.content_type,"size": len(content),"message": "File uploaded successfully"}