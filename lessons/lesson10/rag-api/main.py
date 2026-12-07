from fastapi import FastAPI,Request,UploadFile,File,HTTPException
from contextlib import asynccontextmanager
from sentence_transformers import SentenceTransformer
from pydantic import BaseModel, Field
from pathlib import Path
import chromadb
from tempfile import TemporaryDirectory
from ingestion import index_documents
from typing import Literal
from sentence_transformers import CrossEncoder
from retrieval import retrieve
from generation import generate_answer

DB_PATH=(Path(__file__).resolve().parents[2]/"lesson06"/"chroma_db")
ALLOWED_EXTENSIONS={".pdf",".docx",".txt",".md"}
MAX_FILE_SIZE=10*1024*1024  # 10 MB

@asynccontextmanager
async def lifespan(app:FastAPI):
    app.state.model=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    app.state.client=chromadb.PersistentClient(path=str(DB_PATH))
    app.state.collection=app.state.client.get_collection(name="enterprise_documents")
    print("RAG resources loaded successfully")
    print("Indexed chunks",app.state.collection.count())
    app.state.reranker=CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2",device="cpu")
    yield

app=FastAPI(title="RAG API", lifespan=lifespan)
#checking access to the model and the collection
@app.get("/health")
def health(request:Request):
    collection=request.app.state.collection
    return{
        "status":"healthy",
        "indexed_chunks":collection.count()
    }
#request retrieval and response models
class SearchRequest(BaseModel):
    question:str=Field(...,min_length=3)
    top_k:int=Field(default=3,ge=1,le=20)
    strategy:Literal["dense","sparse","hybrid"]="hybrid"
    filename: str | None=None

class SearchResult(BaseModel):
    chunk_id:str
    filename:str
    page:int | None=None
    content: str
    score: float
  

class SearchResponse(BaseModel):
    question:str
    strategy: str
    results:list[SearchResult]

#defien teh response model
class CitedSource(SearchResult):
    source_id:int
class QueryResponse(BaseModel):
    question:str
    answer:str
    strategy:str
    sources:list[CitedSource]

# search endpoint
@app.post("/search", response_model=SearchResponse)
def search(data: SearchRequest, request: Request):

    results = retrieve(
        question=data.question,
        model=request.app.state.model,
        collection=request.app.state.collection,
        top_k=data.top_k,
        strategy=data.strategy,
        reranker=request.app.state.reranker,
        filename=data.filename
    )

    return {
        "question": data.question,
        "strategy": data.strategy,
        "results": results
    }
@app.post("/query", response_model=QueryResponse)
def query(data: SearchRequest, request: Request):

    results = retrieve(
        question=data.question,
        model=request.app.state.model,
        collection=request.app.state.collection,
        top_k=data.top_k,
        strategy=data.strategy,
        reranker=request.app.state.reranker,
        filename=data.filename
    )

    generated = generate_answer(
        question=data.question,
        results=results
    )

    return {
        "question": data.question,
        "strategy": data.strategy,
        **generated
    }

@app.post("/documents",status_code=201)
def upload_document(request:Request,file:UploadFile=File(...)):
    model=request.app.state.model
    collection=request.app.state.collection
    filename=Path(file.filename or "").name
    if Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400,detail=f"File type not allowed. Allowed types: {ALLOWED_EXTENSIONS}")
    content=file.file.read(MAX_FILE_SIZE+1)
    if len(content)>MAX_FILE_SIZE:
        raise HTTPException(status_code=400,detail=f"File size exceeds the maximum limit of {MAX_FILE_SIZE} bytes")
    existing=collection.get(where={"filename":filename},limit=1)
    if existing["ids"]:
        raise HTTPException(status_code=400,detail=f"File with name {filename} already exists in the collection")
    with TemporaryDirectory() as directory:
        file_path=Path(directory)/filename
        file_path.write_bytes(content)
        try:
            count=index_documents(directory,model,collection)
        except ValueError as e:
            raise HTTPException(status_code=400,detail=str(e))
    return{"filename": filename,"indexed_chunks":count,"message":"Document indexed successfully"}
@app.get("/documents")
def list_documents(request: Request):

    collection = request.app.state.collection

    records = collection.get(
        include=["metadatas"]
    )

    documents = {}

    for metadata in records["metadatas"]:

        filename = metadata["filename"]

        documents[filename] = (
            documents.get(filename, 0) + 1
        )

    return [
        {
            "filename": filename,
            "chunks": count
        }
        for filename, count in documents.items()
    ]
@app.delete("/documents/{filename}")
def delete_document(filename: str, request: Request):

    collection = request.app.state.collection

    records = collection.get(
        where={"filename": filename}
    )

    if not records["ids"]:
        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

    collection.delete(
        where={"filename": filename}
    )

    return {
        "filename": filename,
        "deleted_chunks": len(records["ids"]),
        "message": "Document deleted successfully"
    }
        
    