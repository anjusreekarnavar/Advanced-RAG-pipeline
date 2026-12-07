from fastapi import FastAPI,Query,Path  
from pydantic import BaseModel, Field

app=FastAPI()

class QueryRequest(BaseModel):
     question:str=Field(...,min_length=3,max_length=2000)
     top_k:int=Field(default=5,ge=1,le=100)
     rerank:bool=True
class Source(BaseModel):
     source_id:int
     filename:str
     chunk_id:str
     page:int|None=None
     score:float
class QueryResponse(BaseModel):
     question:str
     answer:str
     sources:list[Source]

@app.get("/")
def root():
    return{
        "message": "Hello World!"
    }

@app.get("/health")
def health():
    return{
        "status":"healthy"
    }

@app.get("/documents/{document_id}")
def get_documnets(document_id:int=Path(...,ge=1)):
    return{
        "document_id":document_id
    }
@app.get("/documents")
def list_documents(limit:int=Query(default=5,ge=1,le=100,description="Maximum number of documents to return"),
                   offset:int=Query(default=0,ge=0),description="number of documents to skip"):
       return{
            "limit":limit,
            "offset":offset}   
@app.get("/search")
def search(question:str=Query(
     ...,
     min_length=3,
     max_length=500)):
     return{
        "question":question
     }
@app.post("/query", response_model=QueryResponse)
def query(data: QueryRequest):

    return {
        "question": data.question,
        "answer": (
            "Employees can work remotely up to three days "
            "per week with manager approval [1]."
        ),
        "sources": [
            {
                "source_id": 1,
                "filename": "remote_work_policy.txt",
                "chunk_id": "chunk_1",
                "page": None,
                "score": 0.8393
            }
        ]
    }