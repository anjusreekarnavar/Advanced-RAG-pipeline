from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field

app=FastAPI(title="Document Mnagament API")

class DocumentCreate(BaseModel):
    filename:str=Field(...,min_length=1)
    file_type:str
    decription: str | None=None

class DocumentResponse(BaseModel):
    document_id:int
    filename:str
    file_type:str
    decription: str | None=None

documents={}
next_id=1


@app.post("/documents",response_model=DocumentResponse,status_code=201)
def create_document(data:DocumentCreate):
    global next_id
    document={
        "document_id":next_id,
        **data.model_dump()
    }
    documents[next_id]=document
    next_id+=1
    return document
@app.get("/documents",response_model=list[DocumentResponse])
def list_documents():
    return list(documents.values())
@app.get("/documents/{document_id}",response_model=DocumentResponse)
def get_document(document_id:int):
    if document_id not in documents:
        raise HTTPException(status_code=404,detail="Document not found")
    return documents[document_id]
@app.delete("/documents/{document_id}")
def delete_document(document_id:int):
    if document_id not in documents:
        raise HTTPException(status_code=404,detail="Document not found")
    del documents[document_id]
    return{"message":"Document deleted successfully"}

