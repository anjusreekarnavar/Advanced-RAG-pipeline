from fastapi import FastAPI , Request
from contextlib import asynccontextmanager
from sentence_transformers import SentenceTransformer
from pydantic import BaseModel

@asynccontextmanager
async def lifespan(app:FastAPI):
    print("Loading embedding model")
    app.state.model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    print("Model loaded successfully")
    yield
    print("Releasing Model...")
    del app.state.model
app=FastAPI(lifespan=lifespan)
class EmbeddingRequest(BaseModel):
    text:str

@app.post("/embed")
def embed(data:EmbeddingRequest,request:Request):
    model=request.app.state.model
    embedding=model.encode(data.text,normalize_embeddings=True)
    return{
        "text":data.text,
        "dimension":len(embedding),
        "embedding":embedding[:5].tolist()
    }