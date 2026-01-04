from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from app.llm import generate_llm_response
from app.rag import RAGPipeline

app = FastAPI()

# Initialize RAG pipeline
rag = RAGPipeline()

# Pydantic model for /ask endpoint
class QueryRequest(BaseModel):
    query: str
    history: list[dict] = []

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Allow frontend origin
    allow_credentials=True,
    allow_methods=["*"],  # Allow all methods
    allow_headers=["*"],  # Allow all headers
)

@app.get("/test-llm")
def test_llm(query: str = ""):
    output = generate_llm_response(query)
    return {"input": query, "output": output}


@app.post("/ask")
def ask_endpoint(request: QueryRequest):
    answer = rag.answer(request.query, request.history)
    return {"answer": answer}
