from fastapi import FastAPI
from pydantic import BaseModel
from chatbot import get_answer

app = FastAPI()

class Query(BaseModel):
    question: str

@app.get("/")
def root():
    return {"message": "College Assistant API is running"}

@app.post("/ask")
def ask(query: Query):
    answer = get_answer(query.question)
    return {"answer": answer}