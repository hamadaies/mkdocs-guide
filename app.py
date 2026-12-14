import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agent import ask
from retrieval import DOCS, pictures

app = FastAPI(title="MkDocs guide")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1200, pattern=r"\S")


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/ask")
def answer(item: Question):
    try:
        return ask(item.question)
    except (ConnectionError, httpx.ConnectError) as exc:
        raise HTTPException(503, "Start Ollama and pull the chat model.") from exc


@app.get("/images/{name}")
def image(name: str):
    if name not in {p.name for p in pictures().texts}:
        raise HTTPException(404)
    return FileResponse(DOCS / "img" / name)
