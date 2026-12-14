import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agent import ask
from retrieval import DOCS, guides, match_images, pictures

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


@app.post("/search")
def search(item: Question):
    idx = guides()
    return dict(
        passages=[idx.texts[i] for i in idx.rank(item.question, "dense")[:3]],
        images=match_images(item.question, k=2),
    )


@app.get("/images/{name}")
def image(name: str):
    if name not in {p.name for p in pictures().texts}:
        raise HTTPException(404)
    return FileResponse(DOCS / "img" / name)
