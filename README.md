# MkDocs guide agent

Ask the MkDocs guide for answers and screenshots.

![LangGraph flow from document retrieval through the agent and its tools](results/graph.png)

## Run locally

Requires Git, uv, and a running Ollama instance.

```sh
uv sync --locked --python 3.13
git clone https://github.com/mkdocs/mkdocs.git mkdocs
git -C mkdocs checkout 2862536793b3c67d9d83c33e0dd6d50a791928f8
ollama pull qwen3:4b-instruct
uv run uvicorn app:app --port 8732
```

[Open the app](http://127.0.0.1:8732/) · [Sample answer](results/trace-5.json) · [Retrieval results](results/validation.json) · [MkDocs license](MKDOCS-LICENSE)
