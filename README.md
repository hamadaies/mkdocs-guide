# MkDocs guide agent

Ask the MkDocs guide for answers and screenshots.

![LangGraph flow from document retrieval through the agent and its tools](results/graph.png)

## Results

**Text retrieval** · Each cell shows target hits and mean reciprocal rank (MRR). Tokens are the mean context size at top 3. Time is median search latency.

| Development set | Top 1 | Top 3 | Top 5 | Tokens | Time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed MiniLM | 6/12 · 0.500 | 11/12 · 0.694 | 11/12 · 0.694 | 684 | 5.6 ms |
| Fixed BM25 | 8/12 · 0.667 | 10/12 · 0.736 | 10/12 · 0.736 | 705 | 0.16 ms |
| Fixed fusion | 8/12 · 0.667 | 10/12 · 0.736 | 11/12 · 0.757 | 716 | 5.36 ms |
| Heading MiniLM (app) | 6/12 · 0.500 | 11/12 · 0.681 | 11/12 · 0.681 | 431 | 5.24 ms |
| Heading BM25 | 7/12 · 0.583 | 9/12 · 0.653 | 9/12 · 0.653 | 504 | 0.2 ms |
| Heading fusion | 6/12 · 0.500 | 8/12 · 0.583 | 11/12 · 0.642 | 449 | 5.37 ms |
| Heading E5 | 8/12 · 0.667 | 11/12 · 0.792 | 11/12 · 0.792 | 409 | 10.87 ms |

| Validation set | Top 1 | Top 3 | Top 5 |
| --- | ---: | ---: | ---: |
| MiniLM, original questions | 6/6 · 1.000 | 6/6 · 1.000 | 6/6 · 1.000 |
| MiniLM, extra questions | 2/6 · 0.333 | 5/6 · 0.528 | 5/6 · 0.528 |
| E5, original questions | 5/6 · 0.833 | 6/6 · 0.889 | 6/6 · 0.889 |
| E5, extra questions | 4/6 · 0.667 | 4/6 · 0.667 | 5/6 · 0.708 |

| Check | Score |
| --- | --- |
| CLIP screenshot retrieval | 3/4 at top 1 · 4/4 at top 2 |
| Qwen tool routing | 5/5 expected routes · clock called on both date-dependent prompts |
| Automated tests | 6/6 passed |

[Chunking and search runs](results/dev.json) · [Encoder comparison](results/comparison.json) · [Image ranks](results/validation.json) · [Agent traces](results/)

## Run locally

Requires Git, uv, and a running Ollama instance.

```sh
uv sync --locked --python 3.13
git clone https://github.com/mkdocs/mkdocs.git mkdocs
git -C mkdocs checkout 2862536793b3c67d9d83c33e0dd6d50a791928f8
ollama pull qwen3:4b-instruct
uv run uvicorn app:app --port 8732
```

[Open the app](http://127.0.0.1:8732/) · [Sample answer](results/trace-5.json) · [MkDocs license](MKDOCS-LICENSE)
