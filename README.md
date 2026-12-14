# MkDocs guide agent

Ask about MkDocs, request the current time, or combine both in a configuration example. The FastAPI app shows the answer, tool arguments, retrieved Markdown and matching screenshots. [Discussion notes](DISCUSSION.md) explain the experiments and failure cases. [Lab exercises](EXERCISES.md) cover the five tasks that precede the assignment.

## Run locally

Install [uv](https://docs.astral.sh/uv/), Git and [Ollama](https://ollama.com/). Start Ollama with `ollama serve` if it is not already running. Run the following commands in the repository root.

```sh
uv sync --locked --python 3.13
git clone https://github.com/mkdocs/mkdocs.git mkdocs
git -C mkdocs checkout 2862536793b3c67d9d83c33e0dd6d50a791928f8
ollama pull qwen3:4b-instruct
uv run uvicorn app:app --port 8732
```

Open [the app](http://127.0.0.1:8732/) or [the API explorer](http://127.0.0.1:8732/docs). The first search downloads models from Hugging Face. Once cached, set `HF_HUB_OFFLINE=1` to avoid network checks. Keep the working directory at the repository root.

## 1. Chunking

[The parser](retrieval.py) reads the nine Markdown files in `mkdocs/docs/user-guide/`. It groups top-level Markdown blocks by heading path and repeats the source filename and headings on every split. It fills a passage up to 240 MiniLM tokens including special tokens. MiniLM's limit is 256. A large block splits at tokenizer offsets. This keeps most examples intact and avoids silent truncation. There are 163 passages. The CLI page contains a build directive, so its generated help text is absent.

## 2. Cleaning

The parser strips simple HTML tags, Markdown link destinations, link definitions and the leading admonition marker. It keeps labels, warning text, inline code and configuration keys. Fenced and indented code retain their original lines so YAML indentation and CLI arguments survive. The rules target this guide and can miss complex nested Markdown.

## 3. Embeddings

The text encoder is [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). On twelve validation questions it found eleven labeled passages in the first three results. E5-small-v2 found ten. E5 ranked the development targets higher on average. See the [same-machine comparison](results/comparison.json).

## 4. Vector search and image bonus

FAISS IndexFlatIP searches L2-normalized float32 vectors exactly. Inner product then equals cosine similarity. The text index holds 384-dimensional embeddings. Heading chunks at k=3 matched fixed windows on development hits and cut the average context from 684 to 431 encoder tokens. The app caches embeddings by model name, cap and content. Remove `.cache/` to rebuild after changing model weights or preprocessing.

The second FAISS index uses [CLIP ViT-B/32](https://huggingface.co/sentence-transformers/clip-ViT-B-32) for both image pixels and image queries. It contains ten PNGs and the rasterized plugin events SVG from `docs/img/`. The Python source file is excluded. Every question searches both indexes with the same text. Up to two images that pass the thresholds are added after the three text passages, so a plain question such as "How do I install Python on Windows?" also returns win-py-install.png. The app shows any returned image under the answer. [Image results](results/validation.json) show the target in the first two for four out of four queries.

## 5. Questions and context

Each link opens the actual FastAPI response. The `context` field holds what the vector DBs returned for the question, in retrieval order, with any matching images as `Source: img/...` lines. The app shows it under `retrieve_docs`.

| Question | Evidence and result |
| --- | --- |
| [How do I add a page to the navigation?](results/trace-1.json) | Navigation guidance, a nav example and paths relative to docs_dir. No tool calls |
| [What's today's date?](results/trace-2.json) | Unrelated passages. Qwen called get_time for the local date |
| [Give me the copyright line for my mkdocs.yml with the current year.](results/trace-3.json) | The configuration.md copyright section. Qwen called get_time and combined both into a YAML line |
| [Hi, what can you help me with?](results/trace-4.json) | Unrelated passages. Direct answer, no tool calls |
| [Show me a screenshot of the Windows Python installer from the MkDocs guide.](results/trace-5.json) | Installation passages and win-py-install.png. No tool calls |

## 6. LangGraph agent

![Graph generated from the compiled LangGraph nodes and edges](results/graph.png)

[The agent](agent.py) is built from sections 9, 14 and 15 of the course lab and uses the lab's `ChatOllama` settings with Qwen 3 4B Instruct. A `retrieve_docs` node always runs first. It searches the guide with the user's question and stores the result in a `context` state field, and the agent node puts that context in its system prompt. This is the lab's `rag()` prompt, held in state the way section 7 holds `summary`. The model then runs the usual tool loop with two tools bound. `search_mkdocs_docs(query)` searches again with the model's own query. `get_time(timezone)` is the lab's clock tool and takes an IANA timezone or `local`. ToolNode runs the calls the model makes and sends the results, or any tool error, back to the model. Each request starts fresh.

## 7. Traces and limitations

The five linked traces include the model, question, retrieved context, tool calls with arguments and results, and the final answer. Qwen chose every tool call. It called get_time for the date and the copyright line and called nothing for the other three. On a wider check of eleven questions, including paraphrases, it used get_time exactly when the answer needed it and answered every MkDocs question from the retrieved docs. Because retrieval always runs, a greeting or a date question still triggers a search, and the model ignores those passages. Recorded dates refer to the run.

Two guardrails keep the agent from inventing answers or pictures. The image index returns a picture only when both its CLIP image score and the MiniLM score of its filename and alt text pass a threshold. A cat, a Docker Compose screen or a copyright-settings screenshot returns nothing. The system prompt then allows only images listed in the context and asks Qwen to say "the MkDocs docs have no such image" otherwise, and to say it doesn't know when the context doesn't answer a question. On eight such questions Qwen gave that reply for all four missing pictures and for the page-limit question. It said the docs don't cover a blog plugin or Algolia search, and it correctly cited version 1.6 for `draft_docs`. These rules live in the prompt, so a small model can still break them.

## Reproduce the evidence

```sh
uv run python evaluate.py  # fixed vs heading, BM25 vs dense vs fusion
uv run python compare.py   # both text encoders on the same machine
uv run python validate.py  # held-out questions and CLIP checks
uv run python agent.py     # replace the five recorded traces with fresh runs
uv run python -m unittest -v
uv run python draw.py      # requires Graphviz dot on PATH
```

The unit tests check the parser, clock, search tool, indexes and recorded routes. Running agent.py first exercises live generation. Model output may vary across Ollama versions. The [original assignment](https://github.com/halimo22/agents-lab/blob/28d9c31f309cabef301d1c6e67b2550b339620d9/agents_rag_lab.ipynb) is in the final cell. The sample excerpts and screenshots come from [MkDocs](https://github.com/mkdocs/mkdocs/tree/2862536793b3c67d9d83c33e0dd6d50a791928f8/docs) under its [BSD license](MKDOCS-LICENSE).
