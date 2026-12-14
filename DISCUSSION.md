# Discussion guide

## How would you defend the design in one minute?

MkDocs puts the meaning of a setting in its heading and often puts its syntax in a YAML block. I kept those together and included the heading path in each passage. I tested how often a search found a specific passage. At three neighbors, heading-based and fixed chunks both found 11 of 12 targets. Heading-based retrieval sent about 37% fewer tokens. MiniLM and E5 tied on development hits. E5 ranked answers higher there, while MiniLM found one more validation target and ran faster on this machine. I chose MiniLM and kept the comparison reproducible.

## What exactly did you measure?

The [development labels](evaluate.py) pair each question with a source file and a phrase. A hit requires both in one returned passage after whitespace normalization. Ranks start at 1. Zero means the phrase was absent from the candidate list. With one labeled target per question, hit rate equals recall of that target. MRR@k averages 1/rank, counting a miss as zero. A match at rank 3 earns one third. A match at rank 4 earns zero at k=3.

A phrase can be too strict. The navigation question has usable guidance in writing-your-docs.md even when the labeled example in configuration.md ranks eighth. Some phrases such as custom_dir also occur outside the ideal paragraph. These scores estimate retrieval quality. They say nothing directly about factual accuracy or tool selection.

## Why three neighbors?

| Heading MiniLM | Targets in first k | MRR@k | Mean passage tokens |
| --- | ---: | ---: | ---: |
| 1 | 6/12 | .500 | 123 |
| 3 | 11/12 | .681 | 431 |
| 5 | 11/12 | .681 | 686 |

Three was the smallest tested value that reached the best coverage. Five added 255 tokens on average and found no more targets. The search ranks up to 20 candidates once, then scores prefixes. Increasing k here mostly changes the context that Qwen reads. The timing excludes generation. Token counts use the encoder tokenizer, so they only approximate the cost to Qwen.

## Why use headings? What happens at a boundary?

The parser recognizes actual Markdown headings. A comment in a fenced YAML sample cannot accidentally start a new section. The heading path repeats when a section spans several passages. There is no body overlap. This avoids paying for repeated text but can separate an explanation from its example. A block larger than the budget can still split mid-example. The fixed baseline uses the same cleaned blocks and cap, places headings inline and cuts at token boundaries. The experiment compares these two complete strategies. It cannot isolate the benefit of the heading prefix alone.

| Strategy at k=3 | Hits | MRR | Mean tokens |
| --- | ---: | ---: | ---: |
| Fixed MiniLM | 11/12 | .694 | 684 |
| Heading MiniLM | 11/12 | .681 | 431 |
| Heading BM25 | 9/12 | .653 | 504 |
| Heading fusion | 8/12 | .583 | 449 |
| Heading E5 | 11/12 | .792 | 409 |

The [full sweep](results/dev.json) includes all six chunking and search combinations at three k values. BM25 gives uncommon terms more weight and accounts for document length. Reciprocal rank fusion adds 1/(60 + rank) from each candidate list. A passage with moderate ranks in both lists can overtake a strong semantic result. That happened often enough to hurt coverage here. A different weighting or larger corpus could change the outcome.

## Why MiniLM over E5?

Both encode text in 384 dimensions. E5 uses query and passage prefixes. I used identical chunks and compared both on the same CPU with warmed indexes. Median development search took about 5 ms for MiniLM and 11 ms for E5 in [this run](results/comparison.json). Model loading, document embedding and the LLM are outside the timer. The earlier [Colab run](results/e5.json) used different hardware.

The first six held-out questions all concerned configuration. Both encoders found all six. I added six more across installation, deployment, writing, theme selection, customization and localization. MiniLM found five, E5 four. E5 had better MRR on those six (.667 against .528). The one-question margin is weak evidence. Repeated use of this set for model selection makes it validation data. A future study should reserve unseen questions, include multiple valid evidence spans and grade answers separately.

## What went wrong?

Both models ranked the target for "How can I replace the page for a missing URL?" thirteenth. MiniLM returned edit_uri_template, site_url and edit_uri. The phrase "override 404 page template" retrieved the relevant custom_dir passage first. That follow-up is a diagnosis. It does not change the recorded score. A next experiment could test query rewriting on new paraphrases.

Qwen 4B often answers MkDocs questions from memory instead of searching. An earlier version patched this in the graph, adding missing calls with keyword rules and writing some answers itself. I removed that and tried the fixes people use with small models on Ollama. Forcing a tool call does not work, because Ollama ignores `tool_choice`. With the lab's prompt Qwen searched for none of eleven test questions. Naming the tool in the prompt raised that to eight. Reminding the model once before it answered did not help: it still skipped the same three searches and sometimes answered the reminder instead of the user. Making the first step a search call fixed the docs answers, but once a search result was in the conversation Qwen would not call get_time. The graph now follows the two-step RAG pattern from the lab's `rag()` and LangChain's RAG tutorial. It always retrieves first and puts the results in the system prompt, and the model handles the clock and any further searches itself. That passed all eleven questions. The cost is a search on every request, including greetings and date questions where nobody needs one. Adding the lab's "say you don't know" rule back made Qwen skip get_time for the dated copyright line. It started calling the clock again only after the rule said explicitly that a year inside an MkDocs setting also needs get_time.

## Why FAISS and cosine?

Normalize each vector by its Euclidean length. For unit vectors the dot product is cosine similarity. Squared Euclidean distance equals 2 minus twice that score, so it produces the same ordering. FAISS IndexFlatIP scans every vector. The text matrix uses 163 × 384 × 4 = 250,368 bytes in float32. An approximate index adds tuning and recall risk for little benefit at this size. At much larger scale, compare HNSW or IVF against the exact baseline for recall, memory and latency.

## How do images work?

CLIP projects image pixels and short text into its own 512-dimensional space. CLIP similarity and MiniLM similarity have different meanings. The app shows separate ranked lists. In [four image checks](results/validation.json), the installer, search dialog and plugin diagram ranked first. Dark mode ranked second behind the toggle menu. CLIP can confuse similar layouts. OCR or captions could improve searches for text inside a screenshot.

## Council and independent assessment

Opus, Sol and Neon initially favored heading-aware chunks and testing lexical fusion. All three approved dense MiniLM at k=3 after the measurements. They flagged the small sample, the original configuration-only validation set and the danger of comparing timing across machines.

Astra chaired the review and tested the proposal independently. Its recommendation is to use heading-based MiniLM and exact cosine search, keep CLIP separate and leave fusion available for experiments. The deciding criteria were coverage at a small context budget and local inference cost. If the application showed just one result, E5's better first-place performance would deserve more weight.
