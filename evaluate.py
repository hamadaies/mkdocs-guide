import json
from statistics import mean, median
from time import perf_counter

from retrieval import CAP, Index, chunks

# File and verbatim evidence remain stable across different chunk boundaries.
DEV = [
    (
        "How do I add a page to the navigation?",
        "configuration",
        "minimal navigation configuration",
    ),
    (
        "How do I display a copyright notice?",
        "configuration",
        "Set the copyright information",
    ),
    (
        "What setting is mandatory for a new project?",
        "configuration",
        "must contain the `site_name`",
    ),
    ("How can I stop a build on warnings?", "configuration", "halt processing"),
    (
        "Which folder gets the generated web pages?",
        "configuration",
        "output HTML and other files",
    ),
    (
        "Can I read a variable from the environment in YAML?",
        "configuration",
        "!ENV SITE_NAME",
    ),
    ("How do I install MkDocs with pip?", "installation", "pip install mkdocs"),
    (
        "How do I publish my project on GitHub Pages?",
        "deploying-your-docs",
        "mkdocs gh-deploy",
    ),
    (
        "Can the home page be called README.md?",
        "writing-your-docs",
        "`README.md` instead of",
    ),
    ("How do I include extra_css files?", "configuration", "list of CSS files"),
    (
        "How can I override a theme template with custom_dir?",
        "customizing-your-theme",
        "custom_dir",
    ),
    ("Where do I specify the dev_addr port?", "configuration", "IP:PORT"),
]
TEST = [
    ("Which branch does gh-deploy use by default?", "configuration", "`gh-pages`"),
    ("Can I preview draft_docs without publishing them?", "configuration", "DRAFT"),
    (
        "How do I link my repository on each page?",
        "configuration",
        "link to your repository",
    ),
    (
        "Can I monitor other directories for live reload?",
        "configuration",
        "additional directories to watch",
    ),
    ("What does use_directory_urls change?", "configuration", "URL format used"),
    (
        "Where do the Markdown source files go?",
        "configuration",
        "documentation source markdown",
    ),
]


def measure(cases, index, mode):
    trials = []
    for q, file, evidence in cases:
        start = perf_counter()
        ids = index.rank(q, mode)
        ms = 1000 * (perf_counter() - start)
        hits = [index.texts[i] for i in ids]
        rank = next(
            (
                i
                for i, text in enumerate(hits, 1)
                if text.startswith(file + ".md") and evidence in " ".join(text.split())
            ),
            0,
        )
        trials.append(
            (rank, ms, [len(index.encoder.tokenizer(t).input_ids) for t in hits[:5]])
        )
    return [
        dict(
            k=k,
            hits=sum(0 < r <= k for r, _, _ in trials),
            mrr=round(mean(1 / r if 0 < r <= k else 0 for r, _, _ in trials), 3),
            tokens=round(mean(sum(ns[:k]) for _, _, ns in trials)),
            median_ms=round(median(ms for _, ms, _ in trials), 2),
            ranks=[r for r, _, _ in trials],
        )
        for k in (1, 3, 5)
    ]


if __name__ == "__main__":
    rows = []
    for style in ("fixed", "heading"):
        idx = Index(list(chunks(style)))
        assert max(len(idx.encoder.tokenizer(t).input_ids) for t in idx.texts) <= CAP
        idx.rank("warm up")
        for mode in ("dense", "bm25", "fusion"):
            for row in measure(DEV, idx, mode):
                rows.append(dict(style=style, count=len(idx.texts), mode=mode, **row))
    print(json.dumps(rows, indent=2))
    with open("results/dev.json", "w") as f:
        json.dump(rows, f, indent=2)
