"""Compare both encoders on identical passages, hardware and questions."""

import json

from evaluate import DEV, TEST, measure
from retrieval import E5, MINI, Index, chunks

EXTRA = [
    (
        "How do I separate language and region codes in a locale?",
        "localizing-your-theme",
        "underscore",
    ),
    (
        "Which color mode follows system preferences?",
        "choosing-your-theme",
        "system configuration",
    ),
    (
        "Which file sets a custom domain for GitHub Pages?",
        "deploying-your-docs",
        "add a `CNAME` file",
    ),
    (
        "How can I check which Python version is installed?",
        "installation",
        "python --version",
    ),
    (
        "Does a link to a section keep its anchor?",
        "writing-your-docs",
        "leave the anchor portion intact",
    ),
    (
        "How can I replace the page for a missing URL?",
        "customizing-your-theme",
        "override the 404 error page",
    ),
]

if __name__ == "__main__":
    texts = list(chunks())
    report = {"settings": {"chunking": "heading", "count": len(texts), "mode": "dense"}}
    for name in (MINI, E5):
        index = Index(texts, name)
        index.rank("warm up")
        report[name] = {
            split: measure(cases, index, "dense")
            for split, cases in [("dev", DEV), ("original", TEST), ("extra", EXTRA)]
        }
    with open("results/comparison.json", "w") as f:
        json.dump(report, f, indent=2)
