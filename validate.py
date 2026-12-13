import json

from evaluate import TEST, measure
from retrieval import guides, pictures

index = guides()
report = {"held_out": measure(TEST, index, "dense"), "images": []}
pics = pictures()
for query, gold in [
    ("a dark mode website screenshot", "mkdocs_theme_dark_mode.png"),
    ("a Windows Python installer dialog", "win-py-install.png"),
    ("a search dialog with results", "search.png"),
    ("a tall flowchart diagram of plugin events", "plugin-events.svg"),
]:
    matches = [pics.texts[i].name for i in pics.rank(query, "dense")]
    report["images"].append(
        dict(query=query, target=gold, rank=matches.index(gold) + 1, top=matches[:3])
    )
print(report)
with open("results/validation.json", "w") as f:
    json.dump(report, f, indent=2)
