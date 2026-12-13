"""Run the lab in fresh interpreters. Requires the original notebook and Ollama."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

LAB = "28d9c31f309cabef301d1c6e67b2550b339620d9"


def replay(model):
    cells = json.loads(Path("agents_rag_lab.ipynb").read_text())["cells"]
    for i, cell in enumerate(cells):
        if cell["cell_type"] != "code" or i in (2, 16):
            continue
        print(f"\nCell {i}", flush=True)
        source = "".join(cell["source"])
        if i == 3:
            source = source.replace("qwen3:4b-instruct", model)
        if i == 4:
            source = source.replace("from IPython.display import Image, display", "")
            source += "\nshow = lambda graph: None"
        exec(compile(source, f"cell_{i}", "exec"), globals())
    if model != "qwen3:14b":
        return

    print("\nExercise 2")
    from datetime import timedelta

    now = datetime.now(ZoneInfo("America/New_York")).replace(microsecond=0)
    midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0)
    seconds = int(midnight.timestamp() - now.timestamp())
    question = f"How many hours until midnight in New York? It is {now.isoformat()}. Give decimal hours to four places."
    print(question, "Reference", round(seconds / 3600, 4))
    print("Without calculator", llm.invoke(question).content)

    @tool
    def calculator(hour: int, minute: int, second: int) -> float:
        """Calculate decimal hours until New York midnight given its current clock."""
        start = now.replace(hour=hour, minute=minute, second=second)
        return round((midnight.timestamp() - start.timestamp()) / 3600, 4)

    chat(
        build_agent([calculator]),
        question + " Use calculator.",
        thread="math",
        trace=True,
    )
    print("\nExercise 3")
    Path("handbook/docs/people/expenses.md").write_text(
        "# Expenses\n\nSubmit receipts in Pebble within 17 days of purchase.\n"
    )
    for i in [75, 77, 79, 84]:
        exec("".join(cells[i]["source"]), globals())
    chat(
        rag_agent,
        "At Nebula, where and by when do I submit expense receipts? Search the handbook.",
        thread="expenses",
        trace=True,
    )
    print("\nExercise 4")
    exec("".join(cells[34]["source"]).replace("> 6", "> 4"), globals())
    for msg in [
        "I'm Alex, a backend engineer.",
        "I like Python.",
        "My dog is Biscuit.",
        "I live in Cairo.",
        "I study AI agents.",
        "I enjoy cycling.",
        "I use Linux.",
    ]:
        chat(graph_summary, msg, thread="short")
        state_now = graph_summary.get_state(
            {"configurable": {"thread_id": "short"}}
        ).values
        print(len(state_now["messages"]), state_now.get("summary"))
    print("\nExercise 5")
    chat(
        rag_agent,
        "Search the Nebula handbook. What is the yearly electric bicycle allowance? If absent say you don't know.",
        thread="unknown",
        trace=True,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        replay(sys.argv[1])
    else:
        with tempfile.TemporaryDirectory() as root:
            subprocess.run(
                ["git", "clone", "-q", "https://github.com/halimo22/agents-lab", root],
                check=True,
            )
            subprocess.run(["git", "checkout", "-q", LAB], cwd=root, check=True)
            for name in ["qwen3:4b-instruct", "qwen3:14b"]:
                with open(f"{name.split(':')[1]}.txt", "w") as out:
                    subprocess.run(
                        [sys.executable, "-u", str(Path(__file__).resolve()), name],
                        cwd=root,
                        stdout=out,
                        check=True,
                    )
