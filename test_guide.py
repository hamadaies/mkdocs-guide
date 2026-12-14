import json
import re
import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

from agent import CASES, K, get_time, search_mkdocs_docs
from retrieval import CAP, clean, guides, match_images, pictures, sections


class GuideTests(unittest.TestCase):
    def test_fences_and_cleaning(self):
        with TemporaryDirectory() as temp:
            p = Path(temp) / "test.md"
            p.write_text(
                "# Title\n## nav\n```yaml\n# comment\nnav:\n  - Home: index.md\n```"
            )
            blocks = list(sections(p))
            self.assertEqual(len(blocks), 1)
            self.assertEqual(blocks[0][0], "Title > nav")
            self.assertIn("  - Home: index.md", blocks[0][1])
        self.assertEqual(clean("!!! note\n[link](foo)"), "note\nlink")

    def test_clock(self):
        for zone in ("UTC", "Africa/Cairo"):
            clock = datetime.strptime(
                get_time.invoke({"timezone": zone}), "%A %d %B %Y, %H:%M:%S"
            )
            now = datetime.now(ZoneInfo(zone)).replace(tzinfo=None)
            self.assertLess(abs((now - clock).total_seconds()), 60)

    def test_search_tool(self):
        found = search_mkdocs_docs.invoke(
            {"query": "Show me a screenshot of the Windows Python installer."}
        )
        self.assertEqual(found.count("Source: "), K + 1)
        self.assertIn("Source: img/win-py-install.png (image)", found)

    def test_index(self):
        idx = guides()
        self.assertEqual(idx.db.d, 384)
        self.assertEqual(len({t.split(" | ")[0] for t in idx.texts}), 9)
        self.assertLessEqual(
            max(len(idx.encoder.tokenizer(t).input_ids) for t in idx.texts), CAP
        )
        self.assertIn("copyright", idx.texts[idx.rank("copyright", "dense")[0]])

    def test_images(self):
        idx = pictures()
        self.assertEqual(idx.db.d, 512)
        self.assertEqual(len(idx.texts), 11)
        self.assertEqual(
            idx.texts[idx.rank("Windows Python installer", "dense")[0]].name,
            "win-py-install.png",
        )
        self.assertEqual(
            match_images("Show me a screenshot of the Windows Python installer."),
            ["win-py-install.png"],
        )
        self.assertIn("readthedocs.png", match_images("screenshot of read the docs"))
        self.assertEqual(match_images("Show me a screenshot of a cat"), [])
        self.assertEqual(match_images("Show me a screenshot of Docker Compose"), [])
        self.assertEqual(
            match_images("Show me a screenshot of MkDocs copyright settings"), []
        )

    def test_recorded_routes(self):
        for i, (question, expected) in enumerate(CASES, 1):
            with self.subTest(question=question):
                trace = json.loads(Path(f"results/trace-{i}.json").read_text())
                self.assertEqual(trace["question"], question)
                self.assertEqual({c["tool"] for c in trace["calls"]}, expected)
                self.assertTrue(trace["answer"])
                self.assertGreaterEqual(trace["context"].count("Source: "), K)
                if i == 5:
                    self.assertIn("win-py-install.png", trace["context"])
                for call in trace["calls"]:
                    if call["tool"] == "get_time" and i == 3:
                        year = re.search(r"\d{4}", call["result"]).group()
                        self.assertIn(year, trace["answer"])


if __name__ == "__main__":
    unittest.main()
