import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARKDOWN_LINK = re.compile(r'!?\[[^\]]+\]\(([^\s)]+)\)')

class DocumentationLinksTest(unittest.TestCase):
    def test_local_relative_links_exist(self):
        paths = list(ROOT.glob("*.md")) + list((ROOT / "docs").rglob("*.md"))
        paths.extend((ROOT / "skills").rglob("*.md"))
        self.assertTrue(paths)
        for page in paths:
            for link in MARKDOWN_LINK.findall(page.read_text(encoding="utf-8")):
                if link.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                target = page.parent / link.split("#", 1)[0]
                with self.subTest(page=page.name, link=link):
                    self.assertTrue(target.exists())
