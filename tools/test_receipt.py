import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("receipt", Path(__file__).with_name("receipt.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class ReceiptTest(unittest.TestCase):
    def test_catalog(self):
        paths = sorted((mod.ROOT / "benchmarks").glob("*.json"))
        self.assertTrue(paths)
        for p in paths:
            self.assertEqual(mod.check(p)["id"], p.stem)

    def test_bad_units_and_duplicate_rows(self):
        r = json.loads(next((mod.ROOT / "benchmarks").glob("*.json")).read_text())
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / (r["id"] + ".json")
            original = r["metrics"][0].copy()
            r["metrics"][0]["unit"] = "made-up"
            p.write_text(json.dumps(r))
            with self.assertRaisesRegex(AssertionError, "unknown unit"):
                mod.check(p)
            r["metrics"][0] = original
            r["metrics"].append(original)
            p.write_text(json.dumps(r))
            with self.assertRaisesRegex(AssertionError, "duplicate metric"):
                mod.check(p)
