"""Exercise the portable Arc helpers without requiring a GPU in CI."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SKILL = Path(__file__).resolve().parents[1] / "skills" / "intel-arc-inference"
SCRIPTS = SKILL / "scripts"


def run(script, *args):
    return subprocess.run([sys.executable, SCRIPTS / script, *args], capture_output=True, text=True)


class ArcHelpers(unittest.TestCase):
    def test_inventory_distinguishes_igpu_dgpu_and_unknowns(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for n, (vendor, kind, pci_id) in enumerate([
                ("8086", "030000", "b082"), ("8086", "038000", "e211"),
                ("8086", "030000", "e222"), ("8086", "030000", "e223"),
                ("8086", "060000", "4321"), ("1002", "030000", "1234"),
            ]):
                slot = root / f"0000:0{n}:00.0"
                slot.mkdir()
                for key, value in (("vendor", vendor), ("class", kind), ("device", pci_id)):
                    (slot / key).write_text("0x" + value)
            proc = run("arc_inventory.py", "--sysfs", str(root))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            rows = json.loads(proc.stdout)["devices"]
            self.assertEqual([d["model"] for d in rows], ["Arc B390", "Arc Pro B60", "Arc Pro B65", "Arc Pro B70"])
            self.assertTrue(all(d["numa_node"] is None and d["current_link_speed"] is None for d in rows))

    def test_roofline_uses_the_slowest_rank_and_observed_yield(self):
        args = ("--rank", "2", "500", "--rank", "2", "400")
        base = json.loads(run("rank_roofline.py", *args).stdout)
        self.assertEqual(base["critical_rank_zero_based"], 1)
        self.assertEqual(base["memory_ms_per_step"], 5)
        self.assertNotIn("memory_only_output_tokens_per_s", base)
        full = json.loads(run("rank_roofline.py", *args, "--tokens-per-step", "3").stdout)
        self.assertEqual(full["memory_only_output_tokens_per_s"], 600)
        self.assertNotEqual(run("rank_roofline.py", "--rank", "2", "0").returncode, 0)
