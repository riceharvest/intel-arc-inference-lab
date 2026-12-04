#!/usr/bin/env python3
"""Check benchmark receipts or print result rows. No dependencies or GPU required."""
import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ("id", "workload", "hardware", "protocol", "sources", "limitations", "metrics")
UNITS = {"tok/s", "ms", "s", "bytes", "GB/s", "GiB", "nats", "bits/byte", "ratio", "tokens"}
KINDS = {"source-backed", "local-measurement", "independent-reproduction"}

def check(p):
    r = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(r, dict):
        raise ValueError("expected a JSON object")
    assert r.get("schema_version") == 1, "schema_version must be 1"
    assert r.get("evidence") in KINDS, "unrecognized evidence label"
    assert all(r.get(k) for k in FIELDS), "required field missing or empty"
    assert r["id"] == p.stem and re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", r["id"]), "id must match filename"
    for k in ("workload", "hardware", "protocol"):
        assert isinstance(r[k], str) and r[k].strip(), f"invalid {k}"
    for k in ("sources", "limitations", "metrics"):
        assert isinstance(r[k], list) and r[k], f"invalid {k}"
    for link in r["sources"]:
        u = urlsplit(link)
        assert u.scheme == "https" and u.hostname and not u.username and not u.password, "use public https URLs"
    assert all(isinstance(x, str) and x.strip() for x in r["limitations"]), "document limitations"
    seen = set()
    for m in r["metrics"]:
        assert isinstance(m, dict) and set(m) == {"name", "config", "value", "unit"}, "invalid metric keys"
        k = (m["name"], m["config"])
        assert all(isinstance(x, str) and x.strip() for x in k) and k not in seen, "invalid or duplicate metric"
        seen.add(k)
        assert type(m["value"]) in (int, float) and math.isfinite(m["value"]) and m["value"] >= 0, "invalid measurement"
        assert m["unit"] in UNITS, "unknown unit"
    return r

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["check", "csv"])
    p.add_argument("files", nargs="*", type=Path)
    opt = p.parse_args()
    files = opt.files or sorted((ROOT / "benchmarks").glob("*.json"))
    if not files:
        p.error("no receipts")
    try:
        rows = [check(x) for x in files]
        assert len({x["id"] for x in rows}) == len(rows), "duplicate receipt IDs"
    except (OSError, AssertionError, AttributeError, KeyError, OverflowError, TypeError, ValueError) as exc:
        p.exit(1, f"invalid receipt: {exc}\n")
    if opt.action == "check":
        print(f"{len(rows)} receipts passed")
    else:
        w = csv.writer(sys.stdout)
        w.writerow(("receipt", "evidence", "workload", "metric", "config", "value", "unit"))
        for r in rows:
            for m in r["metrics"]:
                w.writerow((r["id"], r["evidence"], r["workload"], m["name"], m["config"], m["value"], m["unit"]))

if __name__ == "__main__":
    main()
