# Contributing to the Intel Arc Pro Inference Lab

A failed run with a specific version, command, and error is as useful as a fast
run. Prefer a small reproducible report over a screenshot or a headline number.

1. Search existing reports. When an upstream issue exists, link it rather
   than duplicating the issue or speaking for its maintainer.
2. Record board model and memory per device, count, PCIe link and topology,
   host OS/kernel, driver and user-space runtime versions, workload revision,
   exact command, and what you expected. Note display or power limits when
   relevant. Mark missing facts as unknown; do not infer a transport path.
3. Record correctness/recovery alongside performance. Include warmup, timed
   sampling, workload boundaries and units. Compare only matched runs.
4. Keep licensed weights, secrets, customer data, usernames, private hosts,
   network identifiers and raw logs out of the repository. Prefer a sanitized
   minimal excerpt and an upstream link. Third-party content retains its
   own license and attribution.

## Add a benchmark receipt

Copy the shape of a JSON file in [benchmarks/](benchmarks/), use a descriptive
filename and matching ID, and list the exact measurement scope and limitations.
Use `source-backed` for a faithful summary of a public first-party result,
`local-measurement` for a new checked run with public evidence, or
`independent-reproduction` for a separately run comparison. The validator
checks the shape of the catalog, not the truth of a speed claim.

```sh
python3 tools/receipt.py check
python3 tools/receipt.py csv
python3 -m unittest discover -s tools -p 'test_*.py'
```

This is an independent lab, not a vendor support channel. For security-sensitive
findings, don't open a public issue here; use the affected upstream project's
responsible disclosure channel.
