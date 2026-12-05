---
name: intel-arc-inference
description: Measure and tune local LLM inference on Intel Arc B390 integrated graphics and Arc Pro B60, B65, and B70 discrete GPUs. Use for Xe2/Xe3 kernel profiling, TTFT, decode, quantization, speculative decoding, caching, or multi-GPU scaling.
---

# Intel Arc inference optimization

Start with the user's operating point. A faster solo chat, a shorter first request, four overlapping streams and a model that fits in less memory have different winning configurations. Pick a primary metric and preserve the user's accuracy, context, memory and concurrency requirements.

## Establish the baseline

1. Identify the PCI device and the engine actually serving the request. On Linux, run `python3 scripts/arc_inventory.py` from this skill directory. Capture engine commit and build flags, GPU runtime/compiler versions, model and tokenizer revisions, cache settings and the startup line that identifies the active backend. Consult [GPU profiles](references/hardware.md) before choosing a kernel target or a bandwidth budget.
2. Fix prompt IDs, generation length, temperature/seed, draft depth, request arrival pattern and cache state. Put weights, build caches and benchmark output on the storage requested by the operator. Separate storage/load time, shader or JIT warmup, uncached TTFT, engine prefill and retained-prefix decode. Record actual prompt lengths, cached tokens and finish reasons.
3. Run the engine's native benchmark and a matching serving request. Time solo and the useful concurrency level separately. For synchronized requests report total useful tokens per elapsed interval, per-stream rates, and throughput during the common decode overlap. A positive overlap interval and complete responses establish that a shared run exercised concurrency.
4. Estimate traffic on each critical rank. Include replicated dense layers and head, routed expert weights actually selected, scales, KV reads, state and transfers where observable. Use a checksummed read probe larger than cache for sustained bandwidth. The helper takes decimal GB per step and GB/s for each rank, plus measured useful tokens emitted per step. [Roofline and profiling guide](references/diagnosis.md)

## Run a controlled experiment

Trace a few representative warm steps before changing a kernel. Pick the most expensive **exposed** stage. Write down the hypothesized cause, expected time saved, and what measurement would disprove it. Change one independent variable. Alternate stock/candidate/candidate/stock and retain each sample, its output hash and the baseline drift. Rerun a close result. Use a fresh server when a change affects startup, JIT, cache format or buffer layout.

- For long TTFT, time prompt ingestion and GPU prefill separately. Sweep legal chunk sizes and inspect matmul tiling, sparse-index work, state updates and per-rank duplication. Check short, partial and long chunks.
- For slow decode or poor TP scaling, inspect the checkpoint's actual tensor dtypes, rank-local dimensions, residency, routed expert placement, launch shapes and communication. Measure the production branch of each kernel. The release label alone cannot identify an expert's weight type.
- For speculation, measure the target alone, then the same target plus drafts. Capture proposed, accepted and generated tokens, draft and verify time, and any rollback. Exercise both accept and reject paths. Change prompt ending and length independently if there is a context-specific cliff.
- For quantization, preserve the checkpoint's scales, calibration, rounding and accumulation order for exactness claims. Compare with a same-pack reference, include a planted incorrect result and size the buffers for the actual number of active experts. Report a changed arithmetic path as a separate quality comparison.

Select the result using the requested metric and its noise band. Run the winner at the claimed context and stream counts with fresh and resumed prefixes. Compare full token IDs or hashes against same-configuration serial output and check fixed-seed sampling when the backend promises it. Preserve negative results, cold-start costs, per-device memory and any workloads that regress. Record the reproducer, code revision and a compact receipt. Follow the target project's existing GPU lock and contribution workflow when applicable.

This Intel-specific workflow adapts the experiment method of [Sybil Solutions’ inference optimisation skill](https://github.com/sybil-solutions/inference-optimisation-skill/tree/fda968e7fc1996aa23c67139c755fe541c9d4be0). [Upstream MIT notice](LICENSE.sybil)
