# Intel Arc Pro B70 inference benchmarks

[Back to the lab](../README.md)

The numbers below are **published hardware receipts** from the cited revisions. The first job of a new run is to match configuration and measure variance, not to beat the number. Engine and model names alone are not enough to compare two rows.

## TensorFold: latency, throughput and model placement

The [original report (#3583)](https://github.com/ashhart/TensorFold/issues/3583) is the record for a four-B70 Linux system (32 GB/card, 230 W cap as reported). Qwen3.8-27B plain decode was 34.0, 56.3 and 76.0 tokens/s with one, two and four TP ranks, respectively. The same issue reports 3,203 tokens/s at roughly 8k prompt length with W4A8; that is **prefill**, not decode. Its [Qwen baseline recipe](https://github.com/ashhart/TensorFold/blob/main/docs/xpu/RECIPE-qwen38-27b-b70.md) documents the exact quantized checkpoint. For release reproduction, see the [actual merge train and parity notes (#3587)](https://github.com/ashhart/TensorFold/pull/3587) rather than using proposal numbers as current release promises.

For a model that fits on one card, the [topology comparison](https://github.com/ashhart/TensorFold/issues/3583) is more useful than one maximum: it reported 417.4 aggregate tokens/s at eight streams on one TP4 group and 1,006.9 aggregate tokens/s at 32 total streams across four TP1 workers. Concurrency is different in those rows; this is an operating-point comparison, not a same-concurrency speedup. Record both **the number of independent groups and streams per group**.

For Qwen3.8 Flash Next, the [merged TP contribution](https://github.com/ashhart/TensorFold/pull/3587) reports 19.79 GiB VRAM/device at 16k context and 23.81 GiB/device at 262,144 positions on four cards, plus a separate 29.80 GiB host-resident PLE table. Record host and device memory separately. The [Xe2 follow-up](https://github.com/ashhart/TensorFold/pull/3603) changes kernels and drafting behavior, so keep its receipts separate from the earlier ones.

### Qwen4-35B-A3B on B70

The Qwen4 measurements include FP8 with an external BF16 drafter, cold sparse prefill, native TFQ across five packs, and the embedded TFQ prediction head. Each series has its own baseline, precision, cache state and request count. The catalog exports the measurements with `python3 tools/receipt.py csv`. [Qwen4 tables, performance limits and reproduction](tensorfold-b70.md)

### Reproduce the small peer reductions

The [native FP32 collective probe](../tools/tensorfold/b70_collective.zig) exercises all six physical pairs, the paired-partial TP2 layout and TP4, then validates each reduction against the expected sum. Use a TensorFold source checkout at the [audit revision](https://github.com/supernovae/TensorFold/tree/bb24f0f9b32a0555c367e5030010337799d7ee62), its matching BMG `tp.bin` kernel image and the Zig version pinned by that checkout. Set `TF_SRC` and `TP_BIN` to their absolute paths. From the lab root run the following on the four-card rig.

```sh
work=$(mktemp -d)
cp tools/tensorfold/b70_collective.zig "$work/"
ln -s "$TP_BIN" "$work/tp.bin"
zig build-exe -O ReleaseFast -lc --dep ze --dep tp -Mroot="$work/b70_collective.zig" \
  --dep sys -Mze="$TF_SRC/zig/src/xpu/ze.zig" --dep ze -Mtp="$TF_SRC/zig/src/xpu/tp.zig" \
  -Msys="$TF_SRC/zig/src/platform/sys.zig" -femit-bin="$work/collective"
bash "$TF_SRC/tools/zig/xpu_guard.sh" 180 "$work/collective"
```

## Tessera: native kernels and peer communication

[Tessera #1623](https://github.com/kindlingai/tessera/pull/1623) carries a paired author hardware proof for native Xe2 lowering:

- Qwen3-0.6B BF16, one B70, batch 1, greedy, 128 decode tokens: reported 512/4K TTFT of **69.0/608.4 ms** on the optimized path, versus **2,085/16,660 ms** on the generic OpenCL path. This is a **within-engine change against a generic baseline**, not a cross-engine speed claim.
- Qwen3.6-27B int4_g32, four B70s: reported **57.71/55.03 tokens/s** at the short/4K endpoints. Do not compare this directly to TensorFold's Qwen3.8-27B row: model, format and engine are all different. The receipt reports bit-exact one-GPU vs TP4 greedy outputs for the specified 512/4K prompts and 128 generated tokens.
- [Tessera #1624](https://github.com/kindlingai/tessera/pull/1624) reports **35.02 µs/sum** at 5,120 floats for a four-rank BF16 Butterfly test, plus zero wrong results and zero hangs in the reported 25,000-sum P2P soak. Microbenchmark latency is not end-to-end serving throughput.

## Run the comparison you actually need

1. **Correctness:** Pin model and tokenizer revisions and exact prompt token IDs. For a same-engine optimization, capture the greedy token-ID list, compare with the reference, and record mismatches. For seeded sampling and concurrent requests, compare each stream against its own serial result with the same seed; don't claim a guarantee beyond tested settings.
2. **Memory/inventory:** Record commit, build flags, OS/kernel, driver and compute runtime, PCIe slot/link topology, clocks/power limits, weight format, cache precision, context and memory high-water marks per card and on host.
3. **Cold vs warm:** Keep load time separate. Measure steady cold-prefill with no prefix reuse and record whether the client measures TTFT or engine-only prefill. Run an explicit warm-prefix experiment separately, with hit length and saved state size.
4. **Performance:** Sweep short/4k and a justified longer context; fix max output length. Measure TTFT, per-stream decode, aggregate useful tokens/s, and latency percentiles over repeated requests. Report p50/p95 and sample count, and define precisely how you time the run. Compare equal concurrency before changing the number of streams.
5. **Failure cases:** Publish OOM admission, fallback, hangs or correctness regressions as separate results. Include the last known-good configuration and relevant sanitized instrumentation.

For TensorFold, use the maintained benchmark tools referenced in [#3583](https://github.com/ashhart/TensorFold/issues/3583) and check that script revision's flags. For Tessera, use the hardware-proof commands and settings in [#1623](https://github.com/kindlingai/tessera/pull/1623) and [#1624](https://github.com/kindlingai/tessera/pull/1624). Log commands or equivalent config alongside your measured results; only share prompts and artifacts you can publish.
