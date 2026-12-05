# Intel Arc Pro B70 inference benchmarks

[Back to the lab](../README.md)

## Qwen4-35B-A3B FP8 on four B70s

With a 16K synthetic prompt in cache, the TensorFold fork generated 227.1 tok/s for one request and 324.2 tok/s across four. Timing just the part where all four were decoding gave 334.4 tok/s. In a separate cold-prefill run, splitting the sparse index across cards cut time to first token from 22.295 to 20.246 seconds at 65,152 input tokens. [TP2 and TP4 tables, commands and raw data](tensorfold-b70.md#fp8-decode-and-cold-prefill)

Looking for the native quants? The TFQ runs cover Ultra, Pro, Balanced, Compact and Micro, including how much memory each pack uses per card. Ultra also has a head-to-head comparison of plain decode and its own embedded drafter on code and chat. [TFQ measurements](tensorfold-b70.md#native-tfq-serving)

## TensorFold on Qwen3.8

On Qwen3.8-27B, plain decode went from 34.0 to 56.3 to 76.0 tok/s on one, two and four B70s respectively. The rig had 32 GB per card and a 230 W cap per card. The same report measured W4A8 prefill at 3,203 input tok/s with roughly 8K tokens. [Hardware and results](https://github.com/ashhart/TensorFold/issues/3583) · [Checkpoint recipe](https://github.com/ashhart/TensorFold/blob/main/docs/xpu/RECIPE-qwen38-27b-b70.md) · [Upstream merge](https://github.com/ashhart/TensorFold/pull/3587)

If the model fits on one card, you can also run four independent workers. A single TP4 group served eight streams at 417.4 aggregate tok/s. Four TP1 workers serving 32 streams in total delivered 1,006.9 aggregate tok/s. Those runs used different concurrency levels. Record both the number of workers and the requests per worker when you repeat them. [Topology comparison](https://github.com/ashhart/TensorFold/issues/3583)

Flash Next used 19.79 GiB of VRAM per device at 16K context and 23.81 GiB at 262,144 positions on four cards. Its PLE table used another 29.80 GiB of host RAM. Later Xe2 patches changed the kernels and drafting behavior. [Memory measurements](https://github.com/ashhart/TensorFold/pull/3587) · [Xe2 kernel follow-up](https://github.com/ashhart/TensorFold/pull/3603)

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

## Tessera on Xe2

- **Time to first token.** Qwen3-0.6B BF16 ran on one B70 with greedy decoding and 128 output tokens. At 512 input tokens, the native Xe2 kernels cut TTFT from 2,085 to 69.0 ms against Tessera’s generic OpenCL path. At 4K, it fell from 16,660 to 608.4 ms. [Paired kernel runs](https://github.com/kindlingai/tessera/pull/1623)
- **Four-card decode.** Qwen3.6-27B `int4_g32` reached 57.71 tok/s at short context and 55.03 at 4K. One GPU and TP4 produced identical greedy outputs for both the 512-token and 4K prompts over 128 generated tokens. [Hardware tests](https://github.com/kindlingai/tessera/pull/1623)
- **Peer communication.** A four-rank BF16 Butterfly reduction took 35.02 µs per sum at 5,120 floats. All 25,000 sums in the P2P soak completed correctly. [Collective benchmark](https://github.com/kindlingai/tessera/pull/1624)

## How to repeat a run

1. Pin the engine commit, model, tokenizer and prompt token IDs. Compare greedy output tokens against the baseline. For a seeded concurrent run, check each stream against the same request and seed served alone.
2. Record the build flags, OS, kernel, driver, compute runtime, PCIe topology and power limit. Include the weight and cache formats and the highest host and per-card memory use you observed.
3. Time loading separately. For a cold prompt, turn off prefix reuse. For a warm prompt, record how many tokens hit the cache. Say whether you timed prefill inside the engine or waited at the client for the first token.
4. Keep the output limit and request count the same on both builds. Repeat the short and 4K cases and a longer prompt you care about. Report individual and combined decode rates, p50 and p95 latency, the sample count and the interval you timed.
5. If a request hangs, runs out of memory or gives different tokens, save the smallest command that triggers it and the last setup that worked.

For TensorFold, start with the [tools used on the B70 rig](https://github.com/ashhart/TensorFold/issues/3583). For Tessera, the [Xe2 kernel tests](https://github.com/kindlingai/tessera/pull/1623) and [collective soak](https://github.com/kindlingai/tessera/pull/1624) include their commands. Run `python3 tools/receipt.py csv` from the lab root to export the measurements.
