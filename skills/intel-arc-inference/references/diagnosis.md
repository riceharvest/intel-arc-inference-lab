# Locate time on the critical path

## Solve the bandwidth question at the right granularity

For each rank estimate bytes touched per target or verification step. A lower bound on memory time under the stated traffic model is the largest rank-local bytes/bandwidth ratio. Measure each rank's effective bandwidth under simultaneous load if ranks share a bottleneck. Count speculative and shared throughput using measured *committed output tokens across the timed step*. Verification width counts work performed, including rejected proposals. With shared memory or host fan-out, estimate the shared controller or link separately. Combine simultaneous resource bounds with a maximum and add costs only when a trace shows serialization.

```sh
python3 scripts/rank_roofline.py --rank 3.512 600 --tokens-per-step 1
```

Supply `--tokens-per-step` as committed output tokens divided by synchronized target verification steps over the same interval. Include emitted fallback or bonus tokens once. An aggregate such as 80 accepted out of 96 proposals gives an acceptance fraction of 83.3%. It does not specify tokens per step. Omit the argument in that case and the helper reports only memory time.

This B70 example gives 5.85 ms and 170.8 output tok/s from a selected-weight model on the busiest rank. It omits other weights, cache misses, state, launch and communication costs. If weights are cache-resident, estimate actual DRAM traffic or label the streaming assumption. Four copies of a published bandwidth figure do not account for replicated work. [Measured bandwidth and weight inventory](https://github.com/supernovae/TensorFold/tree/de1b2cc83ab48c8c43969224c3acf431cd4bd8c2/docs/receipts/qwen4-b70-tfq/traffic)

## Choose the profiler for the running backend

| Observation | Discriminating measurement | Candidate if confirmed |
|---|---|---|
| Long intervals between short kernels | Compare host monotonic submission times, queue waits, GPU timestamps and request wall time. Use VTune GPU Offload/GPU Compute Hotspots when supported by the installed stack. | Batch dependent submissions, reuse command resources or eliminate a measured blocking readback. |
| TP4 delivers little more than TP2 | Inspect per-rank tensor shapes, actual bytes, expert ownership, peer direction, message size and barriers. Time the native collective for observed sizes and the slowest rank. | Remove duplicated selectors or batch peer transfers while preserving their order. Test at matched total concurrency. |
| Slow narrow expert or projection | Check the actual weight representation, scale-pointer branch, subgroup count, thread-group limits, SLM and spills at R=1 and at the real verification widths. Compare hot and model-sized working sets. | Change occupancy or partition K, preserving the required reduction order. Treat register/SLM costs and tail shapes as measured tradeoffs. |
| Fast speculative microbench, slower chat | Keep prompt IDs and seed fixed. Capture draft, verify, accepted/rejected rows, stream admission waits and state rollback. | Change depth or peer scheduling for the measured workload. Retest TTFT, aggregate and overlapping decode. |
| High “busy”, low watts | Compare board energy over prefill and decode with GPU timestamps, memory traffic and clocks. Package-level measurements require a matched CPU load. | Investigate exposed stalls or bandwidth limits before considering clock or power settings. |
| Slow load or first request | Time NVMe reads, conversion, transfers, shader build and first prefill separately. Repeat with the filesystem warm and the serving prefix cache disabled. | Reuse verified artifacts or improve placement for the observed stage. |

TensorFold native XPU uses Level Zero. Collect its native event and queue timings first. For a PyTorch XPU backend, profile host/device synchronizations and XCCL/oneCCL only when the trace or source shows they execute. For SYCL, inspect the selected driver, queue properties and dependencies. For Vulkan, capture its own device timings. Sum of overlapped kernel times across GPUs can exceed elapsed wall time. Report unresolved time separately. For a sparse model distinguish expert parallelism, tensor slicing, replicated KV and host-mapped embeddings before changing placement.

In the B70 Qwen4 FP8 investigation all 80 target shared-expert gate/up tensors were BF16, with local widths 256 and 128 at TP2 and TP4. The warm stock BF16 one-row kernel measured about 9.8 µs. A separate E4M3 experiment used width 512. Matching the stored dtype, null or populated scale pointers, width and row count determines which code a timing exercises. [Probe and raw timings](https://github.com/supernovae/TensorFold/tree/6d35a8792deae80f2a436f982f4577bb8046d9ee/docs/receipts/qwen4-b70-shared-bf16)

## Replay a native TensorFold endpoint

From the root of a pinned TensorFold checkout, set `BASE` to the local HTTP URL and `MODEL` to its served model name. These client commands exercise an already-running server. For a stock/candidate comparison, run both arms with matching checkpoint, prompts, engine options and output cap.

```sh
python3 tools/bench_openai.py "$BASE" "$MODEL" --tokens 256 --reps 3 --temperatures 0 --output solo.json
python3 tools/bench_concurrent.py "$BASE" "$MODEL" --tokens 256 --reps 3 --temperatures 0 \
  --levels 1,4 --alone --serial --output shared.json
```

Inspect per-request token hashes, cached lengths, speculative counters, errors and common overlap. The serial check is meaningful for a drafter comparison when the enabled arm accepted proposals and the disabled arm proposed zero. Repeat with fixed seeds at the desired sampling temperature. To investigate a cache or chunk change, run the project's context client on a cold prefix and then on its retained copy, holding the continuation and output cap fixed. Record input tokens divided by TTFT as an effective client rate and use engine timings for prefill-only rates. Where an engine has no compatible endpoint, apply the same comparisons to its own benchmark API. [TensorFold performance and context receipts](https://github.com/supernovae/intel-arc-inference-lab/blob/main/docs/tensorfold-b70.md)
