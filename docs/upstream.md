# Upstream support, patches and related work

[Back to the lab](../README.md)

These are the patches and test runs behind the lab. If you’re working on the same code, jump into the linked thread so we can compare notes.

## What’s upstream for Qwen4 on B70?

| Work | Where it stands on December 5, 2026 |
| --- | --- |
| FP8 target, Engram and shared serving | The [geometry checks](https://github.com/ashhart/TensorFold/pull/6372), [FP8 target](https://github.com/ashhart/TensorFold/pull/6424), [shared decode and prefix reuse](https://github.com/ashhart/TensorFold/pull/6426), and [DFlash2 checkpoint reader](https://github.com/ashhart/TensorFold/pull/6423) have merged into TensorFold. |
| FP8 + DFlash2 runtime | My fork holds the [causal drafter and verifier](https://github.com/supernovae/TensorFold/pull/1), [peer drafting](https://github.com/supernovae/TensorFold/pull/2), [wider verification](https://github.com/supernovae/TensorFold/pull/3) and [long-prefill changes](https://github.com/supernovae/TensorFold/pull/4). I’ve asked whether the runtime can go up for code review while RadixArk clarifies the weight license. [Upstream discussion](https://github.com/ashhart/TensorFold/issues/6376#issuecomment-7439570858) |
| FP8 prefill | The [sparse-index tests](https://github.com/ashhart/TensorFold/pull/6425) are ready for review. The [sharded indexer](https://github.com/ashhart/TensorFold/pull/6432) and [DeltaNet kernels](https://github.com/ashhart/TensorFold/pull/6433) are upstream drafts. Their benchmark needs logprobs on the base revision. The [adapter on the fork](https://github.com/supernovae/TensorFold/pull/6) is tracked in [#6434](https://github.com/ashhart/TensorFold/issues/6434). |
| Five native TFQ packs | The original [five-pack fork](https://github.com/supernovae/TensorFold/pull/5) is now five upstream submissions. [Ultra](https://github.com/ashhart/TensorFold/pull/6454) is awaiting a maintainer device run. [Pro](https://github.com/ashhart/TensorFold/pull/6464), [Balanced](https://github.com/ashhart/TensorFold/pull/6470), [Compact](https://github.com/ashhart/TensorFold/pull/6476) and [Micro](https://github.com/ashhart/TensorFold/pull/6479) are drafts behind it. |
| Faster TFQ kernels | Both fork patches build on the Ultra PR. The upstream issues have the paired timings for [dense prefill](https://github.com/ashhart/TensorFold/issues/6466) and [packed expert decode](https://github.com/ashhart/TensorFold/issues/6472). [Prefill patch](https://github.com/supernovae/TensorFold/pull/7) · [Decode patch](https://github.com/supernovae/TensorFold/pull/8) |
| TFQ’s embedded drafter | Solo code and chat sped up, but four-way chat slowed down. The MTP change is a [fork draft](https://github.com/supernovae/TensorFold/pull/9) with the measurements in [#6488](https://github.com/ashhart/TensorFold/issues/6488). |

For a look at what would actually go into the first DFlash2 runtime PR, the [17-file diff against TensorFold main](https://github.com/supernovae/TensorFold/compare/52ef0367cda4d2c7b16bd12e077b0a9cfd557711...f305b35e886bab0b26b3fad98ddbab4e77ac1223) contains just the Zig and OpenCL changes. The 324.2 tok/s four-request run also used the peer drafting and wider verification patches linked above.

We also tried adapting draft depth to acceptance. At 8K it helped four requests on a low-acceptance prompt by 22.5%, but cost 9.9% on a high-acceptance solo run. That tradeoff is why it’s still an experiment. [Adaptive-depth results](https://github.com/ashhart/TensorFold/issues/6387)

## Earlier TensorFold work

- Qwen3.8-27B runs on one, two and four B70s. Its sharding and DFlash2 changes landed with the Flash Next merge, which also brought host-RAM PLE and embedded MTP. [B70 bring-up and timings](https://github.com/ashhart/TensorFold/issues/3583) · [27B implementation](https://github.com/ashhart/TensorFold/pull/3586) · [Flash Next merge](https://github.com/ashhart/TensorFold/pull/3587)
- The Xe2 follow-up added tile kernels, chunk scheduling and confidence-based MTP. There’s a separate set of results for long-context draft attention on the 27B. [Xe2 kernels](https://github.com/ashhart/TensorFold/pull/3603) · [Long-context tests](https://github.com/ashhart/TensorFold/issues/4005)
- The Level Zero peer collectives include fixed rank-order accumulation checks. A later TP4 AllGather change raised collective bus bandwidth by 38% in its microbenchmark. [Peer reductions](https://github.com/ashhart/TensorFold/pull/3585) · [AllGather timings](https://github.com/ashhart/TensorFold/pull/5686) · [Standalone XPU build fix](https://github.com/ashhart/TensorFold/pull/5685)

## Tessera

[Tracking issue #1409](https://github.com/kindlingai/tessera/issues/1409) ties runtime wiring, native Xe2 lowering, and peer collectives together. The table links the changes that landed in Tessera.

| Contribution by supernovae | Upstream evidence |
| --- | --- |
| Intel Level Zero runtime integration | [Merged #1411](https://github.com/kindlingai/tessera/pull/1411) |
| Intel dense decoder prefill lowering | [Merged #1412](https://github.com/kindlingai/tessera/pull/1412) |
| int4_g32 model-weight repacking | [Merged #1418](https://github.com/kindlingai/tessera/pull/1418) |
| Level Zero timestamps, graph replay, IPC and OpenCL code generation | [Merged #1622](https://github.com/kindlingai/tessera/pull/1622) |
| Xe2 XMX DPAS matmul, SIMD16 GEMV, DeltaNet, Conv1d and attention kernels | [Merged #1623](https://github.com/kindlingai/tessera/pull/1623) |
| Level Zero IPC-backed OpenCL peer collectives | [Merged #1624](https://github.com/kindlingai/tessera/pull/1624) |

## vLLM and Kybern Model Lab

The vLLM work is in progress. If you’ve got an Arc model serving, share the engine commit and prompt so we can compare runs. [Intel XPU setup in vLLM](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/#intel-xpu) · [Lab issues](https://github.com/supernovae/intel-arc-inference-lab/issues)

In Kybern Model Lab, variable-length prompts could crash grouped-query attention on XPU. The fix routes inference through PyTorch’s scaled dot-product attention. [Merged Kybern patch and regression test](https://github.com/supernovae/model-lab/pull/820)

## More people running Arc

- [SergiioB's Intel Arc Pro B70 Inference Cookbook](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook): engine and model-specific recipes for B60/B70, including vLLM, EXL3 and TensorFold. SergiioB includes commands for each setup.
- [Steve Seguin's B70 Optimization Lab](https://github.com/steveseguin/b70-optimization-lab): additional inference recipes and tuning on Arc/XPU.
- [Independent SGLang Flash Next work on four B70s](https://github.com/wu1ff/B70-LLM-Controller/blob/main/model-packs/Qwen3.8-Flash-Next-SGLang/EVIDENCE.md): wu1ff's patches, tuning notes and run receipts for W4A16 with DFlash2. The report includes the model pack and commands.
- [SGLang Intel XPU roadmap](https://github.com/sgl-project/sglang/issues/44674): tracks initial Crescent Island enablement and separates operator-level measurements from end-to-end serving performance.
- [Intel Compute Runtime](https://github.com/intel/compute-runtime) and [Level Zero conformance tests](https://github.com/oneapi-src/level-zero-tests): go here for runtime changes and generic conformance rather than training/application results.

When reporting a possible upstream defect, capture a minimal public reproducer and a known-good baseline. Separate a runtime failure from a model-format or engine regression, link a device-level test if it fails outside the engine, and record whether the same workload works on one rank. Remove private machine names, credentials, prompts and filesystem paths before attaching logs.
