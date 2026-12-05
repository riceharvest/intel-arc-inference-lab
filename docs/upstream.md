# Upstream support, patches and related work

[Back to the lab](../README.md)

This is a navigation index, not a duplicate bug tracker. Confirm current status on the linked issue or PR before filing a new report. Technical claims stay scoped to the linked receipt.

## TensorFold

- [#3583: Proposal and device evidence for B70 TP2/TP4](https://github.com/ashhart/TensorFold/issues/3583). Byron Miller (@supernovae) filed the proposal and published exactness, latency, and throughput receipts.
- [#3585: Level Zero peer collectives and a microbenchmark](https://github.com/ashhart/TensorFold/pull/3585). Includes fixed rank-order accumulation checks.
- [#3586: Qwen3.8-27B sharding and DFlash2](https://github.com/ashhart/TensorFold/pull/3586). The individual PR appears closed; the commits landed through the [#3587 merge](https://github.com/ashhart/TensorFold/pull/3587), not a separate merge of #3586.
- [#3587: Flash Next text-only XPU serving](https://github.com/ashhart/TensorFold/pull/3587). Merged with Level Zero TP, host-RAM PLE and MTP; the merge record explicitly credits supernovae.
- [#3603: Xe2 tile kernels, chunk scheduling and confidence-based MTP](https://github.com/ashhart/TensorFold/pull/3603). Merged follow-up; see its own measurements.
- [#4005: Qwen3.8-27B long-context draft attention tuning](https://github.com/ashhart/TensorFold/issues/4005). Device findings and correctness comparisons; inspect the issue for current status and follow-ups.

- [#5686: TP4 AllGather improvement](https://github.com/ashhart/TensorFold/pull/5686). Merged; the reported increase of 38% is collective bus bandwidth, not decode throughput.

The native standalone XPU build import also landed. [Build fix #5685](https://github.com/ashhart/TensorFold/pull/5685)

For the Qwen4 generation, the lab tracks the merged FP8 reader and shared serving, sparse-prefill review drafts, all five TFQ pack submissions, and the external DFlash2 and embedded TFQ MTP fork experiments. The record includes measured regressions and links to the active optimization issues. [TensorFold on B70](tensorfold-b70.md)

## Tessera

[Tracking issue #1409](https://github.com/kindlingai/tessera/issues/1409) ties runtime wiring, native Xe2 lowering, and peer collectives together. These are **engine/runtime integration and kernel contributions**, not claims of authoring an Intel kernel-mode driver.

| Contribution by supernovae | Upstream evidence |
| --- | --- |
| Intel Level Zero runtime integration | [Merged #1411](https://github.com/kindlingai/tessera/pull/1411) |
| Intel dense decoder prefill lowering | [Merged #1412](https://github.com/kindlingai/tessera/pull/1412) |
| int4_g32 model-weight repacking | [Merged #1418](https://github.com/kindlingai/tessera/pull/1418) |
| Level Zero timestamps, graph replay, IPC and OpenCL code generation | [Merged #1622](https://github.com/kindlingai/tessera/pull/1622) |
| Xe2 XMX DPAS matmul, SIMD16 GEMV, DeltaNet, Conv1d and attention kernels | [Merged #1623](https://github.com/kindlingai/tessera/pull/1623) |
| Level Zero IPC-backed OpenCL peer collectives | [Merged #1624](https://github.com/kindlingai/tessera/pull/1624) |

## Adjacent B70 work

- [SergiioB's Intel Arc Pro B70 Inference Cookbook](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook): engine and model-specific recipes for B60/B70, including vLLM, EXL3 and TensorFold. Community data, not a replication of this lab's tests.
- [Steve Seguin's B70 Optimization Lab](https://github.com/steveseguin/b70-optimization-lab): additional inference recipes and tuning on Arc/XPU.
- [Independent SGLang Flash Next work on four B70s](https://github.com/wu1ff/B70-LLM-Controller/blob/main/model-packs/Qwen3.8-Flash-Next-SGLang/EVIDENCE.md): wu1ff's patches, tuning notes and run receipts for W4A16 with DFlash2. It is a separate workload and configuration, not a comparable TensorFold/Tessera result.
- [SGLang Intel XPU roadmap](https://github.com/sgl-project/sglang/issues/44674): tracks initial Crescent Island enablement and separates operator-level measurements from end-to-end serving performance.
- [Intel Compute Runtime](https://github.com/intel/compute-runtime) and [Level Zero conformance tests](https://github.com/oneapi-src/level-zero-tests): go here for runtime changes and generic conformance rather than training/application results.

When reporting a possible upstream defect, capture a minimal public reproducer and a known-good baseline. Separate a runtime failure from a model-format or engine regression, link a device-level test if it fails outside the engine, and record whether the same workload works on one rank. Remove private machine names, credentials, prompts and filesystem paths before attaching logs.
