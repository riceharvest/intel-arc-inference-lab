# Quantified Xe2 ↔ CUDA Mapping & Feature Placement

Use this reference whenever translating a CUDA kernel, serving optimization, or profiling habit onto Intel Arc (**Xe2 Battlemage** B60/B65/B70 and **Xe3 Panther Lake** B390). Rough 1:1 analogies hide scale-factor and execution-model traps that break occupancy, correctness, or multi-GPU scaling.

## 1. Quantified hardware & stack correspondence

| Concept | NVIDIA CUDA | Intel Xe2 (Battlemage B60 / B65 / B70) | Quantified delta & agent guardrail |
| --- | --- | --- | --- |
| **Compute cluster** | **SM** (128 CUDA cores, 4 Tensor Cores, up to 228 KB L1/Shared) | **Xe2-core** (8× 512-bit XVEs, 8× 2048-bit XMX, 256 KB unified L1/SLM) | B70 = 32 Xe2-cores (256 XMX); B60/B65 = 20 Xe2-cores (160 XMX). One work-group runs on one Xe2-core. |
| **Execution unit** | **CUDA Core** (scalar ALU inside SIMT warp) | **XVE** (512-bit native **SIMD16** vector engine + 8 hardware thread slots) | Do **not** assume Xe1 `16 EU / SIMD8` specs on Xe2. Native width is **SIMD16** (also supports `SIMD32`). |
| **Execution model** | Hardware-driven **SIMT** (32-thread lockstep warp with runtime divergence mask) | Compiler-driven **SIMD** (IGC vectorizes into SIMD16/32 with compile-time predication) | Write contiguous lane-0..15 accesses (`16 × 4 B = 64 B` cache line) and avoid complex nested divergence. |
| **Lockstep group** | **Warp** (fixed 32 threads) | **Sub-group** (`SIMD16` native on Xe2; `SIMD32` supported) | Never hardcode 32-lane warp masks or bitfields. Specify `reqd_sub_group_size(16)` or query runtime sub-group size. |
| **Work partition** | Grid → Thread Block → Warp → Thread | ND-Range → Work-group → **Sub-group** (1 HW thread) → Work-item | **1 hardware thread slot = 1 sub-group** (16 or 32 work-items), not 1 scalar work-item. Max 64 sub-groups/Xe2-core. |
| **Matrix engine** | **Tensor Core** (`wmma` / `mma` / `wgmma`) | **XMX** (`DPAS` / SYCL `joint_matrix` / oneDNN `brgemm`) | Native Xe2 DPAS granularity is `8×16` (FP16/BF16) / `8×32` (INT8). Misaligned dimensions waste compute on padding. |
| **Register file** | 256 KB/SM (32-bit registers, fine-grained allocation) | **64 KB/XVE** (**512 KB/Xe2-core**); **64-byte GRF** in **128-reg** (Small, 8 KB/thr, 8 thr/XVE) or **256-reg** (Large, 16 KB/thr, 4 thr/XVE) mode | Exceeding 128 GRFs jumps to Large mode (halving thread slots) or spills to scratch memory. Verify `0` spills with `ocloc -device bmg`. |
| **On-core scratchpad** | **Shared Memory** (up to ~228 KB/SM, 32 banks) | **SLM** (up to **128 KB/Xe2-core** out of 256 KB L1/SLM, **16 banks**) | Use swizzle or padding to keep bank conflicts < 5%. Check resident work-groups with `scripts/xe2_occupancy.py`. |
| **IR & compiler** | CUDA C++ → `nvcc` → **PTX** → `ptxas` → **SASS** | OpenCL C / SYCL / ESIMD → Clang → LLVM IR → **SPIR-V** → **IGC (`ocloc`)** → **Xe2 ISA** | SPIR-V is portable across vendors, but `zeModuleCreate()` JIT costs tens–hundreds of ms. Ship AOT `.bin` (`ocloc -device bmg`) or enable persistent caches. |
| **Low-level runtime** | CUDA Driver API / Streams / CUDA Graphs | **Level Zero** (`ze*`) / Command Queues / reusable **Command Lists** + Events/Fences | Separate command recording from submission; chain kernels with device events instead of host fences. |
| **Unified memory** | UVM (page migration across PCIe/NVLink) | **USM** (`Host` / `Device` / `Shared`) | True zero-copy applies to **iGPU (B390)** sharing system DRAM; on discrete B60/B65/B70, `Device` stays in GDDR6 and `Host` crosses PCIe. |
| **Multi-GPU interconnect** | NVLink / NVSwitch + NCCL | **PCIe 5.0 ×8 (B60) / ×16 (B65/B70)** + Level Zero IPC P2P / oneCCL | Never extrapolate NVLink TP scaling. Model the slowest rank (`scripts/rank_roofline.py`) and verify all 12 directed pairs on 4× B70. |
| **Telemetry & profiling** | `nvidia-smi`, Nsight Systems, Nsight Compute | `intel_gpu_top` / `xpu-smi`, Level Zero timestamps, **VTune** (`gpu-offload`, `gpu-hotspots`), `ONEDNN_VERBOSE=1` | Do not infer microarchitectural stalls from GPU busy % alone; pair timelines with VTune `XVE Active/Stall/Idle`, `L3 BW`, and `XMX Busy`. |

## 2. Where features belong (agentic porting decision table)

When deciding how to implement or port a CUDA optimization on Intel Arc, place each feature at the correct hardware tier:

| CUDA habit / optimization | Where it belongs on Intel Arc (Xe2 / Xe3) | Common mistake to avoid |
| --- | --- | --- |
| `__shfl_xor_sync`, warp reduce, warp broadcast | **Sub-group collectives** (`sub_group_shuffle_xor`, `sub_group_reduce_add`, `sub_group_broadcast`) in registers (1–2 cycles, zero barriers) | Emulating warp shuffles through SLM + `barrier()` (10–100× slower) or assuming 32 lanes on SIMD16. |
| Shared-memory GEMM / FlashAttention Q/KV staging | **SLM** (`__local` / `local_accessor`) with 16-bank swizzle/padding + query-blocked KV reuse | Allocating > 64 KB SLM per work-group without checking `xe2_occupancy.py`, collapsing resident work-groups to 1. |
| CUTLASS / WMMA Tensor Core matmul | **XMX DPAS** (`intel_sub_group_*_matrix_mad_*`, SYCL `joint_matrix`, or oneDNN `brgemm`) with load-time tile repacking for 64 B coalesced reads | Running FP32 accumulation inputs through XMX (FP32 cannot use XMX; requires FP16/BF16/INT8/INT4) or ignoring misaligned tail padding. |
| High-register unrolled loops | Explicit **GRF mode & spill audit** via `ocloc -device bmg`; shrink sparse MoE tiles (e.g., `[64×64]` → `[32×64]`) and mask inactive sub-groups | Letting IGC silently spill GRFs to scratch memory or chasing 100% occupancy at the cost of register thrashing (50–75% is often optimal). |
| CUDA Graphs / stream capture | **Reusable Level Zero Command Lists** + device-side `ze_event_handle_t` dependencies | Calling `zeCommandListHostSynchronize` / `clFinish` per layer or inside profiling hooks. |
| CUDA PTX JIT cache | **AOT kernel binaries (`ocloc -device bmg`)** or persistent cache (`CL_CONFIG_USE_PERSISTENT_CACHE=1`, `SYCL_CACHE_PERSISTENT=1`) | Mixing cold `zeModuleCreate` shader compilation into TTFT or P99 latency measurements. |
| NCCL AllReduce / AllGather over NVLink | **Direct Level Zero IPC P2P** with verified peer pairs, sharded duplicated work (e.g., sparse indexers), and rank-ordered FP32 accumulation (`#pragma OPENCL FP_CONTRACT OFF`) | Assuming `zeDeviceCanAccessPeer` guarantees serving uses P2P, or assuming TP4 beats 4× TP1 at matched concurrency when the model fits on one card. |
| UVM oversubscription | **iGPU (B390):** zero-copy USM with explicit CPU+GPU memory/TDP accounting. **dGPU (B60/B65/B70):** keep weights/KV in GDDR6 `Device` memory and isolate host-mapped tables (e.g., PLE/Engram) explicitly | Treating 4× 32 GB B70s as a unified 128 GB pool or assuming host-mapped tables are "free" across PCIe. |

Adapted and quantified from [Jonathan Ding's Xe2 Architecture & iGPU Inference guide](https://jonathanding.github.io/llm-learning/en/articles/xe2-gpu-architecture/) and reconciled against Intel Xe2 Battlemage official specifications and live B70 receipts ([full architecture review](../../../docs/xe2-architecture-review.md)).
