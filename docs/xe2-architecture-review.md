# Intel Xe2 & iGPU Architecture Review for LLM Inference

[Back to the lab](../README.md) · [Hardware profiles](../skills/intel-arc-inference/references/hardware.md) · [Xe2 ↔ CUDA mapping](../skills/intel-arc-inference/references/xe2-cuda-mapping.md) · [Profiling & diagnosis](../skills/intel-arc-inference/references/diagnosis.md)

This review consolidates the architecture, execution model, roofline, and profiling methodology from [Jonathan Ding's Intel iGPU Inference Learning Path](https://jonathanding.github.io/llm-learning/en/paths/intel-igpu-inference/) ([source repository](https://github.com/jonathanding/llm-learning)) and reconciles it against Intel's official Xe2 documentation and our measured Linux behavior on **Intel Arc Pro B60 / B65 / B70 (Xe2 Battlemage)** and **Arc B390 (Xe3 Panther Lake)**.

> **Scope & verification note:** The `llm-learning` articles provide a clear pedagogical framework for Roofline analysis, VTune GPU metrics, bottleneck diagnosis trees, SPIR-V/Level Zero pipelines, and Xe2-to-CUDA conceptual mapping, while noting that their text and diagrams are AI-generated. Several microarchitectural figures in those articles reflect older **Xe1 / Alchemist** parameters (`16 EUs`, `SIMD8`, `64 KB SLM`, `32-byte GRF`). The tables below preserve the methodology while correcting every hardware constant to verified **Xe2 Battlemage** and **Xe3 Panther Lake** specifications.

---

## 1. Xe1 Tutorial Assumptions vs. Verified Xe2 / Xe3 Hardware

Agents reading mixed Intel GPU docs frequently import Xe1 (Alchemist) constants into Xe2 (Battlemage) or Xe3 (Panther Lake) tuning. Check these numbers before calculating occupancy, register budgets, or tile sizes:

| Hardware parameter | Older Xe1 / tutorial figure | Verified Xe2 (Battlemage B60 / B65 / B70) | Arc B390 (Panther Lake Xe3 iGPU) | Why it matters for inference kernels |
| --- | --- | --- | --- | --- |
| Vector units per Xe-core | 16 EUs (SIMD8, 256-bit) | **8 XVEs** (native **SIMD16**, 512-bit; also SIMD32) | Xe3 Xe-cores (12 Xe-cores total) | Native subgroup width on Xe2 is **SIMD16**, not SIMD8. Targeting SIMD8 wastes half the ALU width. |
| Matrix units per Xe-core | 16 XMX (1024-bit) | **8 XMX** (2048-bit systolic arrays) | XMX per Xe3 core | B70 has 32 Xe-cores → **256 XMX**; B60/B65 have 20 Xe-cores → **160 XMX**. |
| GRF register width & modes | 128 × 32 B = 4 KB/thread | **64-byte registers**: 128 GRF (**8 KB**/thread, Small mode, 8 thr/XVE) or 256 GRF (**16 KB**/thread, Large mode, 4 thr/XVE) | Xe3 GRF (qualify via `ocloc` / device props) | Total GRF is **64 KB/XVE** (**512 KB/Xe2-core**). Large mode halves occupancy to prevent spills. |
| L1 cache + SLM per Xe-core | 64 KB SLM + 64 KB L1 | **256 KB** unified L1/SLM pool (up to **128 KB SLM** per Xe2-core) | Unified on-core L1/SLM (query via Level Zero) | Double the Xe1 SLM budget enables wider query-blocked attention and GEMM tiles per work-group. |
| Hardware thread slots | 8 slots/EU (128/Xe1-core) | **8 slots/XVE** (**64 hardware threads / sub-groups** per Xe2-core) | Query via `zeDeviceGetComputeProperties` | One hardware thread executes one **sub-group** (16 or 32 work-items), not one scalar work-item. |
| Memory pool & host link | Shared LPDDR5x (~90 GB/s), zero-copy | Dedicated GDDR6: **456 GB/s** (B60, 24 GB, PCIe 5.0 ×8) or **608 GB/s** (B65/B70, 32 GB, PCIe 5.0 ×16) | Shared system DRAM & shared CPU+GPU package TDP | iGPUs have zero-copy USM but lower shared DRAM bandwidth; discrete B70s have ~600 GB/s sustained read per card but cross-card PCIe P2P costs. |

---

## 2. Xe2 Microarchitecture & Execution Model

### Four-level compute hierarchy

```text
GPU (e.g., Arc Pro B70: 32 Xe2-cores, 256 XMX, 32 GB GDDR6 @ 608 GB/s)
 └─ Render / Compute Slices (groups of Xe2-cores sharing L2 cache & memory fabric)
     └─ Xe2-core (maps to 1+ Work-groups; 256 KB unified L1/SLM, up to 128 KB SLM)
         ├─ 8× XVE (512-bit native SIMD16 ALU, 8 hardware thread slots, 64 KB GRF each)
         └─ 8× XMX (2048-bit systolic DPAS matrix engine: FP16/BF16/INT8/INT4/INT2)
```

### Compiler-driven SIMD vs. NVIDIA SIMT

The deepest programming difference between Intel Xe2 and NVIDIA CUDA is **compiler-driven SIMD** vs. **hardware-driven SIMT**:

- **NVIDIA SIMT**: Hardware tracks per-thread execution masks across a fixed 32-thread warp (`threadIdx`). Divergent branches serialize paths via hardware masking.
- **Intel Xe2 SIMD**: The Intel Graphics Compiler (IGC) vectorizes scalar kernel code into **SIMD16 or SIMD32** instructions executed across a **sub-group** on one XVE hardware thread slot. Short branches become predicated vector instructions (`(p0) op`, `(!p0) op`) at compile time.
- **Practical consequence**:
  1. Write contiguous, vector-friendly memory accesses along the sub-group lane dimension (16 lanes × 4 B = **64-byte cache line**).
  2. Treat the **sub-group** (`SIMD16` native on Xe2) as the primary optimization unit. Sub-group shuffles, broadcasts, and reductions stay inside registers (1–2 cycles, no barriers, no SLM).
  3. Minimize work-group `barrier()` calls — cross-XVE synchronization stalls the Xe2-core thread arbiter for tens to hundreds of cycles.
  4. Verify compiled kernels with `ocloc -device bmg` (or the Xe3 target for B390) and aim for **zero GRF register spills**; spilling to scratch turns register latency into global memory latency.

### Memory hierarchy: iGPU vs. Discrete Xe2

| Storage tier | Xe2 Battlemage dGPU (B60 / B65 / B70) | Integrated GPU (Lunar Lake Xe2 / B390 Xe3) | Key optimization lever |
| --- | --- | --- | --- |
| **GRF** (private per hardware thread) | 8 KB (128 regs) or 16 KB (256 regs) per thread; 64 KB/XVE | Same architectural model (verify target SKU) | Register blocking, 0 spills, choose Small vs. Large GRF mode deliberately |
| **SLM** (work-group shared scratchpad) | Up to 128 KB/Xe2-core, 16 banks | Shared on-core SLM | Tile A/B GEMM blocks & Q/KV blocks; swizzle or pad strides to keep bank conflicts < 5% |
| **L1 Cache** (per Xe2-core) | Shares 256 KB pool with SLM | Shares on-core L1/SLM pool | Coalesced 64-byte aligned accesses; avoid scattered loads (can drop effective BW to 10–20%) |
| **L2 Cache** (device-wide shared) | Multi-MB shared L2 (16–24 MB class on BMG-G31) | Smaller shared L2 (e.g., 4–8 MB class) | Keep hot scales, router tables, and repeated KV slices cache-friendly |
| **Main Memory** | Dedicated GDDR6: 456 GB/s (B60) / 608 GB/s (B65, B70; ~600 GB/s sustained read) | Shared LPDDR5x / system DRAM (~90–120+ GB/s shared with CPU) | On iGPU: leverage zero-copy USM and avoid CPU memory contention. On dGPU: minimize per-rank touched bytes & host-mapped stalls |
| **Multi-GPU / Host Link** | PCIe 5.0 ×8 (B60) or ×16 (B65/B70) with Level Zero IPC P2P | None (single package; shares TDP with CPU & NPU) | Verify active `LnkSta` under load and all directed P2P pairs; shard duplicated selectors/indexers |

---

## 3. Quantified Xe2 ↔ CUDA Concept Mapping & Feature Placement

When an engineer or coding agent ports a CUDA kernel or optimization strategy to Intel Arc, rough 1:1 terminology tables are not enough — the **scale factors and failure modes** differ. The full agent reference lives in [`skills/intel-arc-inference/references/xe2-cuda-mapping.md`](../skills/intel-arc-inference/references/xe2-cuda-mapping.md); the summary below captures the quantified translation:

| Domain | NVIDIA CUDA | Intel Xe2 (Battlemage) | Quantified delta / porting rule |
| --- | --- | --- | --- |
| Compute cluster | **SM** (128 CUDA cores, 4 Tensor Cores, up to 228 KB L1/Shared) | **Xe2-core** (8 SIMD16 XVEs, 8 XMX engines, 256 KB L1/SLM) | Both host work-groups/blocks, but Xe2 has **64 hardware thread slots/Xe2-core** (each = 1 sub-group) vs. up to 48–64 warps/SM. |
| Lockstep SIMD unit | **Warp** (fixed 32 threads) | **Sub-group** (`SIMD16` native on Xe2; `SIMD32` supported) | Never hardcode 32-lane warp masks or `ballot` bitfields; declare `reqd_sub_group_size(16)` or query `get_sub_group_size()`. |
| Matrix engine | **Tensor Core** (`mma` / `wmma` / `wgmma`) | **XMX** (`DPAS` / SYCL `joint_matrix`) | Native Xe2 DPAS tile granularity is `8×16` (FP16/BF16) / `8×32` (INT8); misaligned shapes waste compute on padding. |
| Register file | 256 KB/SM (32-bit regs, dynamic per-thread allocation) | 512 KB/Xe2-core (64 KB/XVE; 64-byte regs in 128 or 256 mode) | Crossing 128 GRFs jumps to Large mode (halving occupancy to 4 thr/XVE) or spills to scratch. Always check `ocloc` spill stats. |
| Scratchpad memory | **Shared Memory** (32 banks, 4 B stride) | **SLM** (up to 128 KB/Xe2-core, 16 banks) | Swizzle/pad layouts for 16-bank access; oversized SLM per work-group silently caps concurrent work-groups per Xe2-core. |
| Compilation IR & binary | CUDA C++ → `nvcc` → **PTX** → `ptxas` → **SASS** | OpenCL C / SYCL / ESIMD → Clang → LLVM IR → **SPIR-V** → **IGC (`ocloc`)** → **Xe2 ISA** | SPIR-V is portable, but `zeModuleCreate` JIT costs tens–hundreds of ms. Use AOT (`ocloc -device bmg`) or persistent caches (`CL_CONFIG_USE_PERSISTENT_CACHE=1`, `SYCL_CACHE_PERSISTENT=1`). |
| Low-level runtime | CUDA Driver API / CUDA Graphs | **Level Zero** (`ze*`) / reusable Command Lists | Separate command recording from queue submission; avoid per-kernel host fences (`zeCommandListHostSynchronize`). |
| Unified memory | UVM (page migration over PCIe/NVLink) | **USM** (`Host` / `Device` / `Shared`) | True zero-copy only on iGPU; on discrete B60/B65/B70, `Device` allocations stay in GDDR6 and `Host` allocations cross PCIe. |
| Multi-GPU fabric | NVLink / NVSwitch + NCCL | PCIe 5.0 ×8/×16 + Level Zero IPC P2P / oneCCL | Never assume NVLink scaling. Model the **slowest rank** and time real 16–128 KiB reductions across all directed pairs. |
| Profilers | `nvidia-smi`, Nsight Systems, Nsight Compute | `intel_gpu_top` / `xpu-smi`, Level Zero timestamps (`ze_prof`), **VTune** `gpu-offload` & `gpu-hotspots` | Pair `intel_gpu_top` (live clocks/power/busy) with Level Zero timelines (gaps/P2P) and VTune (XVE Active/Stall/Idle, L3 BW, XMX Busy). |

### Where features belong (agentic porting checklist)

- **Warp-level reductions / transposes (`__shfl_xor_sync`)** → **Sub-group collectives** (`sub_group_shuffle_xor`, `sub_group_broadcast`, `sub_group_reduce_add`), *not* SLM + barriers.
- **Shared-memory tiled GEMM / FlashAttention Q/KV staging** → **SLM (`__local` / `local_accessor`)** with swizzled/padded indexing and explicit occupancy check via [`scripts/xe2_occupancy.py`](../skills/intel-arc-inference/scripts/xe2_occupancy.py).
- **Tensor Core GEMM (`wmma` / CUTLASS)** → **XMX DPAS** (`intel_sub_group_bf16_bf16_matrix_mad_k16` / `joint_matrix` / oneDNN `brgemm`) with load-time tile repacking so 16-lane sub-groups read contiguous 64-byte cache lines.
- **CUDA Graphs (eliminating launch gaps)** → **Reusable Level Zero Command Lists** and event-chained submissions (no CPU sync between layers).
- **Persistent CUDA JIT cache** → **AOT `.bin` via `ocloc -device bmg`** (discrete Xe2) or `CL_CONFIG_USE_PERSISTENT_CACHE=1` / `SYCL_CACHE_PERSISTENT=1` (separate cold JIT from TTFT).
- **Multi-GPU NCCL all-reduce** → **Direct Level Zero IPC P2P collectives** with strict rank-ordered FP32 accumulation (`0 → 1 → ... → tp-1`) and `#pragma OPENCL FP_CONTRACT OFF` when bit-exact parity is required.

---

## 4. Roofline Analysis: Connecting Single-Op AI to Multi-Rank Serving Floors

The Roofline model classifies every kernel by its **Arithmetic Intensity** ($\text{AI} = \text{FLOPs} / \text{Bytes}$):

$$\text{Perf}_{\text{roof}} = \min\!\left(\text{Peak}_{\text{compute}},\; \text{AI} \times \text{BW}_{\text{sustained}}\right), \qquad \text{Ridge Point} = \frac{\text{Peak}_{\text{compute}}}{\text{BW}_{\text{sustained}}}$$

Intel Xe2 GPUs have **two compute roofs** on the same chart:
1. **XMX Roof** (systolic matrix ops: FP16/BF16/INT8/INT4 GEMM, attention QK/PV projections).
2. **XVE Vector Roof** (non-matrix ops: Softmax, RMSNorm/LayerNorm, RoPE, SiLU, dequantization helpers — typically much lower than XMX peak).

### Typical LLM operator placement on Xe2

| Operator / phase | Typical AI (FLOP/Byte) | Dominant regime | Primary Xe2 optimization lever |
| --- | --- | --- | --- |
| Decode GEMV (`R = 1`), Softmax, LayerNorm, RoPE, DeltaNet state update | Low (~0.5–8) | **Memory-bound** (below Ridge Point) | Shrink touched bytes (quantization/packing), fuse elementwise ops, coalesce 64 B loads, avoid redundant reorders & replicated rank work |
| Small-batch verify / sparse MoE (`R = 2..16`) | Transitional (~4–32) | **Memory / Occupancy / Tail-bound** | Right-size tiles (`32×64` vs. `64×64`), mask inactive sub-groups, eliminate GRF spills, avoid XMX padding waste |
| Large prefill GEMM (`R = 256..4096`) & long-context QK/PV | High (> Ridge Point) | **Compute-bound** (near XMX roof) | Use XMX DPAS (`FP16`/`BF16`/`INT8`), multi-level tiling (Global → SLM → GRF `8×16`), query-blocked SLM KV reuse, align shapes |

### Bridging single-kernel Roofline and critical-rank serving floors

Single-kernel Roofline tells you **which optimization class** applies (reduce bytes vs. improve XMX utilization). For multi-GPU serving (`TP2`/`TP4`), couple it with the **critical-rank floor** in [`scripts/rank_roofline.py`](../skills/intel-arc-inference/scripts/rank_roofline.py), which now accepts both per-rank bandwidth traffic (`--rank GB_PER_STEP GB_PER_S`) and optional compute-bound parameters (`--flops-per-step` and `--peak-tflops`) to report the slowest rank's memory floor, compute floor, arithmetic intensity, and ridge point in one pass.

---

## 5. Three-Layer Performance Analysis Toolchain & VTune in Practice

Follow a three-layer profiling stack so you never jump to kernel rewrites blind:

1. **System & hardware telemetry (`intel_gpu_top`, `xpu-smi`, `arc_inventory.py`, `lspci -vv`)**
   - Confirms real-time Render/Compute engine busy %, actual clocks, board/package wattage, active PCIe `LnkSta` width/speed under load, and whether power or thermal throttling is active.
2. **Timeline & microarchitectural profiling (Level Zero timestamps + Intel VTune Profiler + compiler reports)**
   - **Native Level Zero timelines** (e.g., `LD_PRELOAD` event-pool tracers): expose host submission gaps, barrier stalls, producer skew across TP ranks, and P2P collective time without inserting blocking host syncs.
   - **Intel VTune Profiler** (`gpu-offload` for CPU-GPU bubbles; `gpu-hotspots` for microarchitectural counters):
     ```sh
     # Microarchitectural hotspots (XVE Active/Stall/Idle, L3 BW, SLM, XMX Busy)
     vtune -collect gpu-hotspots -result-dir vtune_gpu -- ./your_workload
     vtune -report summary -r vtune_gpu

     # Host-to-device submission gaps & synchronization stalls
     vtune -collect gpu-offload -result-dir vtune_offload -- ./your_workload
     ```
   - **Library & compiler correlation**: run `ONEDNN_VERBOSE=1` to map VTune kernel names back to oneDNN primitives (e.g., spotting a `brgemm` kernel with low `XMX Busy` due to dtype or layout mismatch), and inspect `ocloc -device bmg` output for register spills.
3. **End-to-end inference verification (engine benchmarks + OpenVINO `benchmark_app` + ABBA)**
   - Separate load, JIT/AOT shader warmup, cold TTFT (prefix cache off), engine-only prefill, and retained-prefix decode.
   - Use persistent shader caches (`CL_CONFIG_USE_PERSISTENT_CACHE=1`, `CL_CONFIG_PERSISTENT_CACHE_PATH=...`, `SYCL_CACHE_PERSISTENT=1`) so JIT compilation does not pollute max/P99 latency.
   - Compare builds with strict **ABBA** ordering and exact greedy token-ID parity.

### Reading VTune GPU Compute Hotspots counters

| VTune metric | Healthy signal | Warning signal & root cause | First follow-up action |
| --- | --- | --- | --- |
| **EU / XVE Active** | High (> 70–80%) on compute kernels | Low despite heavy workload | Check Stall vs. Idle below before changing math |
| **EU / XVE Stall** | Low | High (> 20–30%) → threads waiting on memory latency, SLM bank conflicts, or `barrier()` | Check L3 BW, coalescing, SLM swizzle, barrier count, and GRF spills |
| **EU / XVE Idle** | Low | High → insufficient occupancy or tiny dispatch grid | Run `xe2_occupancy.py`; check work-group size, SLM/WG, Large GRF mode, and grid width |
| **L3 / Memory Bandwidth** | Approaching sustained ceiling on decode | Near 100% with high Active/Stall → **Memory-bound** | Fuse ops, pack weights, cut replicated rank bytes, eliminate redundant reorders |
| **XMX Busy** | High on prefill GEMM / attention | Low during large MatMul → **XMX underutilized or bypassed** | Check real tensor dtype (FP32 disables XMX), scale-pointer branch, DPAS alignment |
| **SLM Usage** | Balanced with concurrent work-groups | Near 128 KB/Xe2-core → limits resident work-groups | Shrink SLM tile or double-buffer carefully; verify occupancy trade-off |

---

## 6. Common Bottleneck Patterns & Optimization Decision Tree

Every slow Intel Arc inference run starts by classifying where wall-clock time actually sits:

```text
Performance below target
 ├─ 1. GPU Busy > 80%?
 │   ├─ YES (GPU-side bottleneck) → Check Arithmetic Intensity & VTune L3 BW / XMX Busy / Stall / Idle
 │   │   ├─ High AI + Low/Moderate L3 BW + Active high
 │   │   │   └─ COMPUTE-BOUND → Verify XMX Busy (FP16/BF16/INT8 DPAS), align tiles, cut padding
 │   │   ├─ Low AI + High L3/DRAM BW (or Stall high on memory)
 │   │   │   └─ MEMORY-BOUND → Shrink touched bytes, fuse ops, pack 64B-coalesced tiles, SLM reuse
 │   │   └─ High XVE Idle or High Barrier Stall (neither BW nor XMX saturated)
 │   │       └─ OCCUPANCY / STALL-BOUND → Check xe2_occupancy.py (GRF spills, SLM/WG, WG size, grid)
 │   └─ NO (GPU Busy < 50–80%) → Check Host Timeline, CPU %, Clocks/Power, and TP P2P
 │       ├─ High CPU % or visible inter-kernel timeline gaps
 │       │   └─ HOST-BOUND → Remove blocking syncs, reuse command lists, async requests, check Python/GIL
 │       ├─ Multi-GPU TP2/TP4 with rank skew or slow collectives
 │       │   └─ MULTI-RANK / P2P-BOUND → Verify all-pairs P2P, time 16–128 KiB reductions, shard duplicated ops
 │       └─ Low clocks or wattage hitting board/package cap (especially on B390 iGPU)
 │           └─ POWER / THERMAL THROTTLING → Check package/board TDP, cooling, DVFS/turbo, CPU+GPU contention
```

---

## 7. Proven Xe2 Kernel Optimization Patterns

Combining oneDNN's GPU GEMM design with our measured B70 kernel wins (TensorFold `#3585–#3603`, `#6425–#6433`; Tessera `#1623–#1624`):

1. **Three-level GEMM tiling**: Global tile (work-group → Xe2-core) → Sub-group tile (SLM-staged, e.g., `32×64` for sparse/small-`m` MoE or wider for dense prefill) → Register tile (`8×16` native XMX DPAS in GRF).
2. **Load-time tile repacking for 64-byte coalescing**: Pack quantized weights so a 16-lane Xe2 sub-group reads contiguous 64-byte cache lines across both `R=1` decode and wide prefill.
3. **SLM bank-conflict avoidance & query-blocked reuse**: Use swizzled or padded SLM layouts to stay below 5% bank conflicts, and share SLM-loaded KV/weight blocks across query blocks while preserving exact FP32 accumulation order.
4. **Zero-spill register hygiene & active-subgroup masking**: When sparse routing leaves most groups with tiny `m`, shrink tiles from `[64×64]` to `[32×64]` and mask inactive sub-groups instead of letting IGC spill GRFs to scratch.
5. **Exactness-preserving reductions**: Never alter FP32 reduction order or mixed-precision accumulation to chase speed when upstream parity requires bit-identical greedy tokens (`#pragma OPENCL FP_CONTRACT OFF`, deterministic left-to-right K and rank reduction).

---

## Sources & Attribution

- Conceptual structure for Roofline, VTune GPU Hotspots, bottleneck diagnosis trees, SPIR-V/Level Zero pipelines, and Xe2-to-CUDA mapping adapted from Jonathan Ding, [*Intel iGPU Inference Deep Dive: Xe2 Architecture, oneDNN & OpenVINO*](https://jonathanding.github.io/llm-learning/en/paths/intel-igpu-inference/) and [*Xe2 GPU Architecture*](https://jonathanding.github.io/llm-learning/en/articles/xe2-gpu-architecture/) ([`jonathanding/llm-learning`](https://github.com/jonathanding/llm-learning)).
- Hardware specifications reconciled against Intel's [oneAPI GPU Optimization Guide (Xe2 Architecture, XMX/XVE, GRF & SLM)](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-0/intel-xe2-gpu-architecture.html), [Intel Arc Pro B70 / B65 / B60 product specifications](../skills/intel-arc-inference/references/hardware.md), and this lab's measured [TensorFold](tensorfold-b70.md) and [Tessera](benchmarks.md) receipts.
