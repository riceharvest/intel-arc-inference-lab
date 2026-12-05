#!/usr/bin/env python3
"""Estimate Intel Xe2 (Battlemage) per-Xe-core thread occupancy and limiting resources.

Defaults reflect verified Xe2-core geometry (8 native SIMD16 XVEs, 8 hardware thread
slots per XVE = 64 sub-groups/Xe2-core, 64 KB GRF per XVE with 64-byte registers in
128-reg Small or 256-reg Large mode, and up to 128 KB SLM per Xe2-core).
"""
import argparse
import json
import math


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def non_negative_float(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a finite non-negative number")
    return number


def estimate_occupancy(
    wg_size,
    subgroup_size=16,
    grf_mode=128,
    slm_kb=0.0,
    xves_per_xecore=8,
    threads_per_xve=8,
    grf_kb_per_xve=64,
    max_slm_kb=128.0,
    max_wg_per_xecore=16,
):
    subgroups_per_wg = math.ceil(wg_size / subgroup_size)
    grf_regs_per_xve = (grf_kb_per_xve * 1024) // 64
    grf_threads_per_xve = min(threads_per_xve, grf_regs_per_xve // grf_mode)

    max_hw_subgroups = xves_per_xecore * threads_per_xve
    grf_capped_subgroups = xves_per_xecore * grf_threads_per_xve

    wg_by_hw_threads = max_hw_subgroups // subgroups_per_wg
    wg_by_grf = grf_capped_subgroups // subgroups_per_wg
    wg_by_slm = int(max_slm_kb // slm_kb) if slm_kb > 0 else None

    wg_limits = {
        "thread_slots": wg_by_hw_threads,
        "grf_mode": wg_by_grf,
        "workgroup_barriers": max_wg_per_xecore,
    }
    if wg_by_slm is not None:
        wg_limits["slm"] = wg_by_slm

    active_wgs = min(wg_limits.values())
    active_subgroups = active_wgs * subgroups_per_wg
    active_threads_per_xve = active_subgroups / xves_per_xecore
    occupancy_pct = round(100.0 * active_subgroups / max_hw_subgroups, 2)

    limiting_factors = []
    if slm_kb > max_slm_kb:
        limiting_factors.append("slm_exceeds_xecore_limit")
    if subgroups_per_wg > grf_capped_subgroups:
        limiting_factors.append("workgroup_exceeds_thread_budget")
    if not limiting_factors:
        if wg_by_slm is not None and active_wgs == wg_by_slm and wg_by_slm < wg_by_hw_threads:
            limiting_factors.append("slm")
        if grf_threads_per_xve < threads_per_xve and active_wgs == wg_by_grf:
            limiting_factors.append("grf_mode")
        if active_wgs == max_wg_per_xecore and max_wg_per_xecore < wg_by_hw_threads:
            limiting_factors.append("workgroup_barriers")
        if active_subgroups < grf_capped_subgroups and not limiting_factors:
            limiting_factors.append("workgroup_granularity")
        if not limiting_factors:
            limiting_factors.append("thread_slots")

    warnings = []
    if wg_size % subgroup_size != 0:
        warnings.append(
            f"wg_size ({wg_size}) is not a multiple of subgroup_size ({subgroup_size}); "
            "tail sub-group leaves SIMD lanes idle"
        )
    if active_wgs == 0:
        warnings.append("kernel configuration cannot fit on one Xe2-core")
    elif occupancy_pct < 50.0:
        warnings.append("occupancy below 50%; verify whether Large GRF mode or SLM/WG can be reduced")

    return {
        "architecture_assumptions": {
            "xves_per_xecore": xves_per_xecore,
            "threads_per_xve": threads_per_xve,
            "max_subgroups_per_xecore": max_hw_subgroups,
            "grf_kb_per_xve": grf_kb_per_xve,
            "max_slm_kb_per_xecore": max_slm_kb,
            "max_wg_per_xecore": max_wg_per_xecore,
        },
        "inputs": {
            "wg_size": wg_size,
            "subgroup_size": subgroup_size,
            "grf_mode_regs_per_thread": grf_mode,
            "slm_kb_per_wg": slm_kb,
        },
        "subgroups_per_wg": subgroups_per_wg,
        "wg_limits_per_xecore": wg_limits,
        "active_wgs_per_xecore": active_wgs,
        "active_subgroups_per_xecore": active_subgroups,
        "active_threads_per_xve": active_threads_per_xve,
        "occupancy_pct": occupancy_pct,
        "limiting_factors": limiting_factors,
        "warnings": warnings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wg-size", type=positive_int, default=256,
                        help="work-items per work-group (default: 256)")
    parser.add_argument("--subgroup-size", type=int, choices=(16, 32), default=16,
                        help="Xe2 SIMD subgroup width: 16 (native) or 32 (default: 16)")
    parser.add_argument("--grf-mode", type=int, choices=(128, 256), default=128,
                        help="64-byte GRF registers per hardware thread: 128 (Small) or 256 (Large)")
    parser.add_argument("--slm-kb", type=non_negative_float, default=0.0,
                        help="SLM allocated per work-group in KiB (default: 0)")
    parser.add_argument("--max-slm-kb", type=non_negative_float, default=128.0,
                        help="available SLM per Xe2-core in KiB (default: 128)")
    parser.add_argument("--xves-per-xecore", type=positive_int, default=8)
    parser.add_argument("--threads-per-xve", type=positive_int, default=8)
    parser.add_argument("--max-wg-per-xecore", type=positive_int, default=16)
    args = parser.parse_args()
    result = estimate_occupancy(
        wg_size=args.wg_size,
        subgroup_size=args.subgroup_size,
        grf_mode=args.grf_mode,
        slm_kb=args.slm_kb,
        xves_per_xecore=args.xves_per_xecore,
        threads_per_xve=args.threads_per_xve,
        max_slm_kb=args.max_slm_kb,
        max_wg_per_xecore=args.max_wg_per_xecore,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
