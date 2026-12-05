#!/usr/bin/env python3
"""Compute critical-rank memory and optional compute roofline floors per step."""
import argparse
import json
import math


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return number


def estimate(ranks, tokens_per_step, flops_per_step=None, peak_tflops=None):
    milliseconds = [1000 * (traffic / bandwidth) for traffic, bandwidth in ranks]
    slowest = max(milliseconds)
    critical = milliseconds.index(slowest)
    result = {
        "rank_memory_ms": milliseconds,
        "critical_rank_zero_based": critical,
        "memory_ms_per_step": slowest,
    }
    if tokens_per_step is not None:
        result["useful_tokens_per_step"] = tokens_per_step
        result["memory_only_output_tokens_per_s"] = tokens_per_step * 1000 / slowest
    if flops_per_step is not None and peak_tflops is not None:
        crit_traffic_gb, crit_bw_gbs = ranks[critical]
        ai = flops_per_step / crit_traffic_gb
        ridge_point = (peak_tflops * 1000) / crit_bw_gbs
        compute_ms = flops_per_step / peak_tflops
        roofline_ms = max(slowest, compute_ms)
        if compute_ms > slowest:
            bound = "compute"
        elif compute_ms < slowest:
            bound = "memory"
        else:
            bound = "balanced"
        result.update({
            "flops_gflops_per_step": flops_per_step,
            "peak_tflops": peak_tflops,
            "arithmetic_intensity_flop_per_byte": ai,
            "ridge_point_flop_per_byte": ridge_point,
            "compute_ms_per_step": compute_ms,
            "roofline_ms_per_step": roofline_ms,
            "bound": bound,
        })
        if tokens_per_step is not None:
            result["roofline_output_tokens_per_s"] = tokens_per_step * 1000 / roofline_ms
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", action="append", nargs=2, metavar=("GB_PER_STEP", "GB_PER_S"),
                        type=positive, required=True, help="repeat for each rank, using decimal GB")
    parser.add_argument("--tokens-per-step", type=positive,
                        help="mean useful output tokens across all requests in one measured step")
    parser.add_argument("--flops-per-step", type=positive,
                        help="critical-rank FLOPs per step in decimal GFLOPs (requires --peak-tflops)")
    parser.add_argument("--peak-tflops", type=positive,
                        help="XMX or XVE compute ceiling in decimal TFLOP/s (requires --flops-per-step)")
    args = parser.parse_args()
    if (args.flops_per_step is None) != (args.peak_tflops is None):
        parser.error("--flops-per-step and --peak-tflops must be supplied together")
    print(json.dumps(
        estimate(args.rank, args.tokens_per_step, args.flops_per_step, args.peak_tflops),
        indent=2, allow_nan=False,
    ))


if __name__ == "__main__":
    main()
