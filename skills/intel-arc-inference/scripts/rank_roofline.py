#!/usr/bin/env python3
"""Compute the critical-rank memory time for an explicit per-step traffic model."""
import argparse
import json
import math


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return number


def estimate(ranks, tokens_per_step):
    milliseconds = [1000 * (traffic / bandwidth) for traffic, bandwidth in ranks]
    slowest = max(milliseconds)
    result = {
        "rank_memory_ms": milliseconds,
        "critical_rank_zero_based": milliseconds.index(slowest),
        "memory_ms_per_step": slowest,
    }
    if tokens_per_step is not None:
        result["useful_tokens_per_step"] = tokens_per_step
        result["memory_only_output_tokens_per_s"] = tokens_per_step * 1000 / slowest
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", action="append", nargs=2, metavar=("GB_PER_STEP", "GB_PER_S"),
                        type=positive, required=True, help="repeat for each rank, using decimal GB")
    parser.add_argument("--tokens-per-step", type=positive,
                        help="mean useful output tokens across all requests in one measured step")
    args = parser.parse_args()
    print(json.dumps(estimate(args.rank, args.tokens_per_step), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
