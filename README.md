# Intel Arc Pro Inference Lab

Practical Linux LLM inference on Intel Arc Pro B70 (Battlemage / Xe2): get one card serving, check that output stays correct, then measure whether two or four cards buy you speed, capacity, or neither.

Maintained by [Byron Miller (@supernovae)](https://github.com/supernovae). This is an independent community lab, not an Intel, TensorFold, or Tessera project or support channel.

## Start here

- [Intel Arc inference skill](skills/intel-arc-inference/SKILL.md) for B390, B60, B65 and B70. Use `$intel-arc-inference` with an agent that has loaded the skill.
- [TensorFold B70 results and ongoing work](docs/tensorfold-b70.md) covers released support, the review queue and reproducible fork experiments.
- [First run](docs/quickstart.md): identify the device, build or install a pinned engine, and smoke-test a local endpoint.
- [Benchmark recipes and results](docs/benchmarks.md): what was measured, what you can compare, and what to report.
- [Upstream contributions and issues](docs/upstream.md): Level Zero, native Xe2 kernels, tensor parallelism, and open questions.
- Training instead? See the [Intel Arc Training Lab](https://github.com/supernovae/intel-arc-training-lab), [Kybern Model Lab](https://github.com/supernovae/model-lab), and [Kybern Workshop](https://github.com/supernovae/kybern-workshop).

## Results worth reproducing

| Workload | Published measurement | Start from |
| --- | --- | --- |
| TensorFold, Qwen3.8-27B, plain decode | 34.0 → 56.3 → 76.0 tokens/s at TP=1/2/4 | [Four-B70 measurement and qualification proposal](https://github.com/ashhart/TensorFold/issues/3583) |
| TensorFold, Qwen4 FP8 + external DFlash2, TP4 | At a retained 16K prompt, 227.1 solo, 324.2 four-request aggregate and 334.4 four-way overlap tok/s | [Shared decode receipt](https://github.com/ashhart/TensorFold/issues/6386#issuecomment-7430902876) |
| TensorFold, Qwen4 TFQ Ultra + embedded MTP, TP4 | Standard 256-token solo code went from 32.3 to 55.9 tok/s. Four-request chat fell from 80.3 to 72.4 aggregate tok/s. | [Native MTP experiment](https://github.com/ashhart/TensorFold/issues/6488#issuecomment-7439132044) |
| Tessera, Qwen3.6-27B, int4_g32, TP=4 | 57.71 tokens/s short context; 55.03 tokens/s at 4K | [Native Xe2 kernel hardware proof](https://github.com/kindlingai/tessera/pull/1623) |
| Tessera, four-rank BF16 peer all-reduce, 5,120 floats | 35.02 µs/sum on the tested Butterfly configuration | [Level Zero IPC collective hardware proof](https://github.com/kindlingai/tessera/pull/1624) |

These are author-reported results tied to the source configurations, not independently reproduced claims, cross-engine rankings, or promised rates on another workstation. The tested cards have 32 GB each; a four-card machine has 128 GB of physical device memory, not one transparent 128 GB allocation. Long-context state and tensor-parallel placement still matter.

## Why both engines?

TensorFold shows how direct Level Zero collectives, model sharding, and drafting work together. Tessera provides a second execution path with its own runtime, kernel lowering, and collective design. Keeping both makes it easier to find whether a bottleneck is in a particular model, GPU kernel, engine, or workstation topology.

The most useful contributions are reproductions on a second topology, negative results with a known-good comparison, and upstream links with enough context to rerun them. See [how to contribute](CONTRIBUTING.md) and [hardware collaboration](COLLABORATION.md).

Machine-readable results live in [benchmarks/](benchmarks/). Run `python3 tools/receipt.py csv` to export them for analysis.
