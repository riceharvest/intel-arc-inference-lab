# Intel Arc Pro Inference Lab

[![Benchmark checks](https://github.com/supernovae/intel-arc-inference-lab/actions/workflows/receipts.yml/badge.svg)](https://github.com/supernovae/intel-arc-inference-lab/actions/workflows/receipts.yml) [![Byron Miller on X](https://img.shields.io/badge/%40byron__miller-111111?logo=x&logoColor=white)](https://x.com/byron_miller)

## Qwen4-35B-A3B FP8 + DFlash2 on four B70s

I’m Byron. I’ve got four 32 GB Arc Pro B70s in one Linux workstation. On my TensorFold fork, the GPUs can draft for different requests at the same time. Here’s how fast they ran Qwen4 with FP8 weights, a BF16 DFlash2 drafter and a 16,384-token synthetic prompt already in cache.

| Four B70s working together (TP=4) | Output tokens/s |
| --- | ---: |
| One request | **227.1** |
| Four requests combined, over the full decode window | **324.2** |
| Same four requests, counting only the time all four were decoding | 334.4 |

I ran six rounds at each request count, generating 256 greedy tokens per reply. All 30 replies matched plain Qwen4 token for token. Qwen4 accepted about 98% of the drafter’s guesses on this prompt. [Build, commands and raw timings](https://github.com/supernovae/TensorFold/tree/728175a3ababc0e08c69ebfbc5dcf4dd6b4c14f6/docs/receipts/qwen4-b70-prefill) · [TP2 vs. TP4 and cold prefill](docs/tensorfold-b70.md#fp8-decode-and-cold-prefill)

**Where the code lives.** TensorFold has merged the FP8 target and shared decode. The DFlash2 runtime used above is on my fork. I’ve asked whether the runtime can go up for code review while RadixArk clarifies the drafter’s license. [FP8 support](https://github.com/ashhart/TensorFold/pull/6424) · [DFlash2 fork](https://github.com/supernovae/TensorFold/pull/1) · [Upstream discussion](https://github.com/ashhart/TensorFold/issues/6376#issuecomment-7439570858)

Want help getting this running in your inference engine? Tell me which model and cards you’re working with. I’d love to try it together. [Reach me on X](https://x.com/byron_miller) or [open a GitHub issue](https://github.com/supernovae/intel-arc-inference-lab/issues/new).

## Around the lab

<a href="https://github.com/ashhart/TensorFold"><img src="https://opengraph.githubassets.com/2ba3afa2ef296071a8fae2a471336eda1c29b94bf1de1a6d47ca86e1a4c5e74c/ashhart/TensorFold" alt="TensorFold on GitHub" width="310"></a>
<a href="https://github.com/kindlingai/tessera"><img src="https://opengraph.githubassets.com/5262f872366c7e7ebf13dce2c3bd48ab2565493fd7bfc76b1c78678c6b0deff6/kindlingai/tessera" alt="Kindling AI’s Tessera on GitHub" width="310"></a>

- **TensorFold.** I’m also working on all five TFQ packs. On Ultra, the model’s own prediction head took solo code generation from 32.3 to 55.9 tok/s. Four-way chat got slower with it enabled. That’s the case I want to crack next. [TFQ results](docs/tensorfold-b70.md#native-tfq-drafting)
- **Tessera.** New Xe2 kernels ran Qwen3.6-27B in `int4_g32` at 55.03 tok/s with a 4K prompt on four B70s. The one-card and four-card runs produced exactly the same greedy output. [Kernel PR and hardware tests](https://github.com/kindlingai/tessera/pull/1623)
- **vLLM and other engines.** I’m working on vLLM on Intel XPU. If you already serve a model with vLLM on B70, I’d love to compare setups. Over in Kybern Model Lab, we fixed a crash on variable-length prompts in the PyTorch XPU attention path. [vLLM’s Intel XPU setup](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/#intel-xpu) · [Kybern inference fix](https://github.com/supernovae/model-lab/pull/820)

## Bring your Arc

One card is plenty to join in. I’d love a second set of eyes on the 16K run, especially from someone with a different PCIe layout. A slower run is interesting too. Tell us what you ran and what surprised you. [Share a measurement](https://github.com/supernovae/intel-arc-inference-lab/issues/new?template=measurement.yml) · [How to contribute](CONTRIBUTING.md) · [Hardware collaborations](COLLABORATION.md)

- **First time on Arc?** [Serve your first local request](docs/quickstart.md) or [use the inference skill for B390, B60, B65 and B70](skills/intel-arc-inference/SKILL.md).
- **Here for the numbers?** [Browse the benchmarks](docs/benchmarks.md), [download the data](benchmarks/), or [follow the upstream patches](docs/upstream.md).
- **Training on Arc too?** Visit the [Intel Arc Training Lab](https://github.com/supernovae/intel-arc-training-lab), [Kybern Model Lab](https://github.com/supernovae/model-lab), and [Kybern Workshop](https://github.com/supernovae/kybern-workshop).
