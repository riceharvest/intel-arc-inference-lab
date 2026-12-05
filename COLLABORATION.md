# Let’s put your hardware to work

I have four Arc Pro B70s on PCIe. If you maintain an inference engine and want to try a kernel, a quant or a drafter on those cards, get in touch. A model revision, a command and an example of the output you expect give us somewhere to start. [Byron on X](https://x.com/byron_miller) · [Start a GitHub thread](https://github.com/supernovae/intel-arc-inference-lab/issues/new)

A second machine can answer questions mine can’t. I’d especially like to see how the Qwen4 run changes with a different PCIe layout, or how a model that fits on a single B60 or B65 behaves under concurrent requests. [Qwen4 timings and commands](docs/tensorfold-b70.md#fp8-decode-and-cold-prefill) · [Share a measurement](https://github.com/supernovae/intel-arc-inference-lab/issues/new?template=measurement.yml)

## Have access to an Intel D270?

I’d like to try the same workloads on Intel’s D270 data-center GPU. I haven’t run one yet. A short test window with a supported driver image would be enough to start with one card, check the output, then time any workloads the two machines can run in common. [Intel’s D-series product page](https://www.intel.com/content/www/us/en/products/details/discrete-gpus/data-center-gpu/d-series.html)

I’ll publish the versions, commands, results and who provided the hardware. Please keep access details and credentials out of public issues.
