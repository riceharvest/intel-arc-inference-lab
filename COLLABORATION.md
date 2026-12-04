# Hardware validation collaboration

This independent lab publishes concrete evidence for prefill/decode, quantization, PCIe scaling, and kernel correctness. A useful
collaboration is one a maintainer can reproduce: a specified environment,
sanitized output, and clear caveats, with upstream links and fixes tracked here.

## Proposed D270 comparison

The [Intel GPU D270 product page](https://www.intel.com/content/www/us/en/products/details/discrete-gpus/data-center-gpu/d-series.html)
describes an inference-optimized data-center GPU. This lab has not measured a
D270, and B70 results are not predictions of D270 timing or compatibility.

A short evaluation window with a documented, supported driver/runtime image
would let us first establish one-device correctness and reproducibility, then
repeat compatible B70 workloads on the data-center stack. Publish the versions
used, matched evidence, unsupported routes, and any actionable regression
reports. If a workload is unavailable on D270, report it separately; do not
substitute a different workload into a speed comparison.

If you maintain a relevant project or can provide hardware access, use the
repository's issue form for a public reproducibility thread. Please do not post
credentials or nonpublic hardware information. Upstream affiliations or hardware
access will be disclosed when applicable.
