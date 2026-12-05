# Come run something on Arc

Have a B70 in a different slot layout? A B60 that fits a smaller model? An engine that gives up halfway through a prompt? I’d love to hear about it. A single run and the command you used are enough to start a conversation. [Share a run](https://github.com/supernovae/intel-arc-inference-lab/issues/new?template=measurement.yml) · [Talk through an engine port with Byron](https://x.com/byron_miller)

## Help someone else repeat your run

- Tell us which cards you used, how many, their memory, and how they connect. Include the OS, kernel, driver, compute runtime, engine commit, model revision and quant. If you set a power limit, include it.
- Paste the command and say what you expected. For a slowdown, the same prompt on the last fast build makes a great comparison. For a crash, share the shortest excerpt that shows the error. Remove private prompts, hostnames and credentials.
- For a timing, include prompt and output lengths, whether the prompt was cached, warmups, repetitions and how many requests ran together. Say when you started and stopped the clock. For a kernel change, check the generated tokens against your baseline.
- If you already have an upstream issue or PR, link it. Keep model weights with their publisher. For a security report, use the affected project’s private reporting channel.

## Add a result to the catalog

Copy a similar JSON file from [benchmarks/](benchmarks/). Give the filename and `id` the same stem. Link the public evidence and describe the workload, units and anything that affected the run.

| Use this evidence type | When |
| --- | --- |
| `local-measurement` | You’re sharing a new run with public evidence. |
| `independent-reproduction` | You repeated someone else’s comparison. |
| `source-backed` | You’re adding a measurement from an existing public report. |

Run these checks before opening your pull request. The CSV command also lets you see how your result will appear alongside the others.

```sh
python3 tools/receipt.py check
python3 tools/receipt.py csv
python3 -m unittest discover -s tools -p 'test_*.py'
```
