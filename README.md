# Substrate Outpost

[Watch a simulated tool call](BFCL.md) from the first predicted token of its name to the next prediction after its result. The BFCL v3 pilot uses native Prime Agent sessions, local INTELLECT-4 inference and Outpost’s own CUDA recorder.

**Full capture is the default.** Standard launches take the instrumented binary via profile `daemon` or `OUTPOST_DAEMON` and verify the pinned digest. The BFCL profile keeps its own pinned binary and single slot. Full capture writes all predicted tokens' expert vectors, vocabulary logits and stage statistics to private worker storage. Retain a filesystem checkpoint before stopping. Standard workers use 512 GiB of scratch disk by default. See [capture settings](https://github.com/HarleyCoops/Substrate-Outpost/blob/main/OBSERVATIONS.md#full-capture-on-the-worker) for the three-volume and explicit routes-only options.

**Native live observer** · This branch adds the [main worker’s live measurements](https://github.com/HarleyCoops/Substrate-Outpost/blob/main/OBSERVATIONS.md) to native agent, MCP and benchmark jobs. Use the [main CUDA build and qualification probe](https://github.com/HarleyCoops/Substrate-Outpost/tree/main/cuda). For the updated daemon use F32 KV, 8,192 context per slot and four slots with batch and microbatch 512. Set `OUTPOST_ENGINE_SHA256` to its digest on the launcher and clients. Historical binaries support completed routes only. Use `./outpost watch --layer 42` alongside `./outpost gsm8k --count 3` on a new worker. This branch does not modify existing deployments.

**A persistent workstation for INTELLECT-4 on rented hardware.**

Outpost runs the complete quantized model, [Prime Agent](https://github.com/PrimeIntellect-ai/prime-agent/releases/tag/v0.10.10) and a working directory on the same cluster. The controller rents compute, transfers files and retrieves results. It never calls a hosted inference API.

[Substrate](https://github.com/HarleyCoops/Substrate) is the underlying inference research. Outpost is the deployment and session layer. The current profile uses one 96 GB RTX PRO 6000 Blackwell GPU. That is the tested configuration, not a claim of support for arbitrary clusters.

[![The controller sends named requests through the Prime gateway. Prime Agent calls the resident INTELLECT-4 model and works with session files inside the sandbox.](docs/architecture.png)][architecture]

[Open in Mermaid Ink][architecture] · [Diagram source](docs/architecture.mmd)

The runtime checks the 67,893,579,968-byte IQ1_S/IQ2_XXS/Q8_0 GGUF against its SHA-256 and all 34,223 slice fingerprints from a SUBI4ST manifest. It checks that CUDA reports all 44 layers offloaded, including output, and measures the increase in VRAM usage. [Hardware and dependencies](SETUP.md)

## Can we trace a tool call all the way to its test result?

In the [first seven MBPP validation tasks](MBPP.md), INTELLECT-4 wrote Python that passed all 21 assertions on its first submissions. We matched all 20 tool calls and results to expert routing and recorded 87,548 forward positions. This pilot covers the recording path. Measuring self-repair requires failures.

## What did the agent actually produce?

On December 31, 2026, we asked the native Prime Agent harness to make a Math-To-Manim film on one RTX PRO 6000 Blackwell. **The agent produced no new video.** After 63 minutes and 48 seconds, it reached the generation limit. The artifacts directory was empty. All 19 MP4s in the workspace came from the downloaded repository.

One example shows why provenance matters. The copy of *The Mix That Cannot Kill a Pole* matched the [November 22 MP4](https://github.com/HarleyCoops/Math-To-Manim/blob/166d03348a9da0dca3479ab18cdc4c8885f59554/docs/showcase/assets/pole-survives-the-mix.mp4) byte for byte. Its [production notes](https://github.com/HarleyCoops/Math-To-Manim/blob/166d03348a9da0dca3479ab18cdc4c8885f59554/docs/showcase/pole-survives-the-mix/README.md#L82-L89) credit a Claude Fable 5.2 operator session and the Mythos harness. INTELLECT-4 inspected the existing work.

| Evidence | What we observed |
| --- | --- |
| Model | 54 generations, including three recovery passes |
| Tool calls | 47 attempts. The harness flagged three unavailable tool names. Two other calls returned Python tracebacks despite reporting success. |
| Dataset | 241 event records in the private Hugging Face dataset, grouped into 48 Verifiers v1 traces in Prime Traces |
| Routing | Disabled on that worker. The run supplies a behavioral baseline only. |
| Outcome | The old harness accepted a nonempty placeholder. No film passed an artifact check. No reward was assigned. |

## From tool calls to expert routes

New Outpost launches enable the CUDA route recorder before the first request. Every newly forwarded position contributes a 288-byte packet containing six expert IDs at each of 43 layers. That is **258 selections per position**. The recorder links the positions that predicted a tool call to its execution result and the generation that received the feedback. Cached positions point back to the original generation. The daemon flushes at the end of each generation.

| Where to look | What you can inspect |
| --- | --- |
| Private controller archive | The actual prompt and response, tool arguments and outputs, token sequence, expert IDs and available router scores |
| Private Hugging Face dataset | Pseudonymous events, outcome links, generation IDs and binary routing packets |
| Personal Prime Traces workspace | Redacted call timeline and errors, plus the same packet bytes and Hugging Face revision in the `info.outpost` field of a Verifiers v1 trace |

The [packet inspector](RECORDING.md#prime-traces) checks the packet checksum and reads a layer at a specific position. We tested the JSONL round trip locally with **824,310 selections** from separate Blackwell qualification files. We also verified packet samples from the live MBPP run on both services. Expert selections tell us which experts ran. Testing whether an expert changed the answer requires a controlled intervention.

### How this could become an RL environment

The next step is to identify a reproducible task, freeze the starting files and advertised tool definitions, and define a test for success before collecting new attempts. For a file-producing task, check the new file independently and compare it with the initial workspace. A tool returning successfully is only one observation. Keep held-out tasks separate from examples used to design the grader.

A [Verifiers taskset](https://github.com/PrimeIntellect-ai/verifiers/blob/main/docs/tasksets.md) can package those inputs and checks for the [Environments Hub](https://docs.primeintellect.ai/tutorials-environments/create). Keep the private observations in [Prime Traces](https://docs.primeintellect.ai/traces/uploading). The current records have training disabled and supply no reward. Review them before using them to develop training examples.

**One GPU covers the Outpost inference experiment.** The model, agent and tools share the rented host. A separate controller collects and publishes evidence. [Model Factory](https://docs.primeintellect.ai/model-factory/overview) provides the training and evaluation services. Its [starter RL configuration](https://docs.primeintellect.ai/hosted-training/getting-started) allocates a trainer GPU and an inference GPU. We have not trained this quantized 284B model on one card.

## Connect to a running Outpost

From a Linux checkout with [Prime installed and authenticated](SETUP.md#connect-from-a-second-computer), run the following commands. Use the personal account that owns the sandbox.

```bash
./outpost-live status
./outpost-live ask lab "Use python_repl once to run print(17 * 23). Report only the result."
./outpost-live ask lab "Save the previous number to artifacts/result.txt using python_repl."
./outpost-live fetch lab artifacts/result.txt
```

The live test returned `391`, carried it into the next request and downloaded a file containing the same three digits. Look for the downloaded path in `local`. The [worked examples](EXAMPLES.md) cover tool verification, passing local text over stdin, research prompts and restoring a checkpoint.

`outpost-live` finds one running personal Outpost. It cannot rent or stop a GPU. Use `./outpost` on the original controller to [start or stop a lease](#operator-quick-start).

## What persists?

| State | Within the lease | After deletion |
| --- | --- | --- |
| Weights | Loaded once, shared across requests | Source volumes stay read-only |
| Conversation | Prime Agent reopens the saved session with `--resume` | Restorable from a downloaded checkpoint |
| Files | Per-session workspace with `repo/` and `artifacts/` | Included in checkpoints, or fetch individually |
| Python variables, KV cache | Not preserved across CLI processes | Not saved |

Each `ask` starts a new Prime Agent CLI process against a persistent loopback model server. By default four slots each have a 49,152-token context. The batcher can reuse a matching cached prefix. Prime Agent may compact older history.

## Live interpretability and recovery

[Prime Traces support](RECORDING.md#prime-traces) links each observation to the private Hugging Face revision. Outpost preserves selected expert IDs in a Verifiers v1 JSONL extension so the same packet can be inspected from either service. Enable it once with `"prime_traces": true` in the controller profile.

[Expert tracing starts with inference](RECORDING.md#live-interpretability). Every forwarded position records six expert IDs at each of 43 layers. Inspect a failed call by ID to see which routes predicted each token of its arguments and what the model saw next. Short requests can also record router selection scores when the daemon supplies them. The daemon flushes at the end of each generation.

Every paid launch starts a collector on the controller. It saves visible responses, tool calls, results, retries and failures while the agent works. Set `trace_repo` once to sync private **live** events, the **routing** index and binary route packets to Hugging Face. Use `./outpost status` to check the last upload. Outpost saves recovery archives during the lease and attempts a final checkpoint for each session before GPU release. [Configuration, privacy and restore instructions](RECORDING.md)

## Operator quick start

To launch a new worker, [set up the private runtime and credentials](SETUP.md). New rentals request unrestricted outbound network access. Existing sandboxes retain their Prime network policies. See the [security boundaries](SECURITY.md) before launching.

```bash
./outpost start                    # package + capacity check only
./outpost start --rent-five-hours  # PAID: one 300-minute spot lease; keep this terminal open
```

In a second terminal on the same computer, wait for `ready`, then use the same name to continue a conversation.

```bash
./outpost status
./outpost ask lab "Use python_repl once: print(open('artifacts/result.txt','w').write('orbit-42')). Then say saved."
./outpost ask lab "Read artifacts/result.txt in python_repl and report its contents."
./outpost fetch lab artifacts/result.txt
./outpost sync lab
./outpost stop
```

For a pinned public repository, run `./outpost clone lab OWNER/REPO FULL_HEAD_SHA`. The controller clones the public HEAD without credentials and imports a tracked-file snapshot into the sandbox. This is **not** a live Git remote inside the sandbox. A mismatch, link, unsafe path or existing `repo/` fails closed. Git metadata, submodules and Git LFS downloads are not transferred. Use `./outpost restore NEW_NAME /absolute/path/to/checkpoint.tgz` to restore a trusted checkpoint into a new workspace on an active lease.

`ask`, `clone` and `restore` download a checksum-verified checkpoint on success. Files land under the private controller state directory, not in this checkout. Keep the printed paths. `ask NAME -` takes a plain prompt on stdin. Filenames and prompts may be private; never put secrets in a session.

## Scope of this build

This branch runs the native Prime Agent harness. Its Python kernel can access the worker filesystem, processes and network. Check the tools actually advertised by the provider. A shell helper in Python may be available even when there is no separate shell tool. Installed libraries and renderers depend on the worker image.

The `verified` field on a new `ask` receipt checks for a normal stop, a successful process exit and a nonempty answer other than the placeholder. Verify generated artifacts separately.

A controller failure or spot eviction can interrupt work. This is one lease, not an auto-renewing service. A five-hour wall clock includes provisioning and startup. The supervisor requests deletion on exit; the provider timeout is a second safeguard. There is no automatic paid retry.

## Development

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -B -m unittest discover -v
```

Normal tests never rent hardware. The opt-in CLI integration test needs a matching offline runtime and a private recorded action. It runs the real kernel in a loopback-only namespace and verifies a new CLI process recovers the prior turn. It is a session transport test, not a model benchmark. No weights, daemon, agent binaries, private mounts or conversation traces are distributed here.

[architecture]: https://mermaid.ink/img/pako:eNptVMtu2zAQ_BWCuaSAhfghPyAEAVwnKQoojV-pC1Q9rMSVTJgiXVJOYiT5rt77ZaVEWbGD8iBRy5nZWXKpF5oohjSgnudFMlEy5VkQSUKKNeYYkBgMNp_fQXOIBZoKQUiqZHELORf7gEQ05DFqKLiSZAHSRNSBBJc4UULpEnPWGw06Q3ZYQ5ZhCDGKz5BsMq12klWotBoH1FbzHPR-ic_Fu1DH7w37PQdJhXpK1qCL2hfjkGnIp8AYl1lAul0X1yA3iy0kVdD3I1kV3bBJOHe4yXlEJ7Y2rYRAfRnriyu1K7bKFMdzT_BHjOgnxzG72ObcrsmX6cPPiE41f4QCiX3nSAxIFqtn8vcPmS9_kOn8ngza7XZEfzlyOWY26b1TJk9Kb-rEc_y9Qxuyz917tnKMz6s0Vn6coXTWbjWatd0wlaAxJ-g7i17sYlPo0tbk4XpcEb5-W96E4c1k6fkn8FUpvi_W9jDnN9Owwi6sZnm6KbctcIKekUvPu3q1GRwkoq9kfOT0sBwqtY3tUZfrd_9ZXyolSAJCmBKxqptEsvpYDjBXdWYLeYJ9iZw5QCLAmGtM7YTbHSmNiuAMfWRp2rKVqw0GVQdCr5VUnXTW6XdZv_uB7ra_prtebOh9f-iPoKF3ex1_-IHOZYoaZYK1AuunPsaNQns0ZIPRQaE98MFvHynYMp3949i4NWutal_H8bv3ZHUbFnuBZQ8e3HfTYQpNbvBjlmDj3t0hSVs0R50DZzR4odVVt3-E8urTt7d_QJJL2g?type=png&bgColor=ffffff&width=1640
