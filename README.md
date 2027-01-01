# Substrate Outpost

**Deploy an open-weight agent on one GPU. Follow a tool call from the model’s expert selections to the file it produced and the test it passed or failed.**

Outpost is the agent deployment platform for [Substrate](https://github.com/HarleyCoops/Substrate). Its self-contained runtime puts the quantized **INTELLECT-4 284B**, [Prime Agent](https://github.com/PrimeIntellect-ai/prime-agent/releases/tag/v0.10.10) and its tools on a single rented GPU. We ran four concurrent chats on a **96 GB RTX PRO 6000 Blackwell** and traced BFCL sessions one at a time on an **80 GB H100**. The harness calls a local CUDA service, so inference stays on that machine even when a tool uses the network. A separate controller saves tool events and routing packets. Keep a private checkpoint of the worker to inspect its full numerical archive after release.

**[Deploy an Outpost](#operator-quick-start)** · **[Build the CUDA daemon](cuda/)** · **[Read a tool trace](#from-tool-calls-to-expert-routes)** · [Which model files Outpost loads](SETUP.md#model-files)

[Watch a BFCL tool decision](https://github.com/HarleyCoops/Substrate-Outpost/blob/native-live/BFCL.md) with the native Prime Agent harness and Outpost’s CUDA traces.

## How Outpost and Substrate fit together

| What to compare | [Substrate](https://github.com/HarleyCoops/Substrate) | Outpost |
| --- | --- | --- |
| What you can inspect | The calculation inside a selected expert | The actions an agent took while solving a task |
| Tested hardware | Raspberry Pi 5, 16 GB RAM and NVMe | One RTX PRO 6000 Blackwell (96 GB) or one H100 (80 GB) |
| Weight layout | A page-aligned SUBI4ST store for on-demand reads | The corresponding quantized GGUF loaded on the GPU |
| Example | [Follow an ARM64 dot product](https://github.com/HarleyCoops/Substrate#inside-expert-140) | [Match tool calls to tests](#can-we-trace-a-tool-call-all-the-way-to-its-test-result) |

[**Open expert 140 in JSON Crack**](https://jsoncrack.com/editor?json=https://raw.githubusercontent.com/HarleyCoops/Substrate/main/kit/expert-140.json) · [Graph data](https://github.com/HarleyCoops/Substrate/blob/main/kit/expert-140.json) · [GPU graph hooks](cuda/patch_llama_gpu.py)

The map follows a recorded Pi routing decision into the [handwritten assembly](https://github.com/HarleyCoops/Substrate/blob/d7404936387b4a117105084a2ae115309c1236fc/08-intellect4-pi5/engine/kernels_iq.S#L80-L118). Two `sdot` instructions accumulate 32 products and `addv` sums the four lanes. On Blackwell, [CUDA kernels](cuda/README.md) perform the model calculations. Outpost records which experts ran and links those selections to tool calls. The route packets alone cannot tell us what happened inside every expert.

**Full capture is the default.** Watch a tool call with `./outpost watch --layer 42` while `./outpost gsm8k --count 5` runs in a second terminal. Outpost links the call to its result, token log probabilities, router scores and mixture weights. For each prediction it also keeps the six routed experts’ and shared expert’s gate, up, SwiGLU, down and weighted vectors at all 43 layers. [What gets recorded and how to keep it](OBSERVATIONS.md#full-capture-on-the-worker)

**Why the calibration matters here.** The GPU and Pi use the same quantized weights. To tell which compression errors would matter most, we required input statistics for the gate, up and down matrices of every routed expert. The first six passes missed 14. Cree dictionary Q&A filled four gaps, a Dakota lexicon filled one and a nine-day-old Math-To-Manim script about hypergraph edge coloring filled one more. A mixed corpus covered the last eight. [See the 11,008-expert audit](https://github.com/HarleyCoops/Substrate/blob/main/INTELLECT4-NOTES.md#which-experts-did-the-probes-reach).

**Beyond Prime Agent and INTELLECT-4.** We want to let users choose the harness and the model independently. Adapters for Hermes, Pi, OMP or Codex would need to preserve session IDs, tool calls, results and their links to model generations. Another mixture-of-experts model would need a compatible inference backend, a description of its routing rules and a reference run to verify the trace. These ports are future work.

[Run evidence](#what-did-the-agent-actually-produce) · [Reproduce the Wow! signal experiment](cuda/#repeat-the-comparison) · [Chat over SSH](#chat-over-ssh) · [Connect from a controller](#connect-to-a-running-outpost) · [Examples](EXAMPLES.md) · [Release notes](CHANGELOG.md)

## Can we trace a tool call all the way to its test result?

In the [first seven MBPP validation tasks](https://github.com/HarleyCoops/Substrate-Outpost/blob/0b5307c10cf6ab063006f0f3f018275ac30248e5/MBPP.md), INTELLECT-4 wrote Python that passed all 21 assertions on its first submissions. We matched all 20 tool calls and results to expert routing and recorded 87,548 forward positions. This pilot covers the recording path. Measuring self-repair requires failures.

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
| Private controller archive | Prompt and response, tool arguments and results, tokens and routing packets |
| Private worker archive | Raw and transformed router scores, mixture weights, token log probabilities, full vocabulary logits, expert activations, FFN output and residual vectors |
| Private Hugging Face dataset | Pseudonymous events, outcome links, generation IDs and binary routing packets |
| Personal Prime Traces workspace | Redacted call timeline and errors, plus the same packet bytes and Hugging Face revision in the `info.outpost` field of a Verifiers v1 trace |

The [packet inspector](RECORDING.md#prime-traces) checks the packet checksum and reads a layer at a specific position. We tested the JSONL round trip locally with **824,310 selections** from separate Blackwell qualification files. We also verified packet samples from the live MBPP run on both services. Expert selections tell us which experts ran. Testing whether an expert changed the answer requires a controlled intervention.

### How this could become an RL environment

The next step is to identify a reproducible task, freeze the starting files and advertised tool definitions, and define a test for success before collecting new attempts. For a file-producing task, check the new file independently and compare it with the initial workspace. A tool returning successfully is only one observation. Keep held-out tasks separate from examples used to design the grader.

A [Verifiers taskset](https://github.com/PrimeIntellect-ai/verifiers/blob/main/docs/tasksets.md) can package those inputs and checks for the [Environments Hub](https://docs.primeintellect.ai/tutorials-environments/create). Keep the private observations in [Prime Traces](https://docs.primeintellect.ai/traces/uploading). The current records have training disabled and supply no reward. Review them before using them to develop training examples.

**One GPU covers the Outpost inference experiment.** The model, agent and tools share the rented host. A separate controller collects and publishes evidence. [Model Factory](https://docs.primeintellect.ai/model-factory/overview) provides the training and evaluation services. Its [starter RL configuration](https://docs.primeintellect.ai/hosted-training/getting-started) allocates a trainer GPU and an inference GPU. We have not trained this quantized 284B model on one card.

## Earlier Math-To-Manim experiments

What does a viewer need to understand before an animation can explain a difficult idea? We gave [Math-To-Manim](https://github.com/HarleyCoops/Math-To-Manim) two film briefs and ran its Mythos pipeline in two independent Prime Intellect sandboxes. Each had its own copy of INTELLECT-4, Prime Agent 0.10.10 and a single RTX PRO 6000 Blackwell.

**Run progress on 30 December 2026 at 22:25 UTC**

| Film brief | Teaching goal | Latest verified output |
| --- | --- | --- |
| *The Tower of Twos* | Show in 3D why the slope of $e^x$ equals its height at every point. | Wrote the teaching plan (`01_intent.json`) and began mapping prerequisites. |
| *Where the Poles May Live* | Explain why allowing extra poles at two disjoint sets of points leaves no extra pole allowed by both rules. | Wrote a map of **22 concepts and 34 links** (`02_knowledge_map.json`) and advanced to curriculum planning. |

The second map connects a puzzle about two locked doors to a question about where a function can blow up. Each entry records why the concept matters and suggests a way to visualize it. That gives a teacher something concrete to review [before Mythos writes the curriculum and shot list](https://github.com/HarleyCoops/Math-To-Manim/blob/main/src/mythos/stages.py). Both films were still in planning at this check.

Each experimental worker reported **four 49,152-token slots** and 93,085 MiB of GPU memory in use. Both verified the same 34,223 weight slices, used the [historical CUDA executable](cuda/#what-came-from-the-deployment) and offloaded all 44 layers including output. The [public launcher defaults](batches.py) remain four 8,192-token slots per GPU.

## The model got the date wrong

We gave the model a sentence to finish.

> The Wow! signal was first detected on

Both the deployed executable and our public build continued it the same way.

> August **19**, 1977, by Ohio State University

[Radio astronomer Jerry Ehman’s account](https://bigear.org/odisplays/ohscol/ohscol.htm) gives the date as **August 15, 1977**. That four-day error gives us a specific prediction to investigate.

The third generated token was `511`, which decodes to `19`. At the step that predicted it, the final mixture-of-experts layer selected **164, 186, 252, 42, 184 and 62** out of 256 experts. We can read those six numbers directly from [position 10, layer 42 in the trace](cuda/#read-the-protocol). Across all 20 positions in this run, the two executables agreed on every one of the 5,160 recorded expert IDs.

That tells us which experts participated. To learn whether one helped push the prediction toward “19” over “15”, the next experiment is to change one computation, replay the same prefix and measure how the two token scores move.

**Try it yourself.** The [source release](cuda/) includes the original graph patch, a complete reconstructed C++ daemon, the pinned Blackwell build and [reference output](cuda/reference.txt). The original C++ file was empty in both archives. We compared the two executables with 12 layers on the GPU and the remaining weights memory-mapped on the host. The full-GPU workstation below ran the historical executable. Ordinary chat now records expert routes by default.

## One model, four working sessions

Outpost runs the quantized **284.33B-parameter INTELLECT-4**, [Prime Agent](https://github.com/PrimeIntellect-ai/prime-agent/releases/tag/v0.10.10) and each session’s files on the same rented machine. The [CUDA build](cuda/) targets the GPU in the rental, SM120 for the RTX PRO 6000 Blackwell or SM90 for the H100. The controller sends requests and retrieves results through Prime’s private gateway. No hosted inference API is involved.

In one test, four chats each asked Python to multiply a different pair of numbers. The model called the tool, read its result and returned the correct answer with the right session label in all four chats. The two batches of four took about 28 seconds from CLI launch. [How batching works](#concurrent-sessions)

[![The controller sends named requests through the Prime gateway. Prime Agent calls the resident INTELLECT-4 model and works with session files inside the sandbox.](docs/architecture.png)][architecture]

[Open in Mermaid Ink][architecture] · [Diagram source](docs/architecture.mmd)

### How a 284B model fits on one GPU

[Substrate](https://github.com/HarleyCoops/Substrate) stores quantized weights in the SUBI4ST format for demand-driven inference on a Raspberry Pi. Outpost loads the corresponding **67,893,579,968-byte IQ1_S/IQ2_XXS/Q8_0 GGUF** on either GPU. The controller reads the SUBI4ST manifest. The GPU worker checks the GGUF’s SHA-256 and compares all 34,223 slices against that manifest before inference.

The manifest contains **11,008 routed experts**, 256 at each of 43 layers. All of them use the same two weight formats across three matrices. Each matrix holds 8,388,608 weights in 32,768 quantization blocks.

| Routed projection | GGML type | Bytes per 256 weights | Bytes per matrix |
| --- | --- | ---: | ---: |
| Gate | `IQ1_S` | 50 | 1,638,400 |
| Up | `IQ1_S` | 50 | 1,638,400 |
| Down | `IQ2_XXS` | 66 | 2,162,688 |

`IQ1_S` packs 256 weights into 50 bytes, or **1.5625 bits per weight** including scaling data. An 11-bit index picks a pattern of eight values from a [table of 2,048 patterns](https://github.com/ggml-org/llama.cpp/blob/165d8a2fefaffe02335ca2c98a225c6b1158b04a/ggml/src/ggml-common.h#L1115-L1124). The [Pi kernel](https://github.com/HarleyCoops/Substrate/blob/main/08-intellect4-pi5/engine/kernels_iq.S#L35-L116) looks up the patterns, computes dot products with quantized input activations and applies the scale and shift. The down projection uses `IQ2_XXS` at **2.0625 bits per weight**.

One routed expert takes 5,439,488 bytes. The routed matrices total 59.88 GB. Shared tensors and GGUF metadata add 8.02 GB, bringing the file to **63.23 GiB**. Leave additional VRAM for the KV cache and compute buffers. The [GGML block layouts](https://github.com/ggml-org/llama.cpp/blob/165d8a2fefaffe02335ca2c98a225c6b1158b04a/ggml/src/ggml-common.h#L384-L429) include the scale and packed indices in those sizes.

A token uses six routed experts per layer, plus one shared expert whose projections use `Q8_0`. That gives 258 routed selections per token. On the Pi, [the router](https://github.com/HarleyCoops/Substrate/blob/main/08-intellect4-pi5/engine/router.S#L489-L531) reads the type of each matrix and [the ARM64 dispatcher](https://github.com/HarleyCoops/Substrate/blob/main/08-intellect4-pi5/engine/kernels_iq.S#L245-L332) selects its dot-product kernel. Outpost runs the same quantized weights through CUDA kernels.

The GPU worker loads one file: `intellect-4-i4-iq1s-q8.gguf`, 67,893,579,968 bytes, SHA-256 `7a2330e2df0c3d98a6315be7813d11bcd793e8f86d75f5a8c78824b2c3989ff6`. Put that file at `final/intellect-4-i4-iq1s-q8.gguf` on the private weights volume. The controller reads the matching [SUBI4ST store](https://huggingface.co/HarleyCooper/INTELLECT-4-Substrate-Store) for the 34,223-slice manifest. The [BF16 GGUF archive](https://huggingface.co/HarleyCooper/INTELLECT-4-BF16-GGUF) is the 568.84 GB calibration source. The worker rejects it, and it also rejects the Pi store as a substitute for the quantized GGUF. [Model file checks](SETUP.md#model-files).

The original Blackwell worker and the H100 pilot each reported 64,206.70 MiB of CUDA model buffers and 44/44 layers offloaded, counting the 43 model layers plus the output layer. The H100 also reported 536.56 MiB of host model buffers. With one slot and a 24,576-token context, the H100 used 71,313 of 81,559 MiB of VRAM at startup. These figures describe this configuration. More slots or a longer context can increase memory use.

[Hardware and dependencies](SETUP.md) · [Inspect the placement checks](engine.py)

[Collect agent trajectories](TRAJECTORIES.md) to study tool calls and failures across sessions. These records hold conversations and actions. The [CUDA trace](cuda/) records expert choices inside the model. The built-in recorder links the two by tool call ID and generation.

## Chat over SSH

In the **GPU sandbox shell**, run this from any directory.

```bash
outpost chat
```

At `ssh>`, type a message and press Enter. Use `/paste` for multiple lines and finish with `/end` on a line by itself. Use `/status` to check the worker and `/exit` to return to the shell. Run `outpost chat` again to resume, or `outpost chat research` to open a different session.

Chat sends each prompt through the worker's existing Prime Agent queue. The deployed worker controls which tools the agent can use. Chat shows the final answer and tool counts. If SSH drops during a request, reopen the same session to receive the pending answer. Ctrl-C detaches and leaves submitted work running.

The [automatic recorder](RECORDING.md) includes SSH sessions. [Reviewed training exports](TRAJECTORIES.md) use a separate workflow. See [installation and backup](EXAMPLES.md#chat-inside-an-existing-sandbox) for older workers and the YOLO deployment.

## Connect to a running Outpost

From a Linux checkout with [Prime installed and authenticated](SETUP.md#connect-from-a-second-computer), run the following commands. Use the personal account that owns the sandbox.

```bash
./outpost-live status
./outpost-live ask lab "Use python_repl once to run print(17 * 23). Report only the result."
./outpost-live ask lab "Save the previous number to artifacts/result.txt using python_repl."
./outpost-live fetch lab artifacts/result.txt
```

The live test returned `391`, carried it into the next request and downloaded a file containing the same three digits. Look for the downloaded path in `local`. The [worked examples](EXAMPLES.md) cover tool verification, passing local text over stdin, research prompts and restoring a checkpoint.

`outpost-live` selects one running personal worker by default. The default name is `substrate-outpost`. Use `./outpost-live --worker NAME status` for another lease, including `substrate-outpost-yolo`. It cannot rent or stop a GPU. Use `./outpost` on the original controller to [start or stop a lease](#operator-quick-start).

## What persists?

| State | Within the lease | After deletion |
| --- | --- | --- |
| Weights | Loaded once, shared across requests | Source volumes stay read-only |
| Conversation | Prime Agent reopens the saved session with `--resume` | Restorable from a downloaded checkpoint |
| Files | Per-session workspace with `repo/` and `artifacts/` | Included in checkpoints, or fetch individually |
| Python variables, KV cache | Not preserved across CLI processes | Not saved |

The GPU worker stays up and dispatches independent sessions concurrently. Each chat turn starts a fresh official CLI process and reopens the named conversation. Disconnecting the chat client leaves submitted work on the host. The default Outpost worker allocates 8,192 tokens per session. When a previous turn is too large, the harness keeps the question and final reply if they fit. Full tool events remain on disk. Each request can make up to eight direct Python calls and sixteen total action attempts. No public socket or ingress URL is needed.

## Chat on the rented machine

When the worker is ready, run this from a shell on the GPU host.

```bash
cd /workspace/outpost
./chat lab
```

Use one message per line. Enter `/exit` to disconnect. Run the same command again to resume. For access through the private gateway, use `./outpost chat lab` from this checkout. Both interfaces address the same session. Use `./outpost sync lab` for an immediate checkpoint in addition to automatic recovery. The lease supervisor still needs to stay running.

### Concurrent sessions

Use distinct session names in separate terminals. Four host threads can run Prime Agent and tool work concurrently. The scheduler serializes operations within a named session, including writes and checkpoints. A single GPU process owns one copy of the weights and four sequence slots.

```bash
./outpost chat research
./outpost chat drafts
```

Each generation step waits up to 120 ms for other ready prompts. Full capture serializes concurrent sequences because this daemon has one raw-vector window per request. Other modes can batch sequences with `generate_concurrent`. A batch finishes as a group. A long generation can still delay a short one, and a single chat has no guaranteed speedup. `./outpost status` shows `slots`, `active`, `queued`, `batches` and `largest_batch`. Concurrent responses carry a common `batch_id` and `batch_ms` with distinct `seq_id` values. The elapsed time applies to the full batch.

On 30 December 2026, four simultaneous arithmetic chats on one RTX PRO 6000 Blackwell each called the Prime Agent Python kernel once. Two batches of four sequences completed in about 28 seconds total from CLI launch. All four responses returned their own label and the correct product. GPU memory at model load was 69,719 MiB for four slots and 67,135 MiB for one. These measurements describe one run. We did not benchmark the same workload sequentially.

### Git and MCP

An operator can enable the WorkspaceAlberta profile for the active lease. From the management checkout, run

```bash
./outpost network workspacealberta
./outpost chat alberta --tools workspacealberta
```

The equivalent command inside the sandbox is `./chat alberta --tools workspacealberta`. For example, ask “Clone WorkspaceAlberta, connect to its MCP server and choose three tests. Report the evidence and any failures.” The model chooses the actions. On the rented machine, Prime Agent's kernel performs a shallow clone, exposes the tracked files in `repo/`, and uses its MCP client for live discovery, schema lookup and calls. Each step goes back to INTELLECT-4. Rejected calls return an error to the model without executing. The session records executed calls and results. Inspect `actions` in an `ask` response for per-call outcomes. A verified transcript can still contain rejected attempts or an inaccurate answer.

The profile permits the configured public repository and reviewed anonymous read-only operations listed in [outpost_tools.py](outpost_tools.py). A server adding a new tool does not grant access. Keep private data out of these sessions. Run `./outpost network off` after use to block new outbound connections for the entire lease. Omit `--tools` for ordinary workspace chat.

## Live interpretability and recovery

[Prime Traces support](RECORDING.md#prime-traces) links each observation to the private Hugging Face revision. Outpost preserves selected expert IDs in a Verifiers v1 JSONL extension so the same packet can be inspected from either service. Enable it once with `"prime_traces": true` in the controller profile.

[Expert tracing starts with inference](RECORDING.md#live-interpretability). The private numerical archive uses the worker disk by default. Preserve a private filesystem checkpoint before releasing the worker, or use dedicated observation volumes. The event collector synchronizes compact tool and routing records independently. A zero in the legacy `score_positions` field counts separate score files. See `observation-status.json` for full capture coverage.

Every paid launch starts a collector on the controller. It saves visible responses, tool calls, results, retries and failures while the agent works. Set `trace_repo` once to sync private **live** events, the **routing** index and binary route packets to Hugging Face. Use `./outpost status` to check the last upload. Outpost saves recovery archives during the lease and attempts a final checkpoint for each session before GPU release. [Configuration, privacy and restore instructions](RECORDING.md)

## Operator quick start

To launch a new worker, [set up the private runtime and credentials](SETUP.md). Check the network policy for your selected worker and tool profile. See the [security boundaries](SECURITY.md) before launching.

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

The official CLI executes approved `python_repl` operations: bounded integer arithmetic, small text reads, directory listings and literal text writes. The policy accepts one expression or the documented directory-listing form. It does not enable shell commands, package installation, arbitrary Python, direct Git pushes, or video rendering. A generated `.py` file is a candidate artifact, not evidence that a scene rendered. Use isolated review and validation before executing returned code. See [security boundaries](SECURITY.md).

A controller failure or spot eviction can interrupt work. This is one lease, not an auto-renewing service. A five-hour wall clock includes provisioning and startup. The supervisor requests deletion on exit; the provider timeout is a second safeguard. There is no automatic paid retry.

## Development

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -B -m unittest discover -v
```

Normal tests never rent hardware. The opt-in CLI integration test needs a matching offline runtime and a private recorded action. It runs the real kernel in a loopback-only namespace and verifies a new CLI process recovers the prior turn. It is a session transport test, not a model benchmark. The [daemon source and build](cuda/) are public. Supply your own weights and runtime binaries. Keep private mounts and conversation traces out of Git.

[architecture]: https://mermaid.ink/img/pako:eNptVMtu2zAQ_BWCuaSAhfghPyAEAVwnKQoojV-pC1Q9rMSVTJgiXVJOYiT5rt77ZaVEWbGD8iBRy5nZWXKpF5oohjSgnudFMlEy5VkQSUKKNeYYkBgMNp_fQXOIBZoKQUiqZHELORf7gEQ05DFqKLiSZAHSRNSBBJc4UULpEnPWGw06Q3ZYQ5ZhCDGKz5BsMq12klWotBoH1FbzHPR-ic_Fu1DH7w37PQdJhXpK1qCL2hfjkGnIp8AYl1lAul0X1yA3iy0kVdD3I1kV3bBJOHe4yXlEJ7Y2rYRAfRnriyu1K7bKFMdzT_BHjOgnxzG72ObcrsmX6cPPiE41f4QCiX3nSAxIFqtn8vcPmS9_kOn8ngza7XZEfzlyOWY26b1TJk9Kb-rEc_y9Qxuyz917tnKMz6s0Vn6coXTWbjWatd0wlaAxJ-g7i17sYlPo0tbk4XpcEb5-W96E4c1k6fkn8FUpvi_W9jDnN9Owwi6sZnm6KbctcIKekUvPu3q1GRwkoq9kfOT0sBwqtY3tUZfrd_9ZXyolSAJCmBKxqptEsvpYDjBXdWYLeYJ9iZw5QCLAmGtM7YTbHSmNiuAMfWRp2rKVqw0GVQdCr5VUnXTW6XdZv_uB7ra_prtebOh9f-iPoKF3ex1_-IHOZYoaZYK1AuunPsaNQns0ZIPRQaE98MFvHynYMp3949i4NWutal_H8bv3ZHUbFnuBZQ8e3HfTYQpNbvBjlmDj3t0hSVs0R50DZzR4odVVt3-E8urTt7d_QJJL2g?type=png&bgColor=ffffff&width=1640
