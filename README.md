# Substrate Outpost

**Can an agent learn from a mistake it already knows how to correct?**

Outpost runs the complete quantized **INTELLECT-4 284B** model, [Prime Agent](https://github.com/PrimeIntellect-ai/prime-agent/releases/tag/v0.10.10) and its tools on one rented GPU host. The harness calls a local CUDA service. A separate controller links each tool call to the predictions that produced it, the result the agent received and what it tried next.

**Preserve the computation before you know what you need to learn from it.** The result may arrive long after the model predicted the decisive token. Outpost saves the activations while the agent works so we can return to that decision once we know the outcome. Our goal is to train on those experiences and test whether a correction survives a new session.

[**Deploy an Outpost**](#operator-quick-start) · [GSM8K pilot](#five-right-answers-two-rejected-calls) · [ARC-AGI-1 pilot](experiments/arc1/) · [Run BFCL](#reproduce-the-bfcl-pilot) · [Watch inference](#live-numerical-observation) · [Hardware](#hardware-requirements) · [Keep your traces](#recording-and-persistence) · [Examples](EXAMPLES.md)

## Five right answers, two rejected calls

On January 1, 2027, we ran the first five [GSM8K test questions](gsm8k.py) on one **RTX PRO 6000 Blackwell, 96 GB**. Each question started a fresh Prime Agent session. The controller kept the answer key and graded the final number independently.

**All five answers were correct.** On question 3 the agent tried to run three Python statements in a single call. The harness required one expression and rejected the request before execution. The agent split the work into three calls and finished correctly. On question 5 it made the same mistake and recovered again. A final score alone would hide both recoveries.

| What the pilot recorded | Result |
| --- | ---: |
| Proposals rejected by the harness | 2 |
| Executed Python calls linked to results | 9 / 9 |
| Generations with complete numerical records | 16 / 16 |
| Newly computed positions, including prompt processing | 31,938 |
| Predictions with full vocabulary logits and expert vectors from all 43 layers | 2,529 |
| Private numerical archive | 186.99 GB |

### The first token that changed

On question 3, both versions of the Python argument began with `print(80000 * 150 // 100`. The first difference came at the closing parenthesis. We computed the probabilities of both alternatives from the saved vocabulary logits at that position.

| Next token | Rejected attempt | First accepted retry |
| --- | ---: | ---: |
| Closing parenthesis followed by a newline, `)\n` | 70.22% | 0.17% |
| Closing parenthesis alone, `)` | 23.74% | 95.24% |

Layer 42 selected **expert 141** in both cases. Using its saved gate and up projections from the rejected attempt, we applied the [alternative sigmoid](docs/papers/sigmoid-shape-and-expert-allocation/Sigmoid%20Shape%20and%20Expert%20Allocation.pdf) after clamping. The change in the 2,048-channel SwiGLU vector measured **4.23% of its original norm** before the down projection. The two changes were nearly perpendicular. The cosine similarity between the sigmoid change and the change observed on retry was −0.097.

That calculation used saved vectors. The running model stayed unchanged. The retry had additional feedback, so we still need a [controlled test](#test-a-correction-before-the-agent-sees-the-error) to learn whether changing the gate would change the call. These five questions test recording and recovery. They cannot establish benchmark accuracy or learning across sessions.

**Try the same questions** on a [running worker](#operator-quick-start) with `./outpost gsm8k --offset 0 --count 5`. The [runner](gsm8k.py) verifies the test split and writes private grades after each question. Allow for [storage and checkpoint costs](OBSERVATIONS.md#full-capture-on-the-worker). Output length and retries affect the archive size.

**Can the next session avoid the rejection?** Our [paired experiment](experiments/carryover/) gives four questions to eight fresh sessions. For each question we compare the standard prompt with one that includes the tool rule from the previous failure. We count a skipped tool separately from an accepted first call and grade the final answers in both conditions.

## BFCL v3 pilot: what happens when a tool call fails?

The simulated filesystem returned six errors. Four came from `cd`. In three of those cases, INTELLECT-4 immediately retried `cd` with different arguments. In the other, it used `find`. Outpost recorded which experts ran when the model chose each action and how the next prediction changed after feedback.

[![Six failed calls and the next successful calls after feedback: three cd to cd, one cd to find, one diff to cd and one cat to cat.](docs/bfcl-followups.svg)](docs/bfcl-followups.svg)

On **January 1, 2027**, we ran the first five scenarios from the [Berkeley Function Calling Leaderboard, v3 Multi-Turn Base](https://github.com/HarleyCoops/Substrate-Outpost/blob/85454ff103555f699a4b2077083f1d4c9a9b4592/BFCL.md) on one **NVIDIA H100 80 GB**. Prime Agent opened a separate session for each scenario. The model chose the tools and arguments. The simulator executed the calls and returned the results. The model never saw reference answers or future requests.

| Pilot measurement | Result |
| --- | ---: |
| Scenarios completed | 5 / 5 |
| User turns completed | 18 / 18 |
| Model generations | 82 |
| Sampled tokens | 6,942 |
| Tool calls | 65 |
| Simulator successes / errors | 59 / 6 |
| Calls linked to feedback | 65 / 65 |
| Newly computed positions | 24,172 |
| Routed expert selections | 6,236,376 |
| Numerical archive | 273.42 GB |
| Skipped recording batches | 0 |

**In all six cases, the next call in the same turn succeeded.** Four were retries of the same tool with new arguments. Two used a different tool. A successful call does not establish that the agent solved the task. We have not verified the final simulator states against the BFCL grader, so we report no benchmark score.

## Live numerical observation

For the BFCL comparison we chose two points in each call’s history. We located the prediction of the first token of the tool name and the first prediction after the result entered the conversation. The archive also preserves the predictions in between, including the arguments.

[![Prime Agent sends the conversation to INTELLECT-4. The simulator returns a result or error to the agent. The CUDA recorder saves layer measurements at new positions and raw vectors and logits for predictions.](docs/observation-loop.svg)](docs/observation-loop.svg)

**Full capture is the default.** Each new position records six routed experts per layer across 43 layers. For each sampled prediction, the recorder saves the gate, up, SwiGLU, down and weighted outputs for those six experts and the shared expert. It also saves the residual stream, token log probability and all 129,280 vocabulary logits. Cached prefixes point back to the original computation. [Capture modes and storage costs](OBSERVATIONS.md#full-capture-on-the-worker)

On a running `main` worker, use `./outpost watch --layer 42` in one terminal and send a chat request in another. The live display samples a rolling window. Use the [private archive](#recording-and-persistence) to inspect a complete generation.

### Did failed calls take different routes?

We compared the sets of six experts selected at those two points, one layer at a time. We excluded the three hash-routed layers. The **40 learned layers** give 240 memberships per call. An expert counts as retained only if the same layer selected it at both points, regardless of rank.

[![Each mark represents one tool call. Mean overlap was 14.22% for 59 successes and 14.03% for six errors. The error observations fall within the range for successes.](docs/bfcl-overlap.svg)](docs/bfcl-overlap.svg)

| Simulator result | Calls | Memberships retained | Mean overlap |
| --- | ---: | ---: | ---: |
| Success | 59 | 2,013 / 14,160 | 14.22% |
| Error | 6 | 202 / 1,440 | 14.03% |

All **2,600 layer comparisons** changed by at least one expert. That happened after successes as well as errors. The two groups had similar mean overlap, and all six errors fell within the range of the successes.

The inputs at the two points differ. Some calls also shared a response: 65 calls mapped to 64 distinct post-feedback predictions. With only six errors, this comparison cannot tell us which experts caused a failure or whether feedback alone changed the routing. [Aggregate counts](docs/bfcl-overlap.csv) · [Measurement code](https://github.com/HarleyCoops/Substrate-Outpost/blob/85454ff103555f699a4b2077083f1d4c9a9b4592/bfcl_observe.py#L214-L229)

## Failure Is All You Need

**Can we prevent the first mistake without changing what the model already gets right?** A failed `cd` followed by a successful `cd` gives us two decisions from the same model. The weights stayed fixed. The second time, the agent had seen the error.

Our [Failure Is All You Need](https://github.com/HarleyCoops/FailureIsAllYouNeed) research asks whether a small, reversible edit can change the first decision. The [conditional editing experiments in Substrate](https://github.com/HarleyCoops/Substrate/tree/main/11-conditional-weight-editing) show why we also need to test where an edit fires. An edit can repair the target and still activate on unrelated inputs.

| Question | Status for the BFCL pilot |
| --- | --- |
| Can the complete model use tools while we record routes and activations? | Demonstrated on one H100. |
| Can we connect an error, the feedback and the next action? | Demonstrated for all six errors. |
| Which computation, if any, caused the first mistake? | Open. The trace identifies candidates, not causes. |
| Can a targeted edit prevent the error? | Proposed: replay the original prefix with and without the edit. |
| Does the edit transfer without regressions? | Proposed: grade held-out tasks and retest previously correct controls. |

## How Outpost and Substrate fit together

| What to compare | [Substrate](https://github.com/HarleyCoops/Substrate) | Outpost |
| --- | --- | --- |
| What you can inspect | The calculation inside a selected expert | How a prediction led to a tool call, feedback and another prediction |
| Tested hardware | Raspberry Pi 5, 16 GB RAM and NVMe | One RTX PRO 6000 Blackwell (96 GB) or one H100 (80 GB) |
| Weight layout | A page-aligned SUBI4ST store for on-demand reads | The corresponding quantized GGUF loaded on the GPU |
| Example | [Follow an ARM64 dot product](https://github.com/HarleyCoops/Substrate#inside-expert-140) | [Follow a tool error](#bfcl-v3-pilot-what-happens-when-a-tool-call-fails) |

[**Open expert 140 in JSON Crack**](https://jsoncrack.com/editor?json=https://raw.githubusercontent.com/HarleyCoops/Substrate/main/kit/expert-140.json) · [Graph data](https://github.com/HarleyCoops/Substrate/blob/main/kit/expert-140.json) · [GPU graph hooks](cuda/patch_llama_gpu.py)

The map follows a recorded Pi routing decision into the [handwritten assembly](https://github.com/HarleyCoops/Substrate/blob/d7404936387b4a117105084a2ae115309c1236fc/08-intellect4-pi5/engine/kernels_iq.S#L80-L118). Two `sdot` instructions accumulate 32 products and `addv` sums the four lanes. On Blackwell and H100, [CUDA kernels](cuda/README.md) perform the model calculations. Outpost records which experts ran and links those selections to tool calls. The route packets alone cannot tell us what happened inside every expert.

**Why the calibration matters here.** The GPU and Pi use the same quantized weights. To tell which compression errors would matter most, we required input statistics for the gate, up and down matrices of every routed expert. The first six passes missed 14. Cree dictionary Q&A filled four gaps, a Dakota lexicon filled one and a nine-day-old Math-To-Manim script about hypergraph edge coloring filled one more. A mixed corpus covered the last eight. [See the 11,008-expert audit](https://github.com/HarleyCoops/Substrate/blob/main/INTELLECT4-NOTES.md#which-experts-did-the-probes-reach).

[![The controller sends named requests through the Prime gateway. Prime Agent calls the resident INTELLECT-4 model and works with session files inside the sandbox.](docs/architecture.png)][architecture]

[Open in Mermaid Ink][architecture] · [Diagram source](docs/architecture.mmd)

## Reproduce the BFCL pilot

**Check the chart without a GPU.** From the root of `main`, use Python 3 to recompute the mean overlap from [the histogram](docs/bfcl-overlap.csv). Each row groups calls with the same number of retained memberships. The file contains no prompts, tool arguments or expert IDs.

```bash
python3 - <<'PY'
import csv
with open('docs/bfcl-overlap.csv', newline='') as source:
    rows = list(csv.DictReader(source))
for group in ('successful_calls', 'failed_calls'):
    calls = sum(int(row[group]) for row in rows)
    kept = sum(int(row[group]) * int(row['retained_memberships_of_240']) for row in rows)
    print(group, calls, f'{kept / (240 * calls):.2%}')
PY
```

**Test the simulator adapter locally.** The BFCL harness lives on `native-live`, not `main`. These commands create a separate checkout of the documented harness and run its tests. They do not rent a worker or run inference.

```bash
git fetch origin native-live
git worktree add --detach ../outpost-bfcl 85454ff103555f699a4b2077083f1d4c9a9b4592
cd ../outpost-bfcl
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -B -m unittest -q test_bfcl
```

**Run a new experiment.** Follow the [pinned pilot guide](https://github.com/HarleyCoops/Substrate-Outpost/blob/85454ff103555f699a4b2077083f1d4c9a9b4592/BFCL.md#reproduce-the-pilot) for the task file, Berkeley simulator, H100 build, private profile and archive process. The pilot used one slot with a 24,576-token context. Keep the controller and archive process running until the final checkpoint is durable. GPU time and checkpoint storage cost money. A new run can produce different actions and counts.

Return to the `main` checkout for the standard deployment instructions below.

## Operator quick start

To launch a new worker, [set up the private runtime and credentials](SETUP.md). Check the network policy for your selected worker and tool profile. See the [security boundaries](SECURITY.md) before launching.

```bash
./outpost start                    # package + capacity check only
./outpost start --rent-five-hours  # PAID: one 300-minute spot lease; keep this terminal open
```

In a second terminal on the same computer, wait for `ready`, then use the same name to continue a conversation. **Before stopping**, [save a private filesystem checkpoint or use dedicated observation volumes](OBSERVATIONS.md#full-capture-on-the-worker) if you need the raw tensors. `sync` alone saves the session, not the numerical archive.

```bash
./outpost status
./outpost ask lab "Use python_repl once: print(open('artifacts/result.txt','w').write('orbit-42')). Then say saved."
./outpost ask lab "Read artifacts/result.txt in python_repl and report its contents."
./outpost fetch lab artifacts/result.txt
./outpost sync lab
./outpost stop   # releases the worker and its ephemeral disk
```

For a pinned public repository, run `./outpost clone lab OWNER/REPO FULL_HEAD_SHA`. The controller clones the public HEAD without credentials and imports a tracked-file snapshot into the sandbox. This is **not** a live Git remote inside the sandbox. A mismatch, link, unsafe path or existing `repo/` fails closed. Git metadata, submodules and Git LFS downloads are not transferred. Use `./outpost restore NEW_NAME /absolute/path/to/checkpoint.tgz` to restore a trusted checkpoint into a new workspace on an active lease.

`ask`, `clone` and `restore` download a checksum-verified checkpoint on success. Files land under the private controller state directory, not in this checkout. Keep the printed paths. `ask NAME -` takes a plain prompt on stdin. Filenames and prompts may be private; never put secrets in a session.

[Chat over SSH](#chat-over-ssh) · [Connect from a controller](#connect-to-a-running-outpost) · [Build the CUDA daemon](cuda/) · [Model files](SETUP.md#model-files) · [Release notes](CHANGELOG.md)

### Scope of this build

The official CLI executes approved `python_repl` operations: bounded integer arithmetic, small text reads, directory listings and literal text writes. The policy accepts one expression or the documented directory-listing form. It does not enable shell commands, package installation, arbitrary Python, direct Git pushes, or video rendering. A generated `.py` file is a candidate artifact, not evidence that a scene rendered. Use isolated review and validation before executing returned code. See [security boundaries](SECURITY.md).

A controller failure or spot eviction can interrupt work. This is one lease, not an auto-renewing service. A five-hour wall clock includes provisioning and startup. The supervisor requests deletion on exit; the provider timeout is a second safeguard. There is no automatic paid retry.

### Connect to a running Outpost

From a Linux checkout with [Prime installed and authenticated](SETUP.md#connect-from-a-second-computer), run the following commands. Use the personal account that owns the sandbox.

```bash
./outpost-live status
./outpost-live ask lab "Use python_repl once to run print(17 * 23). Report only the result."
./outpost-live ask lab "Save the previous number to artifacts/result.txt using python_repl."
./outpost-live fetch lab artifacts/result.txt
```

The live test returned `391`, carried it into the next request and downloaded a file containing the same three digits. Look for the downloaded path in `local`. The [worked examples](EXAMPLES.md) cover tool verification, passing local text over stdin, research prompts and restoring a checkpoint.

`outpost-live` selects one running personal worker by default. The default name is `substrate-outpost`. Use `./outpost-live --worker NAME status` for another lease, including `substrate-outpost-yolo`. It cannot rent or stop a GPU. Use `./outpost` on the original controller to [start or stop a lease](#operator-quick-start).

### Chat over SSH

In the **GPU sandbox shell**, run this from any directory.

```bash
outpost chat
```

At `ssh>`, type a message and press Enter. Use `/paste` for multiple lines and finish with `/end` on a line by itself. Use `/status` to check the worker and `/exit` to return to the shell. Run `outpost chat` again to resume, or `outpost chat research` to open a different session.

Chat sends each prompt through the worker's existing Prime Agent queue. The deployed worker controls which tools the agent can use. Chat shows the final answer and tool counts. If SSH drops during a request, reopen the same session to receive the pending answer. Ctrl-C detaches and leaves submitted work running.

The [automatic recorder](RECORDING.md) includes SSH sessions. [Reviewed training exports](TRAJECTORIES.md) use a separate workflow. See [installation and backup](EXAMPLES.md#chat-inside-an-existing-sandbox) for older workers and the YOLO deployment.

### Chat on the rented machine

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

## Hardware requirements

| Tested configuration | Workload | Context per slot |
| --- | --- | ---: |
| 1 × H100, 80 GB (SM90) | BFCL pilot, one session at a time | 24,576 tokens |
| 1 × RTX PRO 6000 Blackwell, 96 GB (SM120) | Standard worker, four slots | 8,192 tokens by default |

Full numerical capture serializes sequences. The earlier [four-chat timing](#concurrent-sessions) describes a different configuration. Budget disk space separately from VRAM: the H100 pilot produced 273.42 GB of observations in 18 user turns.

[CUDA build instructions](cuda/) · [Model files](SETUP.md#model-files) · [Storage settings](OBSERVATIONS.md#full-capture-on-the-worker)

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

## Recording and persistence

For both pilots we confirmed a durable private filesystem checkpoint before releasing the GPU. **The compact exports omit raw expert vectors and full logits.** For your own runs, save the worker filesystem or use [dedicated observation volumes](OBSERVATIONS.md#dedicated-observation-volumes) before releasing the worker.

**GSM8K.** The controller synchronized 118 events to private Hugging Face and Prime Traces. The worker reported zero skipped batches across the 16 generations. The 186.99 GB figure counts numerical observation files, excluding the model and other checkpoint contents.

**BFCL.** We read back all 161 Prime Traces documents and matched them byte for byte to the controller copies. We verified all 82 routing packets against the local database and the private Hugging Face revision. These checks cover the compact records. We did not restore and reread the entire 273.42 GB checkpoint.

### From tool calls to expert routes

New Outpost launches enable the CUDA route recorder before the first request. Every newly forwarded position contributes a 288-byte packet containing six expert IDs at each of 43 layers. That is **258 selections per position**. The recorder links the positions that predicted a tool call to its execution result and the generation that received the feedback. Cached positions point back to the original generation. The daemon flushes at the end of each generation.

| Where to look | What you can inspect |
| --- | --- |
| Private controller archive | Prompt and response, tool arguments and results, tokens and routing packets |
| Private worker archive | Raw and transformed router scores, mixture weights, token log probabilities, full vocabulary logits, expert activations, FFN output and residual vectors |
| Private Hugging Face dataset | Pseudonymous events, outcome links, generation IDs and binary routing packets |
| Personal Prime Traces workspace | Redacted call timeline and errors, plus embedded routing packets and the Hugging Face revision in the `info.outpost` field of a Verifiers v1 trace |

The [packet inspector](RECORDING.md#prime-traces) checks the packet checksum and reads a layer at a specific position. We tested the JSONL round trip locally with **824,310 selections** from separate Blackwell qualification files. We also verified packet samples from the live MBPP run on both services. Expert selections tell us which experts ran. Testing whether an expert changed the answer requires a controlled intervention.

[Collect agent trajectories](TRAJECTORIES.md) to study tool calls and failures across sessions. These records hold conversations and actions. The [CUDA trace](cuda/) records expert choices inside the model. The built-in recorder links the two by tool call ID and generation.

### What persists?

| State | Within the lease | After deletion |
| --- | --- | --- |
| Weights | Loaded once, shared across requests | Source volumes stay read-only |
| Conversation | Prime Agent reopens the saved session with `--resume` | Restorable from a downloaded checkpoint |
| Files | Per-session workspace with `repo/` and `artifacts/` | Included in checkpoints, or fetch individually |
| Python variables | Scoped to the current CLI process | Not saved |
| GPU KV cache | Reused across matching tool turns within one ask | Start fresh on a new ask or restore |

[The scheduler](batches.py#L36-L92) checks the exact token prefix before continuing a tool turn. The model keeps its private scratch tokens in context. Tools receive the parsed arguments. [The trace](RECORDING.md#kv-reuse-across-tool-calls) links new positions back to their original prefix.

The GPU worker stays up and dispatches independent sessions concurrently. Each chat turn starts a fresh official CLI process and reopens the named conversation. Disconnecting the chat client leaves submitted work on the host. The default Outpost worker allocates 8,192 tokens per session. When a previous turn is too large, the harness keeps the question and final reply if they fit. Full tool events remain on disk. Each request can make up to eight direct Python calls and sixteen total action attempts. No public socket or ingress URL is needed.

### Live interpretability and recovery

[Prime Traces support](RECORDING.md#prime-traces) links each observation to the private Hugging Face revision. Outpost preserves selected expert IDs in a Verifiers v1 JSONL extension so the same packet can be inspected from either service. Enable it once with `"prime_traces": true` in the controller profile.

[Expert tracing starts with inference](RECORDING.md#live-interpretability). The private numerical archive uses the worker disk by default. Preserve a private filesystem checkpoint before releasing the worker, or use dedicated observation volumes. The event collector synchronizes compact tool and routing records independently. A zero in the legacy `score_positions` field counts separate score files. See `observation-status.json` for full capture coverage.

Every paid launch starts a collector on the controller. It saves visible responses, tool calls, results, retries and failures while the agent works. Set `trace_repo` once to sync private **live** events, the **routing** index and binary route packets to Hugging Face. Use `./outpost status` to check the last upload. Outpost saves recovery archives during the lease and attempts a final checkpoint for each session before GPU release. [Configuration, privacy and restore instructions](RECORDING.md)

## Development

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -B -m unittest discover -v
```

Normal tests never rent hardware. The opt-in CLI integration test needs a matching offline runtime and a private recorded action. It runs the real kernel in a loopback-only namespace and verifies a new CLI process recovers the prior turn. It is a session transport test, not a model benchmark. The [daemon source and build](cuda/) are public. Supply your own weights and runtime binaries. Keep private mounts and conversation traces out of Git.

## Earlier experiments

[MBPP: Python tests](#can-we-trace-a-tool-call-all-the-way-to-its-test-result) · [Math-To-Manim: artifact checks](#what-did-the-agent-actually-produce) · [Wow! signal: a wrong date](#the-model-got-the-date-wrong)

### Can we trace a tool call all the way to its test result?

In the [first seven MBPP validation tasks](https://github.com/HarleyCoops/Substrate-Outpost/blob/0b5307c10cf6ab063006f0f3f018275ac30248e5/MBPP.md), INTELLECT-4 wrote Python that passed all 21 assertions on its first submissions. We matched all 20 tool calls and results to expert routing and recorded 87,548 forward positions. Those seven submissions gave us no failed test to study. The [BFCL pilot](#bfcl-v3-pilot-what-happens-when-a-tool-call-fails) later gave us tool errors and retries, a different kind of failure.

### What did the agent actually produce?

On December 31, 2026, we asked the native Prime Agent harness to make a Math-To-Manim film on one RTX PRO 6000 Blackwell. **The agent produced no new video.** After 63 minutes and 48 seconds, it reached the generation limit. The artifacts directory was empty. All 19 MP4s in the workspace came from the downloaded repository.

One example shows why provenance matters. The copy of *The Mix That Cannot Kill a Pole* matched the [November 22 MP4](https://github.com/HarleyCoops/Math-To-Manim/blob/166d03348a9da0dca3479ab18cdc4c8885f59554/docs/showcase/assets/pole-survives-the-mix.mp4) byte for byte. Its [production notes](https://github.com/HarleyCoops/Math-To-Manim/blob/166d03348a9da0dca3479ab18cdc4c8885f59554/docs/showcase/pole-survives-the-mix/README.md#L82-L89) credit a Claude Fable 5.2 operator session and the Mythos harness. INTELLECT-4 inspected the existing work.

| Evidence | What we observed |
| --- | --- |
| Model | 54 generations, including three recovery passes |
| Tool calls | 47 attempts. The harness flagged three unavailable tool names. Two other calls returned Python tracebacks despite reporting success. |
| Dataset | 241 event records in the private Hugging Face dataset, grouped into 48 Verifiers v1 traces in Prime Traces |
| Routing | Disabled on that worker. The run supplies a behavioral baseline only. |
| Outcome | The old harness accepted a nonempty placeholder. No film passed an artifact check. No reward was assigned. |

### Earlier Math-To-Manim experiments

What does a viewer need to understand before an animation can explain a difficult idea? We gave [Math-To-Manim](https://github.com/HarleyCoops/Math-To-Manim) two film briefs and ran its Mythos pipeline in two independent Prime Intellect sandboxes. Each had its own copy of INTELLECT-4, Prime Agent 0.10.10 and a single RTX PRO 6000 Blackwell.

**Run progress on 30 December 2026 at 22:25 UTC**

| Film brief | Teaching goal | Latest verified output |
| --- | --- | --- |
| *The Tower of Twos* | Show in 3D why the slope of $e^x$ equals its height at every point. | Wrote the teaching plan (`01_intent.json`) and began mapping prerequisites. |
| *Where the Poles May Live* | Explain why allowing extra poles at two disjoint sets of points leaves no extra pole allowed by both rules. | Wrote a map of **22 concepts and 34 links** (`02_knowledge_map.json`) and advanced to curriculum planning. |

The second map connects a puzzle about two locked doors to a question about where a function can blow up. Each entry records why the concept matters and suggests a way to visualize it. That gives a teacher something concrete to review [before Mythos writes the curriculum and shot list](https://github.com/HarleyCoops/Math-To-Manim/blob/main/src/mythos/stages.py). Both films were still in planning at this check.

Each experimental worker reported **four 49,152-token slots** and 93,085 MiB of GPU memory in use. Both verified the same 34,223 weight slices, used the [historical CUDA executable](cuda/#what-came-from-the-deployment) and offloaded all 44 layers including output. The [public launcher defaults](batches.py) remain four 8,192-token slots per GPU.

### The model got the date wrong

We gave the model a sentence to finish.

> The Wow! signal was first detected on

Both the deployed executable and our public build continued it the same way.

> August **19**, 1977, by Ohio State University

[Radio astronomer Jerry Ehman’s account](https://bigear.org/odisplays/ohscol/ohscol.htm) gives the date as **August 15, 1977**. That four-day error gives us a specific prediction to investigate.

The third generated token was `511`, which decodes to `19`. At the step that predicted it, the final mixture-of-experts layer selected **164, 186, 252, 42, 184 and 62** out of 256 experts. We can read those six numbers directly from [position 10, layer 42 in the trace](cuda/#read-the-protocol). Across all 20 positions in this run, the two executables agreed on every one of the 5,160 recorded expert IDs.

That tells us which experts participated. To learn whether one helped push the prediction toward “19” over “15”, the next experiment is to change one computation, replay the same prefix and measure how the two token scores move.

**Try it yourself.** The [source release](cuda/) includes the original graph patch, a complete reconstructed C++ daemon, the pinned Blackwell build and [reference output](cuda/reference.txt). The original C++ file was empty in both archives. We compared the two executables with 12 layers on the GPU and the remaining weights memory-mapped on the host. The original full-GPU workstation ran the historical executable. New deployments use the instrumented build by default.

### One model, four working sessions

In one [Blackwell test](#concurrent-sessions), four chats each asked Python to multiply a different pair of numbers. The model called the tool, read its result and returned the correct answer with the right session label in all four chats. The two batches of four took about 28 seconds from CLI launch. [How batching works](#concurrent-sessions)

## Research roadmap

### Test a correction before the agent sees the error

Start with the four same-tool retries in BFCL. Separate simulator and harness errors from model mistakes. For each reproducible mistake, compare the failed call and retry at the first differing argument token. Inspect the weighted expert outputs, activation magnitudes and token probabilities there. Then replay the **original** state and prefix without revealing the later feedback. Compare a reversible intervention against the unedited model and a sham intervention.

Judge the simulator’s final state independently. Report prevented errors, failures on unseen variants and regressions on tasks the unedited agent solved. A successful retry in the original conversation is evidence of recovery after feedback, not evidence that an edit worked.

**Beyond Prime Agent and INTELLECT-4.** We want to let users choose the harness and the model independently. Adapters for Hermes, Pi, OMP or Codex would need to preserve session IDs, tool calls, results and their links to model generations. Another mixture-of-experts model would need a compatible inference backend, a description of its routing rules and a reference run to verify the trace. These ports are future work.

### How this could become an RL environment

**How many times should an agent have to learn the same rule?** The [GSM8K pilot](#five-right-answers-two-rejected-calls) gives us a test. Can feedback on one problem reduce rejected calls on later problems without reducing the number of correct answers?

1. **Keep the history in order.** For each decision, link the model and engine versions, context available at the time, routing, activations and token probabilities to the proposed action. Attach the harness decision, tool result, retry and independent task grade as they arrive. Keep the initial mistake even when the retry succeeds.
2. **Define the environment.** Freeze the starting files, tool definitions and grader. Let the policy choose a new action and execute it in that environment. Keep future feedback and answer keys out of the policy input. Score valid tool use, successful execution and task completion separately.
3. **Test where the correction should live.** Compare the unchanged agent with clearer instructions, a retrieved memory and a reversible model edit. Use the recorded outcomes to train a policy that decides when to apply a correction. Give that policy only evidence available before the decision.
4. **Test what lasts.** Start fresh sessions after intervening tasks. Carry forward only the change under test. Measure recurrence of the error, transfer to unseen examples and regressions on tasks the original agent solved. Roll back the change and repeat the controls.

This is a proposed reinforcement learning experiment. A [Verifiers taskset](https://github.com/PrimeIntellect-ai/verifiers/blob/main/docs/tasksets.md) could package the tasks and checks for the [Environments Hub](https://docs.primeintellect.ai/tutorials-environments/create). Our [Prime Traces exports](RECORDING.md#prime-traces) have training disabled and supply no reward. The private numerical archive stays separate. Recording an experience leaves the model weights unchanged.

**One GPU covers the Outpost inference experiment.** The model, agent and tools share the rented host. A separate controller collects and publishes evidence. [Model Factory](https://docs.primeintellect.ai/model-factory/overview) provides the training and evaluation services. Its [starter RL configuration](https://docs.primeintellect.ai/hosted-training/getting-started) allocates a trainer GPU and an inference GPU. We have not trained this quantized 284B model on one card.

[architecture]: https://mermaid.ink/img/pako:eNptVMtu2zAQ_BWCuaSAhfghPyAEAVwnKQoojV-pC1Q9rMSVTJgiXVJOYiT5rt77ZaVEWbGD8iBRy5nZWXKpF5oohjSgnudFMlEy5VkQSUKKNeYYkBgMNp_fQXOIBZoKQUiqZHELORf7gEQ05DFqKLiSZAHSRNSBBJc4UULpEnPWGw06Q3ZYQ5ZhCDGKz5BsMq12klWotBoH1FbzHPR-ic_Fu1DH7w37PQdJhXpK1qCL2hfjkGnIp8AYl1lAul0X1yA3iy0kVdD3I1kV3bBJOHe4yXlEJ7Y2rYRAfRnriyu1K7bKFMdzT_BHjOgnxzG72ObcrsmX6cPPiE41f4QCiX3nSAxIFqtn8vcPmS9_kOn8ngza7XZEfzlyOWY26b1TJk9Kb-rEc_y9Qxuyz917tnKMz6s0Vn6coXTWbjWatd0wlaAxJ-g7i17sYlPo0tbk4XpcEb5-W96E4c1k6fkn8FUpvi_W9jDnN9Owwi6sZnm6KbctcIKekUvPu3q1GRwkoq9kfOT0sBwqtY3tUZfrd_9ZXyolSAJCmBKxqptEsvpYDjBXdWYLeYJ9iZw5QCLAmGtM7YTbHSmNiuAMfWRp2rKVqw0GVQdCr5VUnXTW6XdZv_uB7ra_prtebOh9f-iPoKF3ex1_-IHOZYoaZYK1AuunPsaNQns0ZIPRQaE98MFvHynYMp3949i4NWutal_H8bv3ZHUbFnuBZQ8e3HfTYQpNbvBjlmDj3t0hSVs0R50DZzR4odVVt3-E8urTt7d_QJJL2g?type=png&bgColor=ffffff&width=1640
