# Automatic recording and recovery

Every paid `./outpost start --rent-five-hours` launches the GPU worker and a controller process for that exact lease. Prime Agent starts when a request arrives. The recorder watches all sessions, including SSH chats, without submitting prompts or starting another model. Keep the controller running until it confirms release.

## Live interpretability

[Full numerical capture](OBSERVATIONS.md#full-capture-on-the-worker) is enabled by default for every session. The private worker archive contains router and prediction data, raw expert stages and residual vectors. Keep a separate private checkpoint before releasing the worker. The controller's standard event exports below carry tool events and routing packets.

Recording starts with the inference engine. No task name, job ID, tool allowlist, remote controller or Hub account is required. The daemon enables `set_tracing` at startup. Every generation receives a unique `trace_out` path. The service writes a private `routing/` directory alongside the agent's `state/` directory. Keep both directories together. Do not commit either directory.

The agent's tool events and the GPU's route packets answer different questions. For example, when a tool returns an error, use its call ID to find the model positions that predicted the tool frame. Follow the feedback links to the generations that received the result. A route tells you which experts were selected. It takes a controlled intervention to measure whether changing an expert changes the answer.

### KV reuse across tool calls

Each [ask](harness.py#L501-L502) owns a private cache handle. After a valid tool frame the harness keeps the [full sampled turn](harness.py#L601-L603) in model context, including the private scratch prefix. Only the parsed fields go to the agent and its tools. The private token archive retains the underlying samples.

The [batch scheduler](batches.py#L36-L92) reuses a slot only when the same ask supplies a strict extension of its exact cached token sequence. It sets `clear_seq=False`, passes the previous absolute `pos_end` as `pos_start` and sends only the remaining tokens. The last sampled token has yet to enter KV, so the continuation forwards it once before the tool result. A rewritten prompt, including truncation or a changed tool catalog, starts a fresh prefill. A new ask starts fresh even if it has an identical prompt. A daemon error invalidates every slot.

The private turn receipt records logical `inputs`, reused `cached_tokens`, new `prefill_tokens` and newly computed `positions`. For a single turn, `inputs = cached_tokens + prefill_tokens` and `positions = prefill_tokens + samples - 1`. The child packet covers only new computations. Follow its `parent` generation to recover earlier positions. Count the parent once when totaling a trajectory.

### Watch an interaction

On the inference host, from the directory containing the running engine, use the standard-library reader. Give each independent source its own private archive. The service records continuously even when no one is watching.

```bash
umask 077
python3 route_dataset.py ./private-observations --source . --watch
```

On the controller use the lease directory reported by Outpost. Set `archive` to that path, or to the local archive created above. Watching reads the existing database. The other commands export potentially sensitive data.

```bash
umask 077
python3 route_dataset.py "$archive" --watch
python3 route_dataset.py "$archive" > calls.jsonl
python3 route_dataset.py "$archive" --call "$call_id" --layer 42
python3 route_dataset.py "$archive" --csv "$generation" > routes.csv
```

The watcher prints event types, identifiers and a sample of the final layer. It polls once a second. CUDA flushes after a generation finishes. Controller visibility also depends on the configured collection interval and transfer time. A crash during a generation can lose that generation. There is no tracing inside an external tool or MCP server unless that system supplies its own evidence.

The native harness also observes direct OpenAI requests, streaming responses and raw inference. An external tool call is marked **proposed**. A result supplied in a later message is marked **returned**. Outpost cannot attest to execution outside its harness. Direct clients can return the `X-Outpost-Interaction` response header on the next request to group a conversation. The service also matches recent tool IDs automatically. Without a shared ID, separate stateless requests stay separate.

### Direct terminal sessions on older workers

For SSH sessions saved by Prime Agent in `state/interactive/sessions/*.jsonl`, the controller also reads completed message lines when the worker has neither a routing spool nor an `interactive/turns` feed. This fallback can attach during a lease. To delay terminal event publication until each request finishes, create an empty `state/interactive/.publish-on-stop` file on the worker before attaching. Incomplete requests still enter private backups. Each transcript is a separate stream. Private recovery archives retain session files, which may include sensitive content.

With the controller's Prime Python environment, `OUTPOST_STATE` and `OUTPOST_NAME` set for the lease, open another terminal. These commands display private content. The live viewer follows the newest direct session at startup and reads its saved messages every ten seconds. Ctrl+C exits the viewer independently of the agent. The offline viewer uses the latest local archive for the selected lease.

```bash
python inspect_chat.py --watch
python inspect_chat.py --full | less
python inspect_chat.py --saved --full | less
```

The reader pairs tool declarations with saved results by ID. It emits a start and end together when a matching result arrives. A start records the declaration, with no execution time inferred. Status follows the harness's `isError` flag. A completed command can still produce an unusable result. Turn boundaries are derived from the last matching result or a terminal assistant message. These records cannot supply missing expert routes. Workers with a routing spool use provider observations for direct requests to avoid double counting.

### What the packets contain

* Each generation has its own ID, batch and slot, model and engine hashes, absolute position interval and cached prefix parent. The native harness records only newly forwarded positions. Follow the parent chain for the original prefix. A group exceeding the 65,536-position buffer runs serially. This can change timing and numerical results.
* Each 288-byte little-endian record has layout `<iiiiQ258s6x`. The fields are slot, absolute position, microbatch length, offset, monotonic nanoseconds, 43 groups of six expert IDs and zero padding. The Pi CSV export writes layer, batch length, offset and six IDs. Dropped, duplicate or incomplete routes fail validation.
* The private `forwards` table stores the exact uncached input tokens followed by the sampled tokens as little-endian unsigned 32-bit integers. The final sample is outside the forward pass. Position `p` predicts token `p+1` during generation. Each call spans the half-open interval `[predictor_start, predictor_stop)`. The first generated token is predicted by the last prompt position.
* Layers 0 through 2 use hash routing. In routes mode only, for learned layers 3 through 42, `scores_out` saves 256 float32 selection scores per layer when the **maximum** number of positions across the daemon request fits 1,024 and at least 4 GiB of storage is free. Each scored position uses an additional 40,960 bytes. The database records `captured`, `capacity`, `disk` or `unavailable`. The historical daemon may only export scores on replay. When it omits the optional score file during generation, Outpost preserves the verified expert selections and marks scores unavailable. A malformed score file still fails validation. Long requests retain all selected IDs. The call inspector compares the weakest selected score with the strongest unselected one when available. Selection scores are distinct from the final mixture coefficients and expert output vectors.
* Check `route_generations`, `route_positions`, `score_positions`, `tool_calls`, `routed_calls` and `routed_outcomes` in the collector report. A missing result stays missing. An older worker with tracing disabled cannot supply historical routes.

The local token record can recover private prompts, tool content and intermediate model text. Protect the engine directory and controller database as sensitive plaintext. The private Hub receives validated binary route packets and a pseudonymized **routing** index alongside **live** events. Join by generation, call ID and the live stream and sequence. Token IDs, router score tensors, raw arguments and text stay local. Training approval is separate.

## Configure once on the controller

Use the existing profile at `~/.config/substrate-outpost/profile.json` or the file named by `OUTPOST_PROFILE`. Add these fields alongside the existing model and volume settings.

```json
{
  "trace_repo": "YOUR_HF_USERNAME/Substrate-Outpost-Trajectories",
  "trace_interval": 90
}
```

Sign in to your personal Hugging Face account with `hf auth login` on the controller. Use a token with write access to the intended private dataset. The launcher uses `OUTPOST_TRACE_PYTHON`, a suitable checkout virtual environment or a cached `uv` environment with [pinned dependencies](requirements-recorder.txt). Keep the token out of the profile and worker. The launcher checks namespace, authentication and visibility before renting. The first upload tests write access and creates a private dataset if needed. An empty or absent `trace_repo` keeps recording local. `OUTPOST_TRACE_REPO` overrides the profile. The interval accepts 30–600 seconds.

```bash
./outpost start                     # preflight only
./outpost start --rent-five-hours   # billable, one spot GPU
```

In a second terminal with the same state directory, run `./outpost status`. Check the collector timestamp, activity, local event count, published count, errors and revision. The supervisor restarts an exited collector on the same lease. Incomplete lines wait for the next poll. A failed upload leaves local events available for retry. A live poll reads even an unfinished request.

## What is recorded

The controller stores the following under the private lease directory printed at startup. The default parent is `~/.local/state/substrate-outpost`. Protect this directory as sensitive plaintext.

| Location | Contents |
| --- | --- |
| `events.sqlite3` | Visible prompts and responses, tool arguments and results, execution failures, rejection records, explicit retries and byte offsets. Raw streaming deltas and thinking blocks are excluded from this projection. |
| `event.key` | Local key for stable pseudonyms within this lease. Keep it with the database. |
| `collector.json`, `collector.log`, `published.json` | Latest status, polling history and last confirmed Hub revision |
| `recovery/SESSION.tgz` | Session history plus files under workspace `artifacts/` and `runs/` directories, refreshed about every ten minutes |
| `checkpoints/SESSION.tgz` | Final restore archive for each session, including eligible files in `work/` and `sessions/` |

The Hub's **live** configuration uses the **events** split. Each lease writes a separate JSONL file. It contains pseudonymous IDs, per-stream sequence numbers, fixed event, role and tool categories, status, repeated-input attempt counts and `training_approved=false`. Only a verified extension of this lease's history can replace its file. The initial registration adds the live view to the dataset card and updates its checksum in a managed manifest. The original collection identity and reviewed data are preserved.

Repeated identical tool inputs may be intentional. A successful tool result says nothing about the accuracy of the final answer. This view counts events separately from completed turns. The separate routing view identifies the experts selected for each model forward. Neither view approves text for training.

```python
from datasets import load_dataset

events = load_dataset("YOUR_HF_USERNAME/Substrate-Outpost-Trajectories", "live", split="events")
```

## Prime Traces

Outpost uses [Verifiers v1 trace JSONL](https://docs.primeintellect.ai/traces/uploading) for portable observations. One line is an independently readable trace document. The extension `info.outpost` carries the same pseudonymous event rows and validated expert packets used by the private Hugging Face dataset. This workflow uses Prime Traces directly. It requires no Environment Hub package, reward function, trainer or separate model.

Set `"prime_traces": true` beside `trace_repo` on the controller to enable both destinations. The default for a fresh installation is off. Use your personal Prime workspace with trace read and write permissions. The launcher checks access and selects a Python environment with [the pinned SDK and Verifiers](requirements-prime-traces.txt). If you set `OUTPOST_TRACE_PYTHON`, install those requirements in that interpreter. Keep the recording directory private. [Prime workspace storage limits](https://docs.primeintellect.ai/traces/pricing-and-settings) apply.

After Hugging Face acknowledges a revision, the controller writes a JSONL batch under `prime-traces/` in the local archive and submits it to one Prime run named by the lease pseudonym. Check `./outpost status` for the run ID, counts and latest receipts. A failed upload keeps its original file for retry. The next poll retries the identical bytes before advancing. Capturing locally continues when either service is unavailable.

```bash
prime traces list --runs -c source=substrate-outpost
prime traces list --run-id "$run_id" --has-error
prime traces get --runs "$run_id" --output json
python3 prime_observations.py --inspect "$trace_id" --layer 42 --position 10
```

For an existing archive, use the Python environment with the recorder requirements. The following command stages the remaining acknowledged rows without uploading them. Omit `--dry-run` to publish. Use `--watch` only when another process is already collecting to Hugging Face without the built-in Prime mirror.

```bash
python3 prime_observations.py --root "$archive" --repo "$repo" --dry-run
```

### Reading substrate.outpost.v1

* The run uses the Verifiers evaluation category for observations. The exporter disables training, marks each trace as observation only and supplies no reward. A failed tool event marks its segment as having an error. It says nothing about the quality of the final answer.
* Each segment ends at a turn boundary or a publication boundary. A long interaction can produce multiple segments. The publisher joins a call and its packet by explicit call ID when both arrive together. Late outcomes, unpaired forwards and partial turns remain independently addressable by their generation, stream and call IDs. Use the recorded message time when available. The fallback clock is the controller publication time. Node times are approximate and cannot measure tool latency.
* `info.outpost.hf` identifies the dataset and exact revision. `events` holds the live rows. `routing` holds packet metadata, call links and outcome references. `packets` includes the base64-encoded 288-byte records, relative Hub path and SHA-256 for each generation. The reader verifies the checksum and slot positions before showing the six IDs at the selected layer. A missing packet stays missing. Never infer activation from a tool name or a timestamp.
* The standard viewer can display redacted messages, tool status, errors and numeric metrics. The Outpost reader decodes the custom binary field. Expert selection alone does not measure an expert's contribution. Full router score matrices, private token sequences, original prompts, arguments and outputs remain outside both remote exports.

## Stop, restore and retry

Use `./outpost stop` for a managed shutdown. On an ordinary stop, interrupt, worker exit or planned expiry, the supervisor gives the recorder up to three minutes to drain events, save recovery and full archives, verify checksums, and sync outstanding metadata. The final three minutes of the five-hour ceiling are reserved for this work. The GPU is released even if sync fails. Confirm `finished` in `collector.json` and inspect the archive manifests for skipped files or errors. A spot eviction, forced termination, controller outage or large transfer can leave an incomplete checkpoint. An active workspace may change during capture.

Archives exclude links, Git metadata, virtual environments named `.venv`, common dependency caches, `.env*`, `.prime`, `.ssh` and `.netrc`. They can still contain sensitive files and session history. Each archive is bounded at 1 GiB of uncompressed files and 30,000 entries. Restore only your own trusted checkpoint into a fresh session on a running worker.

```bash
./outpost restore NEW_SESSION /absolute/path/to/lease/checkpoints/SESSION.tgz
```

To retry a failed metadata upload after the collector exits, use the original controller and lease folder. This command does not rent compute.

```bash
uv run --no-project --python 3.13 --with-requirements requirements-recorder.txt \
  python lease_sync.py publish --root /absolute/path/to/lease \
  --repo YOUR_HF_USERNAME/Substrate-Outpost-Trajectories
```
