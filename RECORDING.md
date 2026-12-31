# Automatic recording and recovery

Every paid `./outpost start --rent-five-hours` launches the GPU worker and a controller process for that exact lease. Prime Agent starts when a request arrives. The recorder watches all sessions, including SSH chats, without submitting prompts or starting another model. Keep the controller running until it confirms release.

## Live interpretability

Recording starts with the inference engine. No task name, job ID, tool allowlist, remote controller or Hub account is required. The daemon enables `set_tracing` at startup. Every generation receives a unique `trace_out` path. The service writes a private `routing/` directory alongside the agent's `state/` directory. Keep both directories together. Do not commit either directory.

The agent's tool events and the GPU's route packets answer different questions. For example, when a tool returns an error, use its call ID to find the model positions that predicted the tool frame. Follow the feedback links to the generations that received the result. A route tells you which experts were selected. It takes a controlled intervention to measure whether changing an expert changes the answer.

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

### What the packets contain

* Each generation has its own ID, batch and slot, model and engine hashes, absolute position interval and cached prefix parent. The native harness records only newly forwarded positions. Follow the parent chain for the original prefix. A group exceeding the 65,536-position buffer runs serially. This can change timing and numerical results.
* Each 288-byte little-endian record has layout `<iiiiQ258s6x`. The fields are slot, absolute position, microbatch length, offset, monotonic nanoseconds, 43 groups of six expert IDs and zero padding. The Pi CSV export writes layer, batch length, offset and six IDs. Dropped, duplicate or incomplete routes fail validation.
* The private `forwards` table stores the exact uncached input tokens followed by the sampled tokens as little-endian unsigned 32-bit integers. The final sample is outside the forward pass. Position `p` predicts token `p+1` during generation. Each call spans the half-open interval `[predictor_start, predictor_stop)`. The first generated token is predicted by the last prompt position.
* Layers 0 through 2 use hash routing. For learned layers 3 through 42, `scores_out` saves 256 float32 selection scores per layer when the **maximum** number of positions across the daemon request fits 1,024 and at least 4 GiB of storage is free. Each scored position uses an additional 40,960 bytes. The database records `captured`, `capacity` or `disk`. Long requests retain all selected IDs. The call inspector compares the weakest selected score with the strongest unselected one when available. Selection scores are distinct from the final mixture coefficients and expert output vectors.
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
