# Collect Outpost trajectories

The collector runs on a Linux controller and follows selected existing Prime leases. It uses each worker's Python interpreter to read retained Prime Agent events, then downloads a checksum-verified projection. It does not start a GPU, restart the model, change the network policy or install credentials on the worker.

## Live events and reviewed turns

New paid launches include [automatic event recording](RECORDING.md). Use `./outpost status` for the lease recorder or inspect `automatic` in `./outpost-traces status`. The Hub's live view can update before a long agent request finishes. The commands below operate the separate, optional completed-turn archive for classification and reviewed training text. Its watch lock, counts and stop command apply only to that workflow.

## Start collecting

Use the [personal Prime account](SETUP.md#connect-from-a-second-computer) that owns the worker. Install the optional packages and sign in on the controller. The Codex CLI must be available on PATH for new classification decisions.

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements-traces.txt
./outpost-traces collect
./outpost-traces status
codex login
.venv/bin/hf auth login
repo="YOUR_HF_USERNAME/Substrate-Outpost-Trajectories"
./outpost-traces watch "$repo" --interval 90
```

`collect` works without a Hugging Face or Codex login. `watch` captures new events, labels previously unseen error patterns with Codex and publishes changes. It creates a private dataset in your personal namespace. Keep the process and controller running. A watch follows the sandbox IDs it discovered at startup for at most five hours. Start it again after a new lease or controller restart.

### Include SSH chats on YOLO

The default target is `substrate-outpost`. For YOLO alone, add `--worker substrate-outpost-yolo` to `collect` or `watch`. To collect from **both** running workers, use a single watcher with both names. If switching from an existing watcher, use `./outpost-traces stop` and wait until `status` shows `active` is false before starting its replacement.

```bash
./outpost-traces watch "$repo" --interval 90 \
  --worker substrate-outpost --worker substrate-outpost-yolo
```

The watcher includes retained turns from **all sessions** on each selected worker, including `outpost chat`. A session with the same name on two workers receives two separate pseudonyms. If one lease ends, collection continues on the other. Look under `watch.workers` in `./outpost-traces status` to see which workers are reporting. Closing chat leaves the controller watcher running. The private Hub receives metadata automatically. Chat text requires individual approval for training.

Use another terminal for `./outpost-traces status`. Check the last poll time, revision, pending streams and invalid records. On a transient failure the collector preserves downloaded data and retries on the next poll. Access to Codex and Hugging Face uses your respective accounts. Stop only the collector with `./outpost-traces stop`. Check the last poll before ending a lease. A spot eviction can lose events created since the previous poll.

## What is retained

| Storage | Contents |
| --- | --- |
| Private controller directory | Pseudonym key, compressed projections of visible user and final assistant messages, tool inputs and observations, token usage, timestamps, error details, decisions and approvals |
| Codex input | A numbered list of fixed descriptions for distinct error patterns. No raw prompts, outputs, tool arguments, model reasoning or session IDs |
| Hub `traces` configuration | Pseudonymous IDs, turn index, model, status, token counts, elapsed time, tool counts, diagnostic signal, classifier provenance and training approval flag |
| Hub `sft` configuration | Only individually reviewed chat examples, including tool calls and tool results. Appears after the first approval |

The collector reads `state/*/turns/*/events.jsonl` and optional `state/*/rejections.jsonl`. It waits for the CLI's `agent_end` event. It skips reasoning blocks, incremental message deltas, custom messages, stderr, workspace files, configuration and session archives. A crash before the final event can leave an incomplete stream. Errors that occur before the worker receives a job are outside this dataset.

Each rejection log line is a separate observation. Workers without this additional log contribute only agent turns. The log has no reliable parent turn ID, so a rejection cannot be treated as a failed prompt or paired automatically with a later success. A model can recover from a rejected action in a successful turn.

The controller stores private plaintext under `~/.local/state/substrate-outpost/trajectories` or `$OUTPOST_STATE/trajectories`. Keep it outside Git with mode 0700. Back up the entire directory, including its random pseudonym key. Losing that key breaks stable IDs. The state may contain sensitive user data even when the Hub dataset contains only metadata.

## Classify and review

```bash
./outpost-traces classify
./outpost-traces list
./outpost-traces review TRACE_ID
# Review the entire printed turn. Only approve verified, shareable examples.
./outpost-traces approve TRACE_ID CONTENT_DIGEST
```

The decision cache groups identical diagnostic signals under a versioned rubric. The classifier invokes `codex exec` in a temporary read-only session with structured output. It records the model reported by the CLI. Set `OUTPOST_CODEX_MODEL` to select a model available to your account. A dedicated CLI login in `$OUTPOST_STATE/decision-codex` takes precedence if present. Otherwise Codex uses its normal login. Use `classify --refresh` to rerun the decisions.

| Class | Meaning |
| --- | --- |
| `model_format` | The generated turn failed frame or tool grammar checks |
| `incorrect_answer` | A separate answer check found a mismatch with a known reference |
| `harness_policy` | The harness rejected a requested operation before execution |
| `tool_execution` | The tool ran and failed or did not finish |
| `infrastructure` | Evidence identifies a transport or service fault |
| `unknown` | The evidence cannot establish a cause, including generic provider errors |

A completed turn may contain an incorrect answer. If you verify a wrong answer against an independent reference, run `./outpost-traces incorrect TRACE_ID` before training approval. This gives Codex a reference mismatch signal without sending the answer or reference. Check factual accuracy, tool output, privacy and rights before approving any training text. The content digest binds approval to the reviewed record. The sensitive-text filter is a backup check and can miss identifying details. Treat the dataset as private. Previous Hub revisions retain earlier uploads.

## Publish and use locally

Use these commands for one-off publication, or to build a local Parquet snapshot without uploading.

```bash
./outpost-traces export "$repo" /absolute/path/to/new-snapshot
./outpost-traces publish "$repo"
```

Each update writes a versioned snapshot. Identical snapshots reuse the previous revision. The publisher checks visibility, namespace, collection identity and the previous commit. It refuses public datasets, unrelated repositories, shrinking snapshots and conflicting updates. Keep one writer per dataset.

```python
import json
from datasets import load_dataset

repo = "YOUR_HF_USERNAME/Substrate-Outpost-Trajectories"
traces = load_dataset(repo, "traces")
failed_turns = traces["train"].filter(lambda r: r["status"] == "failed")
rejections = traces["train"].filter(lambda r: r["status"] == "rejected")

# After approving training examples, select the full history for each session.
sft = load_dataset(repo, "sft", split="train")
chats = {}
for row in sft:
    history = json.loads(row["messages_json"])
    chats[row["session_id"]] = history
```

Pass a dataset commit as `revision=` for reproducible runs. A local snapshot directory can replace the Hub ID. The session pseudonym assigns the entire session to one split. A restored copy under a new session can repeat content. Deduplicate it before benchmarking. If you train on overlapping histories, mask earlier targets. An approval gap starts a new history. Tiny samples are useful for validating a loader, but they cannot establish training gains.
