# Automatic recording and recovery

Every paid `./outpost start --rent-five-hours` launches the GPU worker and a controller process for that exact lease. Prime Agent starts when a request arrives. The recorder watches all sessions, including SSH chats, without submitting prompts or starting another model. Keep the controller running until it confirms release.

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

Repeated identical tool inputs may be intentional. A successful tool result says nothing about the accuracy of the final answer. This view counts events separately from completed turns. It does not collect CUDA expert activations or approve text for training.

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
