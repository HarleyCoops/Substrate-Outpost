# Substrate Outpost

**A persistent workstation for INTELLECT-4 on rented hardware.**

Outpost runs the complete quantized model, [Prime Agent](https://github.com/PrimeIntellect-ai/prime-agent/releases/tag/v0.10.10) and a working directory on the same cluster. The controller rents compute, transfers files and retrieves results. It never calls a hosted inference API.

[Substrate](https://github.com/HarleyCoops/Substrate) is the underlying inference research. Outpost is the deployment and session layer. The current profile uses one 96 GB RTX PRO 6000 Blackwell GPU. That is the tested configuration, not a claim of support for arbitrary clusters.

```text
controller                         private Prime sandbox
┌──────────────────────┐          ┌───────────────────────────────────────┐
│ checkout / upload    │          │ persistent INTELLECT-4 CUDA process │
│ named requests       ├─gateway─►│       ↕ local provider              │
│ checkpoint / fetch   │◄─────────┤ Prime Agent → Python / Git / MCP   │
└──────────────────────┘          └───────────────────────────────────────┘
```

The runtime checks the 67,893,579,968-byte IQ1_S/Q8 GGUF against its SHA-256 and all 34,223 slice fingerprints from a SUBI4ST manifest. It requires all 44/44 layers including output to be reported offloaded and checks actual VRAM growth. This is the complete quantized 284.33B model, not BF16. [Hardware and dependencies →](SETUP.md)

## What persists?

| State | Within the lease | After deletion |
| --- | --- | --- |
| Weights | Loaded once, shared across requests | Source volumes stay read-only |
| Conversation | Prime Agent reopens the named session with `--resume` | Restorable from a downloaded checkpoint |
| Files | Per-session workspace with `repo/` and `artifacts/` | Included in checkpoints, or fetch individually |
| Python variables, KV cache | Not preserved across CLI processes | Not saved |

The GPU worker stays up and dispatches independent sessions concurrently. Each chat turn starts a fresh official CLI process and reopens the named conversation. Disconnecting the chat client leaves submitted work on the host. INTELLECT-4 has an 8,192-token context. When a previous turn is too large, the harness keeps the question and final reply if they fit. Full tool events remain on disk. Each request can make up to eight direct Python calls and sixteen total action attempts. No public socket or ingress URL is needed.

## Chat on the rented machine

When the worker is ready, run this from a shell on the GPU host.

```bash
cd /workspace/outpost
./chat lab
```

Use one message per line. Enter `/exit` to disconnect. Run the same command again to resume. For access through the private gateway, use `./outpost chat lab` from this checkout. Both interfaces address the same session. Chat saves on the rented machine. Use `./outpost sync lab` to download a checkpoint before the lease ends. The lease supervisor still needs to stay running.

### Concurrent sessions

Use distinct session names in separate terminals. Four host threads can run Prime Agent and tool work concurrently. The scheduler serializes operations within a named session, including writes and checkpoints. A single GPU process owns one copy of the weights and four sequence slots with 8,192 tokens each.

```bash
./outpost chat research
./outpost chat drafts
```

Each generation step waits up to 120 ms for other ready prompts, then sends one `generate` or `generate_concurrent` request to the CUDA daemon. A batch finishes as a group. A long generation can still delay a short one, and a single chat has no guaranteed speedup. `./outpost status` shows `slots`, `active`, `queued`, `batches` and `largest_batch`. Concurrent responses carry a common `batch_id` and `batch_ms` with distinct `seq_id` values. The elapsed time applies to the full batch.

On 30 December 2026, four simultaneous arithmetic chats on one RTX PRO 6000 Blackwell each called the Prime Agent Python kernel once. Two batches of four sequences completed in about 28 seconds total from CLI launch. All four responses returned their own label and the correct product. GPU memory at model load was 69,719 MiB for four slots and 67,135 MiB for one. These measurements describe one run. We did not benchmark the same workload sequentially.

### Git and MCP

An operator can enable the WorkspaceAlberta profile for the active lease. From the management checkout, run

```bash
./outpost network workspacealberta
./outpost chat alberta --tools workspacealberta
```

The equivalent command inside the sandbox is `./chat alberta --tools workspacealberta`. For example, ask “Clone WorkspaceAlberta, connect to its MCP server and choose three tests. Report the evidence and any failures.” The model chooses the actions. On the rented machine, Prime Agent's kernel performs a shallow clone, exposes the tracked files in `repo/`, and uses its MCP client for live discovery, schema lookup and calls. Each step goes back to INTELLECT-4. Rejected calls return an error to the model without executing. The session records executed calls and results. Inspect `actions` in an `ask` response for per-call outcomes. A verified transcript can still contain rejected attempts or an inaccurate answer.

The profile permits the configured public repository and reviewed anonymous read-only operations listed in [outpost_tools.py](outpost_tools.py). A server adding a new tool does not grant access. Keep private data out of these sessions. Run `./outpost network off` after use to block new outbound connections for the entire lease. Omit `--tools` for ordinary workspace chat.

## Operator quick start

After [setting up the private runtime and credentials](SETUP.md):

```bash
./outpost start                    # package + capacity check only
./outpost start --rent-five-hours  # PAID: one 300-minute spot lease; keep this terminal open
```

In a second terminal, wait for `ready`, then use the same name to continue a conversation:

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

Normal tests never rent hardware. The opt-in CLI integration test needs a matching offline runtime and a private recorded action. It runs the real kernel in a loopback-only namespace and verifies a new CLI process recovers the prior turn. It is a session transport test, not a model benchmark. No weights, daemon, agent binaries, private mounts or conversation traces are distributed here.
