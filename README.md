# Substrate Outpost

**A persistent workstation for INTELLECT-4 on rented hardware.**

[Chat over SSH](#chat-over-ssh) · [Connect from a controller](#connect-to-a-running-outpost) · [Worked examples](EXAMPLES.md) · [Release notes](CHANGELOG.md)

[Collect trajectories](TRAJECTORIES.md) to preserve agent turns and failures locally, classify error patterns with Codex and publish a private Hugging Face dataset. Training text requires separate review.

Outpost runs the complete quantized model, [Prime Agent](https://github.com/PrimeIntellect-ai/prime-agent/releases/tag/v0.10.10) and a working directory on the same cluster. The controller rents compute, transfers files and retrieves results. It never calls a hosted inference API.

[Substrate](https://github.com/HarleyCoops/Substrate) is the underlying inference research. Outpost is the deployment and session layer. The current profile uses one 96 GB RTX PRO 6000 Blackwell GPU. That is the tested configuration, not a claim of support for arbitrary clusters.

[![The controller sends named requests through the Prime gateway. Prime Agent calls the resident INTELLECT-4 model and works with session files inside the sandbox.](docs/architecture.png)][architecture]

[Open in Mermaid Ink][architecture] · [Diagram source](docs/architecture.mmd)

The runtime checks the 67,893,579,968-byte IQ1_S/Q8 GGUF against its SHA-256 and all 34,223 slice fingerprints from a SUBI4ST manifest. It checks that CUDA reports all 44 layers offloaded, including output, and measures the increase in VRAM usage. [Hardware and dependencies](SETUP.md)

## Chat over SSH

In the **GPU sandbox shell**, run this from any directory.

```bash
outpost chat
```

At `ssh>`, type a message and press Enter. Use `/paste` for multiple lines and finish with `/end` on a line by itself. Use `/status` to check the worker and `/exit` to return to the shell. Run `outpost chat` again to resume, or `outpost chat research` to open a different session.

Chat sends each prompt through the worker's existing Prime Agent queue. The deployed worker controls which tools the agent can use. Chat shows the final answer and tool counts. If SSH drops during a request, reopen the same session to receive the pending answer. Ctrl-C detaches and leaves submitted work running.

The worker retains conversation files and events for the lease. [Trace collection](TRAJECTORIES.md) requires a running controller watcher for that worker. Chat does not create automatic controller checkpoints. See [installation and backup](EXAMPLES.md#chat-inside-an-existing-sandbox) for older workers and the YOLO deployment.

## Connect to a running Outpost

From a Linux checkout with [Prime installed and authenticated](SETUP.md#connect-from-a-second-computer), run the following commands. Use the personal account that owns the sandbox.

```bash
./outpost-live status
./outpost-live ask lab "Use python_repl once to run print(17 * 23). Report only the result."
./outpost-live ask lab "Save the previous number to artifacts/result.txt using python_repl."
./outpost-live fetch lab artifacts/result.txt
```

The live test returned `391`, carried it into the next request and downloaded a file containing the same three digits. Look for the downloaded path in `local`. The [worked examples](EXAMPLES.md) cover tool verification, passing local text over stdin, research prompts and restoring a checkpoint.

`outpost-live` selects one running personal `substrate-outpost` by default. Use `./outpost-live --worker substrate-outpost-yolo status` for the YOLO worker. It cannot rent or stop a GPU. Use `./outpost` on the original controller to [start or stop a lease](#operator-quick-start).

## What persists?

| State | Within the lease | After deletion |
| --- | --- | --- |
| Weights | Loaded once, shared across requests | Source volumes stay read-only |
| Conversation | Prime Agent reopens the saved session with `--resume` | Restorable from a downloaded checkpoint |
| Files | Per-session workspace with `repo/` and `artifacts/` | Included in checkpoints, or fetch individually |
| Python variables, KV cache | Not preserved across CLI processes | Not saved |

The host is long-lived, not a permanently running chat process. Each `ask` starts a fresh official CLI process. The model sees recent complete history blocks within an 8,192-token context; earlier messages can remain on disk without fitting the prompt. One request at a time, up to eight approved REPL calls per request. No public socket or ingress URL is needed.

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

The official CLI executes approved `python_repl` operations: bounded integer arithmetic, small text reads, directory listings and literal text writes. The policy accepts one expression or the documented directory-listing form. It does not enable shell commands, package installation, arbitrary Python, direct Git pushes, or video rendering. A generated `.py` file is a candidate artifact, not evidence that a scene rendered. Use isolated review and validation before executing returned code. See [security boundaries](SECURITY.md).

A controller failure or spot eviction can interrupt work. This is one lease, not an auto-renewing service. A five-hour wall clock includes provisioning and startup. The supervisor requests deletion on exit; the provider timeout is a second safeguard. There is no automatic paid retry.

## Development

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -B -m unittest discover -v
```

Normal tests never rent hardware. The opt-in CLI integration test needs a matching offline runtime and a private recorded action. It runs the real kernel in a loopback-only namespace and verifies a new CLI process recovers the prior turn. It is a session transport test, not a model benchmark. No weights, daemon, agent binaries, private mounts or conversation traces are distributed here.

[architecture]: https://mermaid.ink/img/pako:eNptVMtu2zAQ_BWCuaSAhfghPyAEAVwnKQoojV-pC1Q9rMSVTJgiXVJOYiT5rt77ZaVEWbGD8iBRy5nZWXKpF5oohjSgnudFMlEy5VkQSUKKNeYYkBgMNp_fQXOIBZoKQUiqZHELORf7gEQ05DFqKLiSZAHSRNSBBJc4UULpEnPWGw06Q3ZYQ5ZhCDGKz5BsMq12klWotBoH1FbzHPR-ic_Fu1DH7w37PQdJhXpK1qCL2hfjkGnIp8AYl1lAul0X1yA3iy0kVdD3I1kV3bBJOHe4yXlEJ7Y2rYRAfRnriyu1K7bKFMdzT_BHjOgnxzG72ObcrsmX6cPPiE41f4QCiX3nSAxIFqtn8vcPmS9_kOn8ngza7XZEfzlyOWY26b1TJk9Kb-rEc_y9Qxuyz917tnKMz6s0Vn6coXTWbjWatd0wlaAxJ-g7i17sYlPo0tbk4XpcEb5-W96E4c1k6fkn8FUpvi_W9jDnN9Owwi6sZnm6KbctcIKekUvPu3q1GRwkoq9kfOT0sBwqtY3tUZfrd_9ZXyolSAJCmBKxqptEsvpYDjBXdWYLeYJ9iZw5QCLAmGtM7YTbHSmNiuAMfWRp2rKVqw0GVQdCr5VUnXTW6XdZv_uB7ra_prtebOh9f-iPoKF3ex1_-IHOZYoaZYK1AuunPsaNQns0ZIPRQaE98MFvHynYMp3949i4NWutal_H8bv3ZHUbFnuBZQ8e3HfTYQpNbvBjlmDj3t0hSVs0R50DZzR4odVVt3-E8urTt7d_QJJL2g?type=png&bgColor=ffffff&width=1640
