# Setup

## Connect from a second computer

Use a Linux checkout with Bash, Git, uv and Python 3.13. If you already have a compatible Prime CLI and an authenticated personal context, skip installation and login.

```bash
uv tool install --python 3.13 --with prime-sandboxes==0.5.28 prime==0.36.1
prime login
prime --plain whoami
./outpost-live status
```

For a self-built daemon, export `OUTPOST_ENGINE_SHA256` with the trusted build digest before running `outpost-live`. The default pin identifies the historical executable.

Choose **Personal** during login. For a terminal without a browser, use `prime login --headless` and approve the temporary link in your browser. Both launchers use `~/.local/share/uv/tools/prime/bin/python` by default. Set `OUTPOST_PYTHON` to an absolute interpreter path if your SDK is installed elsewhere.

The client finds exactly one running `substrate-outpost` in this account and checks its GPU and timeout. A ready or busy worker must report matching model, daemon and Prime Agent fingerprints and all 34,223 slices. A warning about different worker code means the deployed Python files differ from this checkout. Verify that you recognize the deployment before sending work.

Wait for `ready` before your first [example](EXAMPLES.md). Jobs submitted while `busy` wait in the queue. Each command discovers the worker again. A replacement lease has a fresh workspace, so keep checkpoints. Receipts go under `$OUTPOST_STATE/connections/` using the default state location below unless overridden. The client leaves the original controller's lease record and timer alone. Keep that controller running.

Connecting to a running worker requires no local model, volume names, bootstrap or deployment profile. If the client finds zero or multiple workers, check `prime --plain sandbox list` and your selected account. Use the original controller for a specific lease.

## Launch a new worker

Build the [SM120 CUDA daemon](cuda/) on Linux x86-64 and supply the pinned model separately. The GPU worker reads the GGUF. The controller reads the SUBI4ST manifest.

1. Install and authenticate Prime as described above. The deployment controller also needs curl. Keep Prime credentials on the controller.
2. Run `./bootstrap "$HOME/outpost-runtime"` on the controller with a fresh directory. This downloads checksum-pinned Prime Agent 0.10.10 for x86_64, the tokenizer wheel, CPython 3.12.13 and version-pinned Python dependencies. It does not install the CUDA daemon, allocate resources or download a model. Use trusted package indexes. `kernel-x86_64.txt` is a version lock, not a hash lock.
3. Obtain the matching production SUBI4ST store and INTELLECT-4 `tokenizer.json` for the controller. See [store format](https://github.com/HarleyCoops/Substrate/blob/28a9411c5a0e71e7df59be61d52367c245282cad/08-intellect4-pi5/store/FORMAT.md). The release pins are in `common.py` and `harness.py`. The packager reads only the store header and manifest; the archive contains the fingerprints, not the model tensors.
4. Supply two private Prime volumes you control. Put `final/intellect-4-i4-iq1s-q8.gguf` on the weights volume and `bin/i4-gpu-daemon-sm120` on the engine volume. Both mount read-only. Set [the expected daemon SHA-256](cuda/#use-the-binary-with-outpost) on the launch controller and connecting clients. The controller never downloads or substitutes an engine.
5. Copy `profile.example.json` into `~/.config/substrate-outpost/profile.json`, replace all placeholders and restrict permissions to your account. `OUTPOST_PROFILE` overrides the file. `OUTPOST_STATE` overrides `~/.local/state/substrate-outpost` (use a private directory outside Git). Keep the same values across terminals. Use absolute file paths, not `~` inside JSON.
6. Run `./outpost start` first. The no-spend preflight checks the archive, private volume metadata and capacity. The exact mounted contents, CUDA compatibility and device placement are only checked during a paid run.

The paid profile requests 8 vCPUs, 48 GiB RAM, 110 GiB local disk and one RTX PRO 6000 in the CUDA 12.8.1 Ubuntu 24.04 development image. Check [current pricing and spot terms](https://docs.primeintellect.ai/sandboxes/gpus) before launch. Availability is not a reservation. Keep the supervisor running, e.g. in tmux. Use `./outpost stop` for early release. If interrupted, inspect the specific ID in the current lease directory and confirm termination with `prime --plain sandbox list`. Never assume closing your client stopped billing.

## Recording

[Set up automatic recording](RECORDING.md) before preflight. Set `trace_repo` in the profile to your own private Hub dataset and sign in with `hf auth login` on the controller. Leave that field empty to capture locally only. New leases reserve the final three minutes for checkpointing and release.

## Operations

The launcher records the UTC cutoff, sandbox ID and archive fingerprint locally. `status` reports provider state and, after initialization, live worker state. An idle workstation is ready for new prompts, not working on a background objective. `sync` includes `work/` and `sessions/` only; the temporary provider configuration and credentials are excluded. Checkpoint archives are private plaintext. Repository import and checkpoint sizes are bounded at 1 GiB and 30,000 entries. Large workspaces can be slow to sync. Save important files with `fetch` before the cutoff.

If an `ask` times out, the request may still be queued or running. Check `status`, inspect the private request result and try `sync` before submitting it again. A rejected tool frame can follow earlier successful work in the same request. The supervisor never replaces a preempted GPU on its own.

The controller's `clone` fetches the public default branch into an isolated temporary directory, compares its SHA, then transfers a plain archive. Git uses the controller's HTTPS proxy, proxy exclusions and CA certificate settings. It does not inherit the user's Git configuration, credential helpers or tokens. No Git credentials or proxy settings go into the snapshot. Changes to the upstream repository do not update the imported files.

For chat and on-host Git, rebuild older runtime bundles with `./bootstrap` in a fresh directory and update the runtime and tokenizer wheel paths in your profile. The worker imports Dulwich from the pinned kernel dependencies. To restrict outbound connections before selecting `--tools workspacealberta`, use `./outpost network workspacealberta`. This step applies the two-domain policy to the sandbox. Chat does not enable network access itself. Inspect the worker status for `"chat": 1` before connecting. In the GPU sandbox, `cd /workspace/outpost` and run `./chat NAME` or `./chat NAME --tools workspacealberta`.
