# Setup

## Connect from a second computer

Use a Linux checkout with Bash, Git, uv and Python 3.13. If you already have a compatible Prime CLI and an authenticated personal context, skip installation and login.

```bash
uv tool install --python 3.13 --with prime-sandboxes==0.5.28 prime==0.36.1
prime login
prime --plain whoami
./outpost-live status
```

For a self-built daemon, export `OUTPOST_ENGINE_SHA256` with the trusted build digest before running `outpost-live`. The default pin identifies the instrumented SM120 executable. For a historical worker, set its [historical pin](cuda/#what-came-from-the-deployment) explicitly in that client terminal.

Choose **Personal** during login. For a terminal without a browser, use `prime login --headless` and approve the temporary link in your browser. Both launchers use `~/.local/share/uv/tools/prime/bin/python` by default. Set `OUTPOST_PYTHON` to an absolute interpreter path if your SDK is installed elsewhere.

The client finds exactly one running worker in this account and checks its GPU and timeout. The default name is `substrate-outpost`. Pass `--worker NAME`, set `OUTPOST_WORKER`, or set `worker` in the profile when the lease used another name. A ready or busy worker must report matching model, daemon and Prime Agent fingerprints and all 34,223 slices. A warning about different worker code means the deployed Python files differ from this checkout. Verify that you recognize the deployment before sending work.

Wait for `ready` before your first [example](EXAMPLES.md). Jobs submitted while `busy` wait in the queue. Each command discovers the worker again. A replacement lease has a fresh workspace, so keep checkpoints. Receipts go under `$OUTPOST_STATE/connections/` using the default state location below unless overridden. The client leaves the original controller's lease record and timer alone. Keep that controller running.

Connecting to a running worker requires no local model, volume names, bootstrap or deployment profile. If the client finds zero or multiple workers, check `prime --plain sandbox list` and your selected account. Use the original controller for a specific lease.

## Model files

Outpost runs one quantized INTELLECT-4 build. Confirm these identities before you rent a GPU.

| Role | File | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| GPU weights | `intellect-4-i4-iq1s-q8.gguf` | 67,893,579,968 | `7a2330e2df0c3d98a6315be7813d11bcd793e8f86d75f5a8c78824b2c3989ff6` |
| Controller manifest | `intellect-4-i4-iq1s-q8.store` | 67,912,630,272 | `2a8e33453322bea68efe7fa2f8fc4f1d30dde7827d50ea94388fb9a33a3584b6` |
| Tokenizer | `tokenizer.json` from [PrimeIntellect/INTELLECT-4 at 443d0b7](https://huggingface.co/PrimeIntellect/INTELLECT-4/tree/443d0b7be99c37a3fd7a7bbdce1fb29ccb8c3a57) | 10,071,367 | `d530214eb867f380ca0f76c1f2064439b4b1bd6e5056cbff1100fb4088b695ac` |

The public [SUBI4ST store](https://huggingface.co/HarleyCooper/INTELLECT-4-Substrate-Store) is the packed Pi copy of those quantized tensors. Download it, or the first part if you only need the header and manifest, and point `store` in the profile at the `.store` file. The GPU worker still needs the original quantized GGUF on the weights volume at `final/intellect-4-i4-iq1s-q8.gguf`.

The [BF16 GGUF archive](https://huggingface.co/HarleyCooper/INTELLECT-4-BF16-GGUF) is the 568.84 GB source used to make that quantized file. Keep it for conversion and calibration. Mount the quantized GGUF on the weights volume. Community IQ1_S GGUFs from other publishers are different files and fail the worker’s size, digest and slice checks.

Verify a candidate GGUF before you copy it onto the volume:

```bash
stat -c '%s %n' intellect-4-i4-iq1s-q8.gguf
echo '7a2330e2df0c3d98a6315be7813d11bcd793e8f86d75f5a8c78824b2c3989ff6  intellect-4-i4-iq1s-q8.gguf' | sha256sum -c -
```

The worker repeats those checks, then compares all 34,223 tensor slices with the store manifest.

## Launch a new worker

Build the [SM120 CUDA daemon](cuda/) on Linux x86-64 and supply the pinned quantized GGUF. The GPU worker reads that GGUF. The controller reads the SUBI4ST manifest.

1. Install and authenticate Prime as described above. The deployment controller also needs curl. Keep Prime credentials on the controller.
2. Run `./bootstrap "$HOME/outpost-runtime"` on the controller with a fresh directory. This downloads checksum-pinned Prime Agent 0.10.10 for x86_64, the tokenizer wheel, CPython 3.12.13 and version-pinned Python dependencies. It does not install the CUDA daemon, allocate resources or download a model. Use trusted package indexes. `kernel-x86_64.txt` is a version lock, not a hash lock.
3. Obtain the matching production SUBI4ST store and INTELLECT-4 `tokenizer.json` for the controller. See [model files](#model-files) and the [store format](https://github.com/HarleyCoops/Substrate/blob/28a9411c5a0e71e7df59be61d52367c245282cad/08-intellect4-pi5/store/FORMAT.md). The release pins are in `common.py` and `harness.py`. The packager reads only the store header and manifest; the archive contains the fingerprints, not the model tensors.
4. Supply two published private Prime volumes you control. Both mount read-only. Put the verified `intellect-4-i4-iq1s-q8.gguf` at `final/intellect-4-i4-iq1s-q8.gguf` on the weights volume. Supply the [pinned instrumented daemon](cuda/#use-the-binary-with-outpost) as a local file via profile `daemon` or `OUTPOST_DAEMON`. The controller verifies it before rental and bundles it, so an old binary on the engine volume cannot take its place. For a volume-only install, omit the local path, publish the same binary at `bin/i4-gpu-daemon-sm120` on the engine volume and export its trusted `OUTPOST_ENGINE_SHA256` on both controller and live clients. Only the GPU can verify a mounted binary after allocation.
5. Copy `profile.example.json` into `~/.config/substrate-outpost/profile.json`, replace all placeholders and restrict permissions to your account. `OUTPOST_PROFILE` overrides the file. `OUTPOST_STATE` overrides `~/.local/state/substrate-outpost` (use a private directory outside Git). Keep the same values across terminals. Use absolute file paths, not `~` inside JSON. Set optional `worker` in the profile, or `OUTPOST_WORKER`, to choose the Prime sandbox name. The default remains `substrate-outpost`.
6. Run `./outpost start` first. The no-spend preflight checks the archive, private volume metadata and capacity. The exact mounted contents, CUDA compatibility and device placement are only checked during a paid run.

The paid profile requests 8 vCPUs, 48 GiB RAM, 512 GiB of local disk by default for full capture and one RTX PRO 6000 in the CUDA 12.8.1 Ubuntu 24.04 development image. Check [current pricing and spot terms](https://docs.primeintellect.ai/sandboxes/gpus) before launch. Availability is not a reservation. Keep the supervisor running, e.g. in tmux. Use `./outpost stop` for early release. If interrupted, inspect the specific ID in the current lease directory and confirm termination with `prime --plain sandbox list`. Never assume closing your client stopped billing.

## Recording

New launches default to `"observability": {"mode": "full"}`. Use `./outpost status` to confirm `capture_mode` is `full`, `vector_archive` is true and the qualification matched routes and tokens. Wait for the archive's committed counts to advance. Full capture extends Prime Agent's outer process timeout to one hour per request while preserving the model's generation limits. Allow time for qualification and synchronization.

The worker disk is temporary. Save a private filesystem checkpoint before stopping if you need the numerical archive, or configure [dedicated observation volumes](OBSERVATIONS.md). Automatic session backups and optional Hub sync cover different data. For routing only, explicitly set `"observability": {"mode": "routes"}`. This retains the 110 GiB disk setting and skips the vector recorder.

[Set up automatic recording](RECORDING.md) before preflight. Set `trace_repo` in the profile to your own private Hub dataset and sign in with `hf auth login` on the controller. Leave that field empty to capture locally only. New leases reserve the final three minutes for checkpointing and release.

## Operations

The launcher records the UTC cutoff, sandbox ID and archive fingerprint locally. `status` reports provider state and, after initialization, live worker state. An idle workstation is ready for new prompts, not working on a background objective. `sync` includes `work/` and `sessions/` only; the temporary provider configuration and credentials are excluded. Checkpoint archives are private plaintext. Repository import and checkpoint sizes are bounded at 1 GiB and 30,000 entries. Large workspaces can be slow to sync. Save important files with `fetch` before the cutoff.

If an `ask` times out, the request may still be queued or running. Check `status`, inspect the private request result and try `sync` before submitting it again. A rejected tool frame can follow earlier successful work in the same request. The supervisor never replaces a preempted GPU on its own.

The controller's `clone` fetches the public default branch into an isolated temporary directory, compares its SHA, then transfers a plain archive. Git uses the controller's HTTPS proxy, proxy exclusions and CA certificate settings. It does not inherit the user's Git configuration, credential helpers or tokens. No Git credentials or proxy settings go into the snapshot. Changes to the upstream repository do not update the imported files.

For chat and on-host Git, rebuild older runtime bundles with `./bootstrap` in a fresh directory and update the runtime and tokenizer wheel paths in your profile. The worker imports Dulwich from the pinned kernel dependencies. To restrict outbound connections before selecting `--tools workspacealberta`, use `./outpost network workspacealberta`. This step applies the two-domain policy to the sandbox. Chat does not enable network access itself. Inspect the worker status for `"chat": 1` before connecting. In the GPU sandbox, `cd /workspace/outpost` and run `./chat NAME` or `./chat NAME --tools workspacealberta`.
