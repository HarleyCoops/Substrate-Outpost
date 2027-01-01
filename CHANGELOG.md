# Release notes

## 2027-01-01 · Full capture by default

The standard worker records router weights, prediction probabilities, expert activations and residuals on its own disk. The default disk is 512 GiB. Preserve the private numerical files before release. See [capture modes and retention](OBSERVATIONS.md#full-capture-on-the-worker).

## 2027-01-01 · Quantized GGUF identity

Setup now names the exact INTELLECT-4 file Outpost loads: `intellect-4-i4-iq1s-q8.gguf`, with its byte size and SHA-256. The public SUBI4ST store remains the controller manifest. The BF16 GGUF archive remains the calibration source. [Model files](SETUP.md#model-files)

Operators can set profile `worker` or `OUTPOST_WORKER` to choose the Prime sandbox name. The live client reads that name from the profile when present. The default remains `substrate-outpost`.

## 2026-12-31 · Automatic lease recording

Paid launches now start an event collector, sync metadata to the configured private Hub dataset and checkpoint all sessions before release. [Setup and recovery](RECORDING.md)

## 2026-12-30 · Blackwell CUDA source

[Build the SM120 daemon](cuda/) and replay the Wow! signal test. This release pairs the recovered Substrate graph patch with a reconstructed daemon. The comparison ran with 12 layers offloaded. The original full-GPU deployment keeps its existing binary pin. Use `OUTPOST_ENGINE_SHA256` to pin a self-built executable. The worker supports four concurrent sequences, workspace chat and an opt-in Git and MCP profile.

## 2026-12-30 · SSH chat and YOLO collection

Run `outpost chat [SESSION]` inside the sandbox to talk to the resident model through Prime Agent. Reopening a session retrieves pending work after a disconnect. New worker bundles include the client. [Install it on an existing worker](EXAMPLES.md#chat-inside-an-existing-sandbox) without restarting inference.

The controller supports explicit YOLO selection. A [single trace watcher](TRAJECTORIES.md#include-ssh-chats-on-yolo) can follow both workers and publish one private dataset. Training approval remains per example.

## 2026-12-30 · Trajectory collection

Added `outpost-traces` for controller-side backfill, continuous collection, cached Codex decisions, reviewed training examples and private Hugging Face snapshots. See the [collection guide](TRAJECTORIES.md) for the data boundaries and commands. No worker restart is required.

## 2026-12-30 · Connect to a running Outpost

### What changed

- [`32f6c23`](https://github.com/HarleyCoops/Substrate-Outpost/commit/32f6c2349b648bc86ec5dff85f66234fa3e9ea8d) adds `./outpost-live`. A second controller can submit jobs to a single running personal Outpost without taking over its timer, starting another GPU or stopping the worker. The client verifies the reported model, daemon and agent fingerprints. A difference in worker Python files produces a warning.
- The controller accepts the network policy already set in Prime. Previously, a nonempty allowlist prevented even a status check through the second controller. **New leases request unrestricted outbound access.** Existing leases retain their settings. The model provider remains on loopback. The bundled Python tool keeps its existing limits.
- Public repository imports honor the controller's HTTPS proxy and CA settings. The isolated Git process still checks the requested commit before transferring a snapshot.
- [`978c77b`](https://github.com/HarleyCoops/Substrate-Outpost/commit/978c77b3f914d0c28a61c3c751750f342339c279) handles a Prime gateway race. A completed request can have a result file visible to the worker before the gateway can download it. The controller retries that download after 0.5, 1 and 2 seconds. It submits the original job only once. Persistent download failures still surface.

### Apply the update

Run the following from a clean checkout on the computer that will submit work. Keep the original lease supervisor running.

```bash
git pull --ff-only origin main
git rev-parse --short HEAD
./outpost-live status
```

The next CLI invocation loads the updated controller. These changes do not require a worker restart, a model reload or another rental. A supervisor already running on a different computer continues to use its loaded code until it exits. Update that checkout before the next launch.

To check the connection, follow the [calculation and file retrieval example](EXAMPLES.md#1-run-python-and-check-the-receipt). A live check exercised session reuse, a three-byte file download and a checksum-verified checkpoint. Automated tests also cover ambiguous workers, mismatched runtime fingerprints, existing network policies and transient or persistent download failures.

If a model response fails with `not a complete single turn`, the worker rejected an incomplete generation. File download retries cannot repair that response. Check session state before asking again, especially if an earlier tool call may have written a file.
