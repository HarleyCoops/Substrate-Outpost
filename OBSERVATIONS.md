# Can the same tool call travel through different experts and still point the same way?

This experiment compares consecutive calls with identical tool names, arguments, recorded outcomes and emitted token IDs. For each aligned predictor position it compares selected expert sets across all 43 layers. It also compares the combined feed-forward output and four-stream residual after a chosen layer. A high residual cosine could reflect a large inherited residual, so inspect the feed-forward cosine, energy and cancellation together. Correlation alone cannot identify a causal expert.

**Status** · On a 96 GB RTX PRO 6000 Blackwell the short probe matched generated tokens and routed IDs across all three modes with CUDA fusion and graph replay disabled. With the backend defaults, the tokens matched and routes diverged. Existing deployments and old traces are unchanged. The main controller's lease remains five hours.

## Watch a worker during inference

Observation belongs to the worker. All sessions, benchmark jobs and tool calls that use the resident daemon share the same measurement path. The live display needs no extra volume. Rebuild and [qualify the new daemon](#qualify-before-the-benchmark) first, install it in a private engine volume and pin its digest. A historical binary can only show the last completed routing packet. Check the worker's `observation_mode` and `vector_archive` fields before interpreting a run.

From the controller of a running Outpost, open a terminal and leave the observer attached.

```bash
./outpost watch --slot 0 --layer 42
```

Use a second terminal to run the [GSM8K pilot](gsm8k.py). It uses the same agent queue as chat. It does not launch a GPU.

```bash
./outpost gsm8k --count 3
```

The controller verifies [OpenAI’s pinned test split](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data). Each problem gets a fresh session and a prompt asking the agent to check arithmetic with Python. The model can answer without using a tool. The controller holds the reference solutions and checks only the last line for an integer, optionally prefixed by `####`. It records tool success, exact answer correctness, elapsed time and the generation IDs separately in the private `experiments/gsm-*/pilot.json` file. Use `--file test.jsonl` for offline operation. Use `--offset 3 --count 3` for the next three test rows. A small consecutive sample measures the setup and gives no estimate of full benchmark accuracy.

For a connection from a second controller use `./outpost-live watch` or `./outpost-live gsm8k`. In an SSH session on a new main worker use `outpost watch`. The native harness port is on [native-live](https://github.com/HarleyCoops/Substrate-Outpost/tree/native-live).

### Reading the live measurements

* The worker keeps a private circular buffer of 256 forward positions per slot. A new generation starts a new view. With four slots the frames occupy at most 20 MiB plus filesystem overhead. Each synchronized forward publishes real positions. Polling shows samples, so fast tokens can pass between refreshes. Prefill updates at chunk boundaries.
* The display shows six routed IDs per layer. Brightness tracks each weighted output's magnitude relative to the strongest routed expert in that layer. `H` marks hash routing and `L` learned routing. The selected layer expands to five stage energies for all six experts plus the shared expert, the largest absolute SwiGLU channel and its fraction of squared magnitude. The view includes the input, residuals, cancellation, rank gap and sampled prediction statistics when available.
* `./outpost watch --slot 0 --layer 42 --back 1 --once` reads the preceding position. `--json --once` includes all layers, mixture weights, channel concentration and seven absolute-magnitude bins per SwiGLU vector. The bins are zero, (0,0.001), [0.001,0.01), [0.01,0.1), [0.1,1), [1,10) and [10,∞). The live view omits token content and tool arguments. Use the recorded events for complete tool results and the exact predictor span.
* The live feed reads intermediate tensors back to the worker CPU. It measures selected stages rather than recording every multiply. Capture may slow the agent or change kernel fusion. A failed observation reports a gap. The normal routing recorder continues independently. To compare exact directions across generations, enable the archive below.

## Storage plan for the optional vector archive

Merge [this profile fragment](profile.observations.example.json) into a **copy** of your [normal launch profile](SETUP.md). The default profile continues to capture standard routes. The experiment uses three dedicated private writable disks alongside the two existing read-only volumes for the model and engine. The controller checks owner, privacy, nominal capacity and a new daemon pin before renting. After mounting, the worker checks distinct devices and free space before starting inference. The controller does not create or grow storage.

| Disk | Size | Mount |
| --- | ---: | --- |
| outpost-obs-01 | 8,192 GiB | /observations0 |
| outpost-obs-02 | 8,192 GiB | /observations1 |
| outpost-obs-03 | 8,192 GiB | /observations2 |

[Prime sandbox volumes](https://docs.primeintellect.ai/sandboxes/volumes) have a 10 TiB maximum per volume. Three 8 TiB disks give 26.39 decimal TB nominal. Account quotas, simultaneous attachment and available space must be confirmed on Prime. For operators provisioning the proposed disks, these commands create storage and may incur charges.

```bash
for n in 01 02 03; do
    prime sandbox volumes create "outpost-obs-$n" --size-gb 8192
done
```

Each daemon batch writes to the disk with the most free space. The recorder budgets 25,000,000,000,000 bytes for the run's observation streams, with 8 GiB reserved per disk and additional headroom for route copies and manifests. It checks space every 8 MiB and at batch boundaries. If an observation fails, standard route capture continues and the worker increments the skipped count. Only batches with a completed JSON manifest should enter an analysis.

At 2,175,221 forward positions, the continuous layer records alone would take **8.22 TB** (3,777,376 bytes per position). Add token predictions, manifests and route packets. Each extra raw layer costs 598,036 bytes per position, plus 517,140 bytes for full FP32 logits per sampled position in a window. Saving all layers and logits at every position would take about 65.28 TB at that scale.

The sample profile stores raw layer 42 in slot 0 at absolute positions [0,16). If the last two complete action frames in a prompt are identical, the first matching slot in that batch takes priority. It keeps layer 42 and vocabulary logits for the next generation starting at the final prompt position. The trigger looks at tokens still in the prompt and can miss truncated or cached history. The analysis independently checks the results. Set either layer to -1 for all layers. Omit the corresponding setting to disable that trigger.

## Qualify before the benchmark

[Build the updated daemon](cuda/README.md) and run on a free 96 GB Blackwell with the pinned GGUF. The probe runs baseline, live and live-plus-archive processes sequentially, checks each slot's tokens and all selected IDs, and verifies row coverage and score consistency. It compares median generation RPC wall times after a warmup. Use the same disk type for the probe and production by setting TMPDIR. The probe needs no Prime credentials.

```bash
python3 cuda/qualify.py cuda/out/i4-gpu-daemon-sm120 "$MODEL"
```

The probe and the controller use `GGML_CUDA_DISABLE_FUSION=1` and `GGML_CUDA_DISABLE_GRAPHS=1` for the instrumented build. Use `--backend-defaults` only to measure the alternate execution mode. The callback synchronizes graph nodes and copies tensors to the host. This can break fusion, change rounding and substantially slow inference. Stop on any parity or coverage failure. Even a passing short probe needs a representative long-context pilot to estimate sustained throughput and checkpoint latency. The probe excludes the controller's post-generation hashing and publication time.

Place the reviewed binary in a separate private engine volume at `bin/i4-gpu-daemon-sm120`. Set the copied profile's `engine` to that volume. Export the reviewed digest on controller and clients. Run the normal preflight without the paid flag.

```bash
export OUTPOST_PROFILE="$HOME/.config/substrate-outpost/profile.observations.json"
export OUTPOST_ENGINE_SHA256="$(sha256sum cuda/out/i4-gpu-daemon-sm120 | cut -d' ' -f1)"
./outpost start
```

Use [the normal launch procedure](SETUP.md) after qualification. Check `./outpost status` for the run ID, completed and skipped batches, byte count and checkpoint receipts. The controller requests private volume checkpoints every ten minutes while ready or busy, tracks outstanding merges and drains early for final publication. There is no cross-volume atomic snapshot. Spot eviction, checkpoint failures or a slow merge at the hard stop can lose unpublished writes. Check `volume-checkpoints.json` for each durable ID and final status. Use one writer per volume. Avoid syncing a live writer.

## Read an experiment

The new files stay in the private volume directories under a random run ID. They contain model data, so restrict access. They are outside the Hugging Face and Prime Traces publisher. The existing controller event database still carries the tool outcomes and token spans. For analysis, mount the three published versions read-only and provide the matching controller database. The reader verifies SHA-256 over the full batch, which can be expensive.

```bash
python3 observe.py /observations0/"$RUN"/"$BATCH".obs --slot 0 --pos 4 --layer 42
python3 observe.py "$LEASE/events.sqlite3" --layer 42 \
  --roots /observations{0,1,2}/"$RUN"
```

Add `--grades DIRECTORY` to join compatible MBPP result files by generation ID. Missing judgments and missing numerical evidence stay null. A completed tool or a successful stop is insufficient to award a pass. The comparison prints aggregate metrics and IDs, omitting argument and response text. Frame log probability sums untempered model log probabilities along the observed exact frame given its prefix. Equivalent actions and counterfactuals after divergence would require separate scoring. Token offsets use the position that predicted each token. The unframed prefix count is a length proxy only.

## I4OBS001 layout

Each JSON manifest links a batch to the model, daemon, generation IDs, positions, stop reasons, timing, NVML counter samples and checksums. The sibling `.routes` contains the original 288-byte records. Join by batch, sequence slot and absolute KV position. The `.obs` starts with eight ASCII bytes `I4OBS001`, then a little-endian header of five signed int32 values (kind, slot, predictor position, layer, payload byte count) followed by each payload. The [reader](observe.py) exposes a streaming frame selector.

| Kind | Contents |
| --- | --- |
| 1 | Six mixture weights. Layers 3–42 also include 256 raw logits, transformed values, bias, ranking scores and the sixth–seventh margin. All layers include clamp limits, input statistics, seven sets of stage statistics, 21 pair cosines and interaction metrics. |
| 2 | JSON per sampled token with selected ID and log probability, five alternatives, entropy in nats, logit margin, stop mass and logical context occupancy. |
| 3 | Windowed FP32 vectors in order of normalized input, reduced residual, four-stream before and after, routed sum, total FFN output, then gate, up, clamped SwiGLU, down and weighted output per expert. |
| 4 | Windowed full FP32 vocabulary logits for sampled positions. |
| 5 and 6 | Continuous FP32 total FFN output and post-layer four-stream residual. |

The packet order identifies the six routed experts. The shared expert is seventh with unit weight. Statistics include sum of squares, RMS, absolute peak, concentration (sum of squared energy shares), exact zero fraction, gate or up clipping fraction and seven magnitude-bin counts. Cross terms sum positive and negative values of twice the dot product separately. Undefined cosines decode as null.

The device counters cover the whole generation RPC, including prefill and concurrent sessions. Missing or decreasing energy counters yield null. Logical KV occupancy excludes allocator overhead. For a separate Nsight Systems SQLite export, `python3 observe.py profile.sqlite --kernels` sums CUPTI kernel durations per device across the export. Overlapping kernels count separately. No profiler or weight intervention runs automatically.

## Offline checks

Run `python3 -m unittest discover` with the controller dependencies installed. To exercise the numerical writer on synthetic tensors with no GPU or model, use the headers from a prepared source tree.

```bash
u=cuda/out/upstream
tmp=$(mktemp -d)
g++ -std=c++17 -ffunction-sections -fdata-sections -Wl,--gc-sections \
  -I"$u/include" -I"$u/ggml/include" -I"$u/vendor" \
  cuda/test_observe.cpp -o "$tmp/check"
"$tmp/check" "$tmp/fixture.obs"
```
