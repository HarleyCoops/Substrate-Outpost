# Build the Outpost CUDA daemon for Blackwell or Hopper

One Linux x86-64 process loads the INTELLECT-4 GGUF and accepts token IDs over stdin. It runs greedy decoding and can record the six expert IDs selected at each of 43 layers. The default deployment target is a **96 GB NVIDIA RTX PRO 6000 Blackwell**, compute capability 12.0. The default build emits SM120 machine code. The BFCL pilot also supports SM90 for an H100.

The [expert recorder](../OBSERVATIONS.md) starts with the standard worker. It uses `--observe`, a bounded live feed and private numerical files. Every full launch checks token and route parity with fusion and CUDA graphs disabled.

## What came from the deployment

- [The graph patch](patch_llama_gpu.py) now adds a lookup for sequence and position to the [original deployment patch](https://github.com/HarleyCoops/Substrate-Outpost/blob/8d66500/cuda/patch_llama_gpu.py). It inserts route capture and optional router score capture into the [pinned llama.cpp graph](https://github.com/ggml-org/llama.cpp/tree/165d8a2fefaffe02335ca2c98a225c6b1158b04a). Upstream ggml supplies the CUDA kernels.
- [The C++ daemon](gpu_trace_daemon.cpp) is a **reconstruction** of the executable's interface. Both archived copies of its original C++ file were empty. The historical binary survived. The comparison below used the source before the observation changes. The [build script](build.sh) describes how we built this version.
- [The smoke test](smoke.py) and [recorded output](reference.txt) let you check the comparison. No private agent messages are needed. The test starts a new process and uses fixed token IDs.

| SHA-256 | Artifact |
| --- | --- |
| `fbb665905db40c8c8d96b854754f84d1a46788a6f62258c1a4743c6bf5eec82d` | Deployed graph patch |
| `b38df711afe9075aece71fb70155a01c1f58beacc4c3cf1f01e910bcb64a755f` | Historical executable, explicit routes-only use |
| `f71186bb1f9b327f9767c71288417a2a547eed9434f20f5476347074bfca805f` | Qualified SM120 observer, default Outpost pin |
| `6c347866077c8a41a5d3f4d5d5b4bcef7a4281bfe44922f4ac5d7dee37714823` | Pre-observation public executable in the comparison |
| `7a2330e2df0c3d98a6315be7813d11bcd793e8f86d75f5a8c78824b2c3989ff6` | Mixed IQ1_S/IQ2_XXS/Q8_0 GGUF, 67,893,579,968 bytes |

Compiler versions and build paths can change binary hashes. Pin your own reviewed artifact.

## Build from a clean checkout

Run from the Outpost root. The build needs Git, tar, Python 3, a C++17 compiler, CUDA Toolkit, CMake and Ninja. We used Ubuntu 24.04, GCC 13.3, nvcc 12.8.93, CMake 3.31.6 and Ninja 1.11.1. The CUDA image used for the deployment is `nvidia/cuda:12.8.1-devel-ubuntu24.04`. A build needs no model, GPU rental or Prime credentials.

```bash
./cuda/build.sh
(cd cuda/out && sha256sum -c i4-gpu-daemon-sm120.sha256)
```

For an H100 use a separate build directory and request the Hopper instruction set. Blackwell remains the default target.

```bash
CUDA_ARCH=90 ./cuda/build.sh cuda/out-sm90
(cd cuda/out-sm90 && sha256sum -c i4-gpu-daemon-sm90.sha256)
python3 cuda/qualify.py cuda/out-sm90/i4-gpu-daemon-sm90 "$MODEL"
```

Set `MODEL` to the pinned GGUF before qualification. The probe checks token IDs and expert routes on one GPU under three recording modes. Record the GPU model, binary hash and CUDA flags alongside the result. Comparing two different GPUs requires a separate test.

For a container build on an x86-64 host with Docker, use a fresh output directory. This example installs build dependencies inside the container.

```bash
docker run --rm -v "$PWD:/src:ro" -v "$PWD/cuda/out:/out" \
  nvidia/cuda:12.8.1-devel-ubuntu24.04 bash -ec '
    apt-get update
    apt-get install -y --no-install-recommends ca-certificates git build-essential python3 cmake ninja-build
    /src/cuda/build.sh /out
  '
```

The script archives commit `165d8a2fefaffe02335ca2c98a225c6b1158b04a` into a new directory, applies the patch and registers only the daemon tool. It enables CUDA graphs and disables NCCL, native CPU targeting and shared llama libraries. The executable still needs the CUDA runtime, driver and system libraries. Reduce `JOBS` from seven if host memory is tight.

For an offline build, supply an absolute `LLAMA_CPP_REPO` path to a Git repository containing the pinned commit. Alternatively, run `./cuda/build.sh /tmp/i4 prepare` on a connected computer. Transfer the resulting `upstream/` directory and `revision` file to the same layout on the build host along with this checkout. Run `./cuda/build.sh /tmp/i4 compile`. Use a fresh directory after changing the patch or daemon.

## Repeat the comparison

Set `MODEL` to your local copy of `intellect-4-i4-iq1s-q8.gguf`. Use Python 3.12. The smoke test creates temporary trace files and prints token IDs and checksums. Set aside capacity for a separate process. Do not run two full copies on one 96 GB card.

```bash
export MODEL=/path/to/intellect-4-i4-iq1s-q8.gguf
echo "7a2330e2df0c3d98a6315be7813d11bcd793e8f86d75f5a8c78824b2c3989ff6  $MODEL" | sha256sum -c -
python3 cuda/smoke.py cuda/out/i4-gpu-daemon-sm120 "$MODEL" --partial 12 > cuda/out/result.txt
diff -u cuda/reference.txt cuda/out/result.txt
```

On 30 December 2026, we ran the historical and public executables sequentially on the same Blackwell host. Each used the full GGUF, 12 of 44 layers offloaded, memory mapping for the remaining weights, four slots, 2,048 total context tokens, batch and microbatch 64, four threads and F32 KV. This left room for the original full-GPU Outpost to stay online. The output files were identical.

| Probe | What matched |
| --- | --- |
| One generation and four concurrent sequences | All 15 sampled IDs and the expected forward counts |
| Five-position replay | Five argmax predictions, 1,290 expert IDs and 51,200 float32 router scores |
| Wow! signal completion | All 12 sampled IDs and all 5,160 expert IDs across 20 forwarded positions |

The route digests cover expert bytes in forward order, excluding timestamps and padding. The score digest covers the raw floats. A different GPU placement, kernel or batch shape can change the numerical results. These probes establish agreement for these cases only.

To test full GPU placement on an otherwise free card, omit `--partial`. The command below uses the [worker's](../engine.py) deployment settings. The full-GPU result for the reconstructed daemon remains unverified.

```bash
python3 cuda/smoke.py cuda/out/i4-gpu-daemon-sm120 "$MODEL" 2>cuda/out/load.log
grep -F 'offloaded 44/44 layers to GPU' cuda/out/load.log
```

## Use the binary with Outpost

Use `OUTPOST_DAEMON` or the profile’s `daemon` field for a controller-local binary. The release pin also permits an installed copy at `~/.local/share/substrate-outpost/bin/i4-gpu-daemon-sm120`. A bundled file takes priority over the engine volume. Alternatively, mount your instrumented executable as `bin/i4-gpu-daemon-sm120` on the private engine volume and export its trusted digest. Give each live client the same pin.

```bash
export OUTPOST_DAEMON="$PWD/cuda/out/i4-gpu-daemon-sm120"
export OUTPOST_ENGINE_SHA256="$(sha256sum cuda/out/i4-gpu-daemon-sm120 | cut -d' ' -f1)"
./outpost start
```

Follow [deployment setup](../SETUP.md#launch-a-new-worker) for the model, tokenizer, SUBI4ST manifest and Prime Agent. The preflight checks the configuration without renting. On launch the worker verifies the binary before execution, checks the model and all 34,223 slices and requires full CUDA placement. The partial diagnostic cannot satisfy the worker's placement check. With the variable unset the historical fingerprint applies. Never derive the trusted pin from the remote worker being checked.

## Read the protocol

The full deployment command runs from the worker directory after staging and qualification.

```bash
./daemon --observe -m model.gguf -ngl 999 --no-mmap --kv-type f32 \
  -c 32768 -b 512 -ub 512 --n-seq-max 4 -t 8
```

Wait for a JSON `ready` banner. Send one JSON object per line and read one reply. Diagnostics go to stderr. This is a trusted process interface. The caller chooses output paths, so keep stdin private and use a scratch directory. For an isolated trace, send these lines to a freshly started daemon.

```jsonl
{"cmd":"set_tracing","enabled":true}
{"cmd":"generate","seq_id":0,"pos_start":0,"clear_seq":true,"prompt_tokens":[0,671,84788,3,6323,515,1257,15756,377],"max_new_tokens":12,"ignore_eos":true,"trace_out":"wow.bin","trace_format":"bin"}
{"cmd":"quit"}
```

The nine prompt tokens include BOS. The last prompt position, index 8, predicts the first generated token. Position 10 predicts the third. The final sampled token has yet to be fed back into the graph, so there are 20 records. Read the six IDs for layer 42 with Python.

```python
import struct
from pathlib import Path

record = struct.Struct("<iiiiQ258s6x")
seq, pos, batch, offset, time_ns, ids = record.unpack_from(
    Path("wow.bin").read_bytes(), 10 * record.size
)
assert (seq, pos) == (0, 10)
print(list(ids[42 * 6 : 43 * 6]))
```

- `generate_concurrent` takes a `sessions` array. Each session uses its own sequence ID, prompt and limit. After prefill the daemon advances each unfinished sequence by one token per decode step. [The scheduler](../batches.py) groups ready requests.
- `clear_seq` accepts one sequence ID or `-1` for all. To continue a cached sequence use `clear_seq: false`, the returned `pos_end` as `pos_start` and include the last sampled token in the next input. Outpost normally clears KV between batches.
- `replay_positions` takes `tokens`, optional `chunk_size` and `all_logits_argmax`. With tracing enabled, `scores_out` saves float32 selection scores shaped `[positions, 40, 256]` for learned layers 3–42. Layers 0–2 use hash routing. Scores are limited to 1,024 positions.
- `trace_format` can be `bin` or `csv`. Binary records are 288 bytes on this target. For concurrent requests, use sequence ID and position to identify the row. CSV rows contain layer, batch length, token offset and six IDs. Use binary for multi-session analysis. The route buffer holds up to 65,536 positions. Each request resets its counters. `reset_trace_counters` also clears pending entries.

Outpost enables expert tracing during ordinary chat. The [interaction recorder](../RECORDING.md#live-interpretability) joins CUDA records to tool calls and results. Neither kind of record establishes that changing an expert would change an answer.

## Licensing

Outpost code uses the [MIT license](../LICENSE). The build fetches llama.cpp under the [ggml authors' MIT license](LICENSE.llama.cpp) and uses its vendored [nlohmann/json](https://github.com/nlohmann/json/blob/v3.12.0/LICENSE.MIT). Preserve those notices when redistributing builds. CUDA, the model, the tokenizer and Prime Agent have their own terms. This directory contains source, build instructions and diagnostic output only.
