# Watch INTELLECT-4 choose and use tools

The five-scenario pilot uses [BFCL v3 multi-turn base](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/blob/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda/BFCL_v3_multi_turn_base.json) as a source of requests and simulated environments. The first five rows contain 18 user turns. Outpost records the agent's own choices, errors, tool results and subsequent predictions. An executed tool call only proves that the simulator received the request. This experiment does not report an official BFCL score.

Each scenario gets its own native Prime Agent session. The controller sends one user turn, waits for the agent to finish, and resumes that session for the next turn. The worker receives only the initial world, public schemas of the involved classes and the current request with its conversation history. Reference solutions and future requests remain outside the model context.

INTELLECT-4 generates named function calls. Prime Agent executes them through its Python tool using a fixed adapter and opaque call IDs. The adapter dispatches JSON arguments only to the corresponding simulator methods. The filesystem, ticket service and social account are all simulated. A per-session journal preserves state and handles duplicate deliveries by ID. Outpost records the original function frame and links it to execution and feedback by call ID.

## What to watch

The live view shows recent simulator calls, the latest forward position, expert IDs in every layer and details of one selected layer. Prompt processing advances in batches. Prediction statistics appear when generation begins. A saved sample always carries the status it had at capture time.

For every new forward position, Outpost records six routed experts, the shared expert's contribution, expert stage statistics, FFN direction and residual outputs across 43 layers. The 40 learned layers also have 256 routing scores, logits, transforms and bias values. For every sampled prediction it saves all 129,280 FP32 vocabulary logits and the raw expert tensors at all layers. Cached positions link to earlier packets. A reused KV prefix adds no new computations for those positions.

The controller compares the prediction of the first function-name token with the first prediction after the result. Its local file `outpost-measurements.json` includes learned expert overlap, layer 42 FFN and residual cosine similarity, log probability, entropy, rank margin, per-expert contribution and peak SwiGLU channel. Several calls issued together can share the same feedback prediction. The two positions have different inputs. Changes across them are observational and do not isolate the effect of the tool result. A controlled replay would be a separate experiment.

## Reproduce the pilot

Start with a working native-live [profile and runtime](SETUP.md). Use a separate private state directory for this rental. Fetch the pinned task file and Berkeley simulator sources on the controller.

```bash
mkdir -p "$HOME/bfcl-v3"
cd "$HOME/bfcl-v3"
curl -fL https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda/BFCL_v3_multi_turn_base.json -o BFCL_v3_multi_turn_base.json
git init -q gorilla
git -C gorilla fetch --depth=1 https://github.com/ShishirPatil/gorilla.git cd9429ccf3d4d04156affe883c495b3b047e6b64
git -C gorilla checkout FETCH_HEAD -- berkeley-function-call-leaderboard/bfcl_eval
```

Build the [CUDA daemon on main](https://github.com/HarleyCoops/Substrate-Outpost/tree/main/cuda) for the requested card. Set the following fields in a copy of your native profile. Use absolute paths for `bfcl`. Omit the large-volume `observability` block for this pilot.

```json
{
  "name": "Substrate v4",
  "gpu_type": "H100_80GB",
  "spot": true,
  "slots": 1,
  "context": 24576,
  "max_tokens": 1024,
  "thinking": "low",
  "subagent_effort": "off",
  "bfcl": {
    "data": "/path/to/bfcl-v3",
    "source": "/path/to/bfcl-v3/gorilla/berkeley-function-call-leaderboard/bfcl_eval",
    "cuda": "/path/to/main/cuda",
    "daemon": "/path/to/main/cuda/out-sm90/i4-gpu-daemon-sm90"
  }
}
```

For Blackwell use `RTX_PRO_6000` and the SM120 executable. Both builds run a short same-device comparison before accepting tasks. The pilot allows up to 20 model passes per user turn and a 40-minute turn timeout. A worker interruption leaves the current turn incomplete.

From the native-live root, use the same environment and controller Python in each terminal.

```bash
export OUTPOST_NAME="Substrate v4"
export OUTPOST_PROFILE="$HOME/bfcl-v3/profile.json"
export OUTPOST_STATE="$HOME/bfcl-v3/leases"
export OUTPOST_ENGINE_SHA256="$(sha256sum /path/to/daemon | cut -d' ' -f1)"
export OUTPOST_PYTHON=/path/to/controller/python
./outpost start
```

The preceding command runs preflight only. The next command rents one GPU for a maximum of five hours. Leave that supervisor running.

```bash
./outpost start --rent-five-hours
```

Once the allocation is recorded, launch these commands from another terminal with the same exports.

```bash
"$OUTPOST_PYTHON" -Bu bfcl_archive.py &
"$OUTPOST_PYTHON" -Bu bfcl_pilot.py sample &
"$OUTPOST_PYTHON" -Bu bfcl_pilot.py run &
"$OUTPOST_PYTHON" -Bu bfcl_pilot.py watch --layer 42
```

Once a tool result has reached a later prediction, run `"$OUTPOST_PYTHON" -Bu bfcl_pilot.py calls` on the controller. This reads compact observations from disk and remains available after worker release.

The pilot writes `bfcl-archive/<run>` on the 512 GB worker disk. The controller keeps compact local samples, measurement summaries and a request ticket per turn. The standard lease collector can publish private events and routing packets. Raw vectors and vocabulary logits remain in the private Prime filesystem archive. [Filesystem checkpoints](https://docs.primeintellect.ai/sandboxes/checkpoints) incur separate storage charges. Recovery checkpoints expire after 24 hours. The final checkpoint has no expiry and excludes mounted weight volumes.

The archive process requests a graceful stop after all 18 turns, a durable final checkpoint and matching collector counts. Watch the supervisor for the final collection and release. If the agent or archive process fails, inspect the logs before the hard stop. Spot preemption can lose records since the last durable checkpoint. The watcher can show the latest local sample after release. Neither a sample nor a partial file constitutes a complete generation.
