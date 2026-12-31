# Can an agent learn from a failing test?

This is an observation and repair benchmark for the native Prime Agent harness running INTELLECT-4 on one RTX PRO 6000 Blackwell. The controller tests code independently. The agent can revise a program within the same conversation. The model weights stay fixed.

## What we measured first

The first seven [sanitized MBPP validation problems](https://huggingface.co/datasets/google-research-datasets/mbpp/tree/4bb6404fdc6cacfda99d4ac4205087b89d32030c/sanitized) in file order, IDs 554 through 560, passed **21 of 21 assertions on the first submitted solution**. These seven tasks used 5,460 generated tokens and 511.324 seconds of agent request time, including controller communication. They produced 20 tool calls and 20 linked results across 87,548 forward positions. Six selections at each of 43 layers yield 22,587,384 selected expert IDs. These counts exclude a separate arithmetic check. We verified sampled packet bytes against both the private Hugging Face repository and Prime Traces. Router score vectors were unavailable for this sample.

This small pilot demonstrates the recording path. It gives no estimate of repair success yet. The test split remains a separate evaluation. Report incomplete tasks and the denominator alongside every score.

## Protocol

1. Use Google Research MBPP commit `4bb6404fdc6cacfda99d4ac4205087b89d32030c`, sanitized validation (43 problems, 129 assertions) followed by sanitized test (257 problems, 776 assertions). The controller reads only prompts, IDs, test imports and assertions. It never sends reference solutions.
2. Create a fresh workspace and conversation per problem. Give the model the problem and the first assertion to specify the interface. Ask it to write `solution.py` and try the example. Each submitted file counts as one attempt, even if the harness tried several tools within that turn.
3. Run every assertion in a fresh Bubblewrap namespace on the controller. The child sees a minimal Python installation, no network, no controller home, no credentials and a small temporary filesystem. CPU, memory, process, output and time limits apply. The native agent itself has network access on the GPU. It is instructed to avoid external answers. The source benchmark is public and could occur in training data.
4. Reserve the last assertion for scoring only. Never send it or its result back to the model. Show failures on the other assertions and allow up to two further turns in the same session. Stop when the development assertions pass or the third attempt completes. A hidden-only failure therefore stays a failure. Both first and final success require every assertion. A tool error and a failed test are different events.
5. Compare the failed and repaired programs, prompts, tool frames and measured routes. Expert IDs describe selections. They cannot establish the internal cause of an error. That would require matched replay, a controlled intervention and a regression check on unseen problems.

## Running it

Use the [native branch](https://github.com/HarleyCoops/Substrate-Outpost/tree/yolo-native-harness), Linux, Bubblewrap, util-linux and system Python 3.13. Follow [setup](SETUP.md) and [recording](RECORDING.md). Install the recorder and Prime Traces requirements plus `pyarrow==27.0.0` in the controller environment. Configure a private trace repository and enable Prime Traces. Choose a private results directory outside the checkout. Use the same controller environment and state directory in each terminal.

```bash
umask 077
export bench="$HOME/outpost-results/mbpp"
python mbpp.py "$bench" --prepare
./outpost start
```

For a **new paid rental** the native launcher accepts `./outpost start --rent-hours 24`. It accepts whole hours from 5 through 24. Keep its supervisor running. Spot capacity can disappear before the deadline. On a ready, dedicated traced worker, run the benchmark and publisher in separate terminals.

```bash
python mbpp.py "$bench"
python mbpp_watch.py "$bench" --stop-after-sweep
```

### Long runs and interrupted submissions

MBPP requests pass a null timeout to the native worker. The controller waits for the same request ticket through long generations. Use an updated native worker and controller together. The GPU lease deadline, generation token budget and the isolated grader's five-second limit per assertion still apply. The controller keeps a 15-minute reserve for shutdown and avoids starting new attempts in that period.

If an older run ended with an agent timeout, first let the runner stop between attempts. Check for outstanding GPU work, since the agent subprocess can exit while inference continues. A confirmed timeout on the current lease can be retried with `python mbpp.py "$bench" --retry-timeouts`. This preserves the timed-out attempt under the task's `interrupted/` directory and opens a fresh conversation. Count these as infrastructure retries separately from agent repairs. Scoring covers completed, graded submissions. Disclose the interruptions when reporting results.

For a subsequent authorized rental, retain the private benchmark directory and controller state. Once the previous lease has a release receipt and the new traced worker is ready, start `python mbpp.py "$bench" --resume-released` and its publisher. This command never rents a GPU. It archives ungraded submissions from confirmed released leases, keeps completed grades and starts unfinished submissions on the new worker. A repair on a new lease receives the prior candidate and development feedback. A new conversation cannot reproduce the old kernel state.

The optional stop flag tells the controller to close this dedicated lease after a complete sweep and acknowledged publication. Omit it to keep the worker until the configured limit. Touch `$bench/pause` to pause at an attempt boundary. Remove it before resuming. The runner skips graded tasks and reuses completed attempts. An interrupted request with a ticket follows the same request ID on its original lease. Review any `incomplete.json` before claiming full coverage. A partial turn on a lost lease may need separate review. Never reuse a completed MBPP session for another task.

```bash
python mbpp_report.py "$bench"
python route_dataset.py "$lease" --watch
python route_dataset.py "$lease" --call "$call_id" --layer 42
```

Use the private lease directory as `$lease` and the local call identifier printed by the watcher. Each attempt stores its own request, response, generated file and grades locally. The private Hub stores a typed row under `benchmarks/mbpp/` after its generations reach both publishers. Join by generation ID to the routing index. Tool frames include the call ID and the half-open interval of positions predicting the call. The original program, prompt, raw arguments, tool output, token IDs and any router scores stay on the private machines. The reader skips unpublished generations. Publication can lag grading by several collection cycles.

The planned follow-up is [BFCL v3 simple](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/tree/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda). Its 400 function calls need their own schemas and argument checker. Keep its scores separate from Python execution.
