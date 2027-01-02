# Can INTELLECT-4 return a complete ARC grid?

This Outpost pilot takes the first three filenames in the [ARC-AGI-1 public training directory](https://github.com/fchollet/ARC-AGI/tree/399030444e0ab0cc8b4e199870fb20b863846f34/data/training). It tests one answer per task. The public evaluation split stays untouched. These three outcomes describe integration and formatting on familiar public data. They cannot estimate ARC benchmark performance.

## Inspect the inputs

The controller verifies the pinned files by SHA-256. It can read a local copy with `--directory /path/to/data/training`. Without that option it fetches the three files from the pinned revision. This command needs no GPU.

```bash
python3 experiments/arc1/pilot.py
```

## Run on an existing worker

Use the controller environment that owns a running full-capture worker built from this revision. The command submits three real jobs to that worker. It will consume rental time and disk space. It does not create or release a rental.

```bash
.venv/bin/python experiments/arc1/pilot.py --submit --max-tokens 3072
```

The ordinary worker default remains 1,536 generated tokens per model turn. This pilot requests 3,072, or the remaining space in the 8,192-token context, whichever is smaller. Use `--max-tokens 1536` for the shorter ceiling. The tool policy, greedy decoding and full capture remain in place. A ceiling includes private and framing tokens. It never guarantees a visible answer.

Each fresh Prime Agent session gets demonstration pairs and one test input encoded as rows of digits. Outpost keeps the test target on the controller. It sends no scoring feedback. The model can propose tools through the normal harness. An attempt can contain several model calls.

## Investigate a missing reply

When the model reaches its ceiling, first check whether it ever opened a visible message. With the private full-capture files together on one machine, run the following on a single generation. It verifies the archive hashes, checks each selected token against all 129,280 logits, and returns only aggregate measurements. Allow time for a full disk read.

```bash
python3 experiments/arc1/boundaries.py /path/to/batch.obs
```

The [INTELLECT-4 renderer](https://github.com/PrimeIntellect-ai/renderers/blob/c155f1ae43d3671191a81504717b4c5c06850d6e/renderers/intellect4.py#L14-L31) uses token 128004 to begin a visible message and 128006 to begin a tool call. The audit numbers generated tokens from one. For each tag it reports the largest probability observed, its position and the difference between the winning logit and the tag’s logit there. At a given position, subtract that difference from the winner’s log probability to recover the tag’s log probability. An opening tag alone says nothing about completion or correctness.

The worker defaults to the original reasoning depth of 128. [Prime’s presets](https://github.com/PrimeIntellect-ai/renderers/blob/c155f1ae43d3671191a81504717b4c5c06850d6e/renderers/intellect4.py#L101) map `low`, `high` and `max` to 16, 32 and 128. This metadata requests an effort level. The token ceiling is enforced separately. To change just the requested effort on the first task, run the same command at each depth in separate sessions.

```bash
.venv/bin/python experiments/arc1/pilot.py --submit --task 007bbfb7 --max-tokens 3072 --request-budget --depth low
```

Compare input tokens before attributing a change to depth. Prime Agent can put dates, workspace paths and session IDs into the system prompt. Fresh sessions can therefore differ even when the puzzle is identical.

Use `--request-budget` for a strict trial. Each puzzle receives one pool of 3,072 generated tokens. All private, visible, framing, tool-call and retry samples count. Tool results and prompt inputs consume context separately. A complete answer on the final sample is valid. If the allowance runs out first, Outpost records `budget_exhausted` and retains the turn counts and routing references. Without this switch the ceiling resets for each generation, so two incomplete turns can cost 6,144 samples before the harness prompts a final answer.

## Read the results

The controller writes `experiments/arc1-*/pilot.json` and private receipts under its lease directory. Count these outcomes separately.

- **Answered** counts visible, nonempty final replies.
- **Grid** counts rectangular digit grids with 1 to 30 rows and columns. Leading zeros matter. Prose, labels, fences, internal spaces and ragged rows fail the format check.
- **Correct** requires the exact target shape and every cell.
- **Unassisted in budget** requires a nonempty reply with no harness-prefilled answer opening and a total sample count at or below the chosen ceiling across all turns. This includes retries and tool turns. It measures delivery separately from accuracy. An invalid or incorrect grid can meet the delivery criterion.

After two malformed turns or at the action limit, the harness can supply the answer opening as part of the prompt. The receipt identifies such turns with `answer_prefilled`. This distinction matters when comparing the agent’s own decision to respond with a prompted recovery.

An agent error stays in the denominator. Missing receipts cannot establish zero predictions. The raw numerical archive needs a separate [worker checkpoint](../../OBSERVATIONS.md#full-capture-on-the-worker) before release. Generations in the receipt link back to the corresponding trace packets. Keep session data private.

The upstream [ARC-AGI-1 protocol](https://github.com/fchollet/ARC-AGI#task-file-format) permits multiple trials. This first-answer pilot measures one attempt. For offline runner tests use `python3 -m unittest discover -s experiments/arc1`.
