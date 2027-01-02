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

## Read the results

The controller writes `experiments/arc1-*/pilot.json` and private receipts under its lease directory. Count these outcomes separately.

- **Answered** counts visible, nonempty final replies.
- **Grid** counts rectangular digit grids with 1 to 30 rows and columns. Leading zeros matter. Prose, labels, fences, internal spaces and ragged rows fail the format check.
- **Correct** requires the exact target shape and every cell.

An agent error stays in the denominator. Missing receipts cannot establish zero predictions. The raw numerical archive needs a separate [worker checkpoint](../../OBSERVATIONS.md#full-capture-on-the-worker) before release. Generations in the receipt link back to the corresponding trace packets. Keep session data private.

The upstream [ARC-AGI-1 protocol](https://github.com/fchollet/ARC-AGI#task-file-format) permits multiple trials. This first-answer pilot measures one attempt. For offline runner tests use `python3 -m unittest discover -s experiments/arc1`.
