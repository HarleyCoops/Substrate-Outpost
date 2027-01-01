# Can a saved tool rule prevent the next rejection?

In the [first GSM8K pilot](../../README.md#five-right-answers-two-rejected-calls), INTELLECT-4 recovered from a rejected Python request on question 3 and repeated the mistake on question 5. We took one rule from that experience and wrote it down. Does supplying the rule in a new session prevent the first rejection while preserving correct answers and actual tool use?

## Paired test

[The plan](plan.json) fixes eight fresh sessions on one Outpost. The standard arm uses the [original arithmetic instructions](../../gsm8k.py). The rule arm prepends just this text and a blank line.

> The Python tool accepts exactly one print(...) expression per call. Use separate calls for separate checks.

The rule contains no solution. It is a manually supplied instruction derived from prior feedback. The agent receives no previous conversation. Model weights, Python authorization, decoding limits, grading and capture settings stay fixed. A change in this experiment measures the effect of supplying an instruction. Testing learned retrieval or a weight change requires separate experiments.

| GSM8K test question, counting from 1 | Role | First session | Second session |
| ---: | --- | --- | --- |
| 5 | Recurrence in the original pilot | Rule | Standard |
| 6 | Outside the original five | Standard | Rule |
| 3 | Source of the rule | Standard | Rule |
| 7 | Outside the original five | Rule | Standard |

**Primary measure.** Compare the first proposed action in each pair. Count an accepted first proposal, a rejection and no proposal separately. A run that avoids Python cannot earn credit for a valid first call.

**Checks.** Grade the final integer independently. Count all rejections, rejections for multiple expressions, executed calls and execution errors. Report increases in errors and losses of previously correct answers alongside improvements. Distinguish the two original cases from the two additional cases. A single pair per question is descriptive. It cannot establish a population effect or durable learning.

## Reproduce

From the repository root, preview the order and run the local scoring tests. Neither command starts a GPU.

```sh
python3 experiments/carryover/pilot.py
python3 -m unittest discover -s experiments/carryover -q
```

For inference, use an [already running Outpost](../../README.md#operator-quick-start) with the full recorder enabled. Run from the controller with the same profile, state and Python environment. GPU time and private checkpoint storage cost money.

```sh
python3 experiments/carryover/pilot.py --run
```

Use `--file /path/to/test.jsonl` to supply the pinned split locally. The controller verifies its digest. Each run writes private responses and a separate progress file under the lease directory. The runner stops on an incomplete session. It never launches a worker or publishes private responses. [Save the numerical archive](../../OBSERVATIONS.md#full-capture-on-the-worker) before releasing the GPU.

For the hosted run we additionally check each generation against its route packet and numerical manifest, checkpoint the private filesystem and count coverage before publishing aggregates. We exclude conversation text, token IDs, generated code, account identifiers and raw activations from the public results.
