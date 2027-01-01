# Can a saved tool rule prevent the next rejection?

In the [first GSM8K pilot](../../README.md#five-right-answers-two-rejected-calls), INTELLECT-4 recovered from a rejected Python request on question 3 and repeated the mistake on question 5. We took one rule from that experience and wrote it down. Does supplying the rule in a new session prevent the first rejection while preserving correct answers and actual tool use?

## Interim results

**January 1, 2027 · 22:43 UTC · 1 of 4 pairs completed.** On question 5, the rule session made a valid first call. The standard session repeated the original single-expression error, then recovered. Both answered correctly and executed three Python calls. The rule session generated 1,165 more tokens despite needing one fewer generation.

| Question | Prompt | First proposal | Rejections (single-expression / total) | Executed calls | Execution errors | Final answer | Generations | Sampled tokens |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| 5 | Rule | Accepted | 0 / 0 | 3 | 0 | Correct | 4 | 1,739 |
| 5 | Standard | Rejected | 1 / 1 | 3 | 0 | Correct | 5 | 574 |

Question 5 was a known recurrence in the original pilot. This pair shows how the two prompts performed on that case. Transfer to new questions and persistence without the rule remain open.

### Trial 3 ended without an answer

The standard session on question 6 reached the 1,536-token limit three times. The harness rejected all three generations. No tool executed and the session ended in error. The [runner](pilot.py) stops on an incomplete session. The rule session for question 6 and both sessions for questions 3 and 7 had not started at this check.

Of the eight planned sessions, two finished, one ended without a grade and five had not started. We exclude the incomplete session from the paired comparison and report it here so the comparison retains its original denominator. Neither new question has a completed pair.

### Verification and coverage

We matched the three user prompts to the [frozen plan](plan.json) and checked the completed pair against the worker’s routing packets, numerical manifests and tool receipts. We graded the two final integers independently against the [pinned GSM8K split](../../gsm8k.py).

| Scope | Generations | Sampled tokens | Vocabulary rows | Prediction-layer records |
| --- | ---: | ---: | ---: | ---: |
| Completed question 5 pair | 9 | 2,313 | 2,313 | 99,459 |
| Incomplete question 6 session | 3 | 4,608 | 4,608 | 198,144 |
| Total recorded | 12 | 6,921 | 6,921 | 297,603 |

The recorder reported zero skipped batches. Each sampled token has 43 prediction-layer records. These figures come from the worker. Verification of the controller’s final report and durable checkpoint remains pending.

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
