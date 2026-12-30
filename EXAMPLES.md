# Work with a running Outpost

## Chat inside an existing sandbox

New deployments from this checkout include the SSH command. To add or update it on an existing YOLO worker, run this once on the **controller** after [signing in to Prime](SETUP.md#connect-from-a-second-computer).

```bash
./outpost-live --worker substrate-outpost-yolo install-chat
```

Omit `--worker substrate-outpost-yolo` to select the standard worker. The installer verifies the runtime fingerprints and the uploaded client checksum. It leaves the model, worker code, network settings and running jobs in place. It refuses to replace an unrelated `outpost` command.

In the **SSH shell on that GPU**, start a named session.

```bash
outpost chat math
```

At `math>`, enter `Use python_repl once to run print(31 * 17). Report only the numeric result.` The live YOLO test returned `527` with one tool call. Enter `/exit`, reopen `outpost chat math` and ask `Add 9 to the number you just gave me. No tools. Reply only with the new number.` The test returned `536` with zero tool calls.

Bare `outpost chat` uses the name `ssh`. One chat terminal can hold a given name at a time. Use a different name for a separate workspace. Each turn runs through the same `ask` path as a controller submission. The chat client never needs your Prime, Codex or Hugging Face credentials. Do not include secrets in messages. Use `/help` to see chat commands.

If you lose the connection or press Ctrl-C during a turn, reconnect with the same command. A pending turn is retrieved without resubmission. On YOLO, detaching during a follow-up asking for half of the previous result returned `268` on reconnect and produced one new event stream.

To save a checkpoint before the lease ends, run the following on the **controller** after the turn completes.

```bash
./outpost-live --worker substrate-outpost-yolo sync math
```

The remaining examples run from the repository root on a controller. Use `./outpost-live` on a second computer, or substitute `./outpost` on the controller supervising the lease.

## 1. Run Python and check the receipt

```bash
./outpost-live status
./outpost-live ask lab "Use python_repl once to run print(17 * 23). Then tell me the result as a number."
```

Wait for `"state": "ready"` before the first request. If the worker is busy, new requests queue behind the active one. Each `ask` waits for the worker to finish and prints a checkpoint path on success.

The live calculation returned the following fields. Compare the call count as well as the answer. A correct answer alone does not prove the agent ran Python.

```json
{
  "answer": "391",
  "calls": 1,
  "errors": 0,
  "verified": true,
  "ok": true
}
```

Outpost matches the tool call, arguments, result and final answer against Prime Agent events. For a task that requests no tools, zero calls is expected. Check factual claims against their sources.

[![A prompt opens or resumes a named session. The model can request a Python call and receive its result. The controller receives an answer and downloads a checkpoint.](docs/session.png)][session]

[Open in Mermaid Ink][session] · [Diagram source](docs/session.mmd)

## 2. Continue the same session and retrieve a file

Keep the name `lab`. Each request starts a new Prime Agent process, so use the saved conversation and workspace for continuity.

```bash
./outpost-live ask lab - <<'TASK'
Write the numeric answer from our previous turn, with no newline, to artifacts/result.txt.
Use one python_repl call of the form print(open('artifacts/result.txt','w').write('...'))
with the actual digits replacing the dots. Then say saved.
TASK
./outpost-live ask lab "Use python_repl once to run print(open('artifacts/result.txt').read()). Report just the number from the file."
./outpost-live fetch lab artifacts/result.txt
```

In the live test, the next process read back `391`. The controller verified the downloaded file's size and SHA-256. The `local` field points to the three-byte file on the controller.

## 3. Give the model local source material

The GPU has its own filesystem. Pipe a reviewed excerpt and your task into `ask SESSION -`. This also works when the isolated Git process used by `clone` cannot reach GitHub through a corporate proxy.

```bash
{
  printf '%s\n' 'Using only this excerpt, explain in two sentences where inference runs and what survives a new request. No tools.'
  sed -n '1,/^## Connect to a running Outpost/p' README.md
  sed -n '/^## What persists?/,/^## Operator quick start/p' README.md
} | ./outpost-live ask review -
```

The live test identified the local CUDA process, persistent weights, named conversation and workspace files. Python variables and the KV cache do not persist across CLI processes. Prompts can contain up to 6,000 characters. The worker also has an 8,192-token context limit.

For a whole public repository, pin the default branch and import a snapshot into a fresh session. This example uses the public Outpost repository. The controller checks the full commit ID and stops if HEAD has moved.

```bash
commit=$(git ls-remote https://github.com/HarleyCoops/Substrate-Outpost.git HEAD | cut -f1)
./outpost-live clone code-review HarleyCoops/Substrate-Outpost "$commit"
./outpost-live ask code-review "Use python_repl to read repo/README.md with read(2000). Explain where the model runs."
```

## 4. Turn a research question into an artifact

```bash
./outpost-live ask research - <<'TASK'
Develop a plan to compare two expert-cache policies for mixture-of-experts inference.
Define the workload, measurements, controls and a result that would disprove your hypothesis.
Separate proposed measurements from observed results. Keep the plan under 200 words.
TASK
./outpost-live ask research "Use python_repl to write the plan as a literal string to artifacts/experiment.md. Report the character count."
./outpost-live fetch research artifacts/experiment.md
```

This asks the model to design an experiment. The bundled Python tool can write the plan but cannot launch a benchmark or install software. Review any generated code before running it elsewhere.

## 5. Move a session to a new workspace

```bash
./outpost-live sync lab
# Use the absolute local path printed by sync. Choose an unused session name.
./outpost-live restore recovered /absolute/path/to/checkpoint.tgz
./outpost-live fetch recovered artifacts/result.txt
```

Use your own trusted checkpoints. They contain plaintext conversations and files. Keep a private copy before the lease ends. Only the original controller manages the lease and its billing cutoff.

[session]: https://mermaid.ink/img/pako:eNp9lFFP2zAUhf_KVfa4RaJtUro8IIUOpEktoFHRTeqLk9ykVh07s12gQvx3ruOmJSsjT4nPd8-1T2y_BLkqMEiCMAxXMley5FWykgB2jTUmkDGDh88HpjnLBJqWACiVtNes5mKXwCqY8Qw1s1xJuGfSrAIPSWXxclNNlVDaYV9wUMblWU9WukB9JM4m58V48p5Y4LN9p48jFh0cWG6Vpg7ePMKiLHtSv3YQD4t42K9t27fqaDIesFFPnXGJx_LvEcPs4G94JZk4qsNRPBhnffWf9tHoPD40ECxDcamee_kUcRlhdoJ8mpFQqvkso9bl_4DBv1uUOe7_a821Vjp1qzcJlEz4PQBQcFZpVs-Zrrj8ncAw_mD8D42f-fE18mptE4jpu91gXaMfvsBTDdOW57xh0sIUmIEp7SuthEB9CiwdcLu1jTIWnpTefASlDrrTvEZIK5T2lJg74ufN4mo2u5ouwsgT0_DiYpmQtHGJwVdotKqbffmSxDSB2wYlKA0azZb8ifNySvI8oa6uApgsiMipN6y5oSB3nlKkpQ3ZPmIBdzu7ptOSMyG86p556PsslBJkQXkZe1Rv6DCAdqmCKoGwX1sJXLrz2U7ZJWIaluOxZD-xvZ_Zir0dysK_dB2vOW1Xmrl56jJNQx9I2o61i7LOBh9pYaaLhZhpAg-oecnRL5t3oe0TNTuZH6PqSu7RGHddON-S072yksG3oEZdM14EyUvQ3jp0OblbKHh9fQPQh3dZ?type=png&bgColor=ffffff&width=1640
