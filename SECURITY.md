# Trust boundaries

Use only with your own trusted account, workspace, checkpoints and reviewed repository inputs. Outpost is a single-operator research tool. Sessions are separate directories, not mutually hostile tenants. The Python AST policy and path checks are defense in depth, not an operating-system sandbox. Do not install a public endpoint in front of this service.

**New rentals request unrestricted outbound access** through Prime's empty denylist. Processes on the GPU host can reach external destinations and may transmit data they can read. Existing leases keep their current Prime network settings. The controller accepts the provider's policy without maintaining a separate destination list. Both private mounts remain read-only.

The model provider binds to IPv4 loopback with a fresh random local secret for each invocation. The bundled Prime Agent CLI runs in offline mode with a fresh environment, no controller credentials and automatic loading of repository context, skills and templates disabled. Network reachability alone does not grant the Python tool new operations. Repository contents can still contain hostile instructions. Review inputs and deployed worker code before submitting work.

`outpost-live` checks the reported model, daemon and agent fingerprints. It warns if the deployed worker scripts differ from the local checkout. These checks depend on a trusted sandbox and do not independently attest to a running process.

Only complete, policy-approved tool calls reach the CLI. Verify actual `tool_execution_end` events, feedback correlation and the visible final answer. Tool success does not certify factual accuracy. Review artifacts as untrusted data, including SVG and Python files. `restore` is only for your own trusted checkpoints. Do not store credentials, personal data or valuable original files on the worker. The controller keeps private copies of prompts, results and checkpoints; protect and manage their retention yourself.

Report a vulnerability privately to the maintainer. Do not post transcripts, credentials, sandbox IDs, volumes or model files in issues.

## Automatic recording

All sessions on the lease are included in [controller recording](RECORDING.md). The private local archive can include input, code, tool output and session history. Set access controls and retention accordingly. The automatic Hub publisher exports pseudonymous event metadata and binary expert selections to a private dataset. Local routing records include exact model tokens and can reveal private inputs, intermediate model text and tool output. Keep both archives private. Keep Hub credentials on the controller. Do not place secrets in the workspace or prompts.

The optional [Prime Traces mirror](RECORDING.md#prime-traces) sends redacted observations and the same binary expert selections to the personal Prime workspace. It includes the private Hugging Face dataset name and revision. Keep the local JSONL batches, pseudonym keys, and account credentials outside Git.
