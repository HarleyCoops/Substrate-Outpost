# Trust boundaries

Use only with your own trusted account, workspace, checkpoints and reviewed repository inputs. Outpost is a single-operator research tool. Sessions are separate directories, not mutually hostile tenants. The Python AST policy and path checks are defense in depth, not an operating-system sandbox. Do not install a public endpoint in front of this service.

**New rentals request unrestricted outbound access** through Prime's empty denylist. Processes on the GPU host can reach external destinations and may transmit data they can read. Existing leases keep their current Prime network settings. The controller accepts the provider's policy without maintaining a separate destination list. Both private mounts remain read-only.

The model provider binds to IPv4 loopback with a fresh random local secret for each invocation. The bundled Prime Agent CLI runs in offline mode with a fresh environment, no controller credentials and automatic loading of repository context, skills and templates disabled. Network reachability alone does not grant the Python tool new operations. Repository contents can still contain hostile instructions. Review inputs and deployed worker code before submitting work.

`outpost-live` checks the reported model, daemon and agent fingerprints. It warns if the deployed worker scripts differ from the local checkout. These checks depend on a trusted sandbox and do not independently attest to a running process.

Only complete, policy-approved tool calls reach the CLI. Verify actual `tool_execution_end` events, feedback correlation and the visible final answer. Tool success does not certify factual accuracy. Review artifacts as untrusted data, including SVG and Python files. `restore` is only for your own trusted checkpoints. Do not store credentials, personal data or valuable original files on the worker. The controller keeps private copies of prompts, results and checkpoints; protect and manage their retention yourself.

Report a vulnerability privately to the maintainer. Do not post transcripts, credentials, sandbox IDs, volumes or model files in issues.

The optional [trajectory collector](TRAJECTORIES.md) reads retained events across all sessions on the selected worker. Its private controller archive can contain prompts, tool inputs and responses. Only fixed diagnostic descriptions go to Codex. Review every approved example for secrets, identifying details and sharing rights before including it in a private Hub dataset. Keep the dataset private and remember that earlier revisions can retain uploaded text.
