# Trust boundaries

Use only with your own trusted account, workspace, checkpoints and reviewed repository inputs. Outpost is a single-operator research tool. Sessions are separate directories, not mutually hostile tenants. The Python AST policy and path checks are defense in depth, not an operating-system sandbox. Do not install a public endpoint in front of this service.

The controller requests an empty egress allowlist and two private read-only mounts. The provider binds to IPv4 loopback with a fresh random local secret for each invocation. The CLI receives a fresh environment without the controller's credentials. It operates offline with automatic loading of repository context, skills and templates disabled. Repository contents can still contain hostile instructions. Do not grant blanket command execution or follow untrusted instructions from retrieved files.

Only complete, policy-approved tool calls reach the CLI. Verify actual `tool_execution_end` events, feedback correlation and the visible final answer. Tool success does not certify factual accuracy. Review artifacts as untrusted data, including SVG and Python files. `restore` is only for your own trusted checkpoints. Do not store credentials, personal data or valuable original files on the worker. The controller keeps private copies of prompts, results and checkpoints; protect and manage their retention yourself.

Report a vulnerability privately to the maintainer. Do not post transcripts, credentials, sandbox IDs, volumes or model files in issues.
