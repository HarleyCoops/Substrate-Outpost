# Trust boundaries

Use only with your own trusted account, workspace, checkpoints and reviewed repository inputs. Outpost is a single-operator research tool. Sessions are separate directories, not mutually hostile tenants. The Python AST policy and path checks are defense in depth, not an operating-system sandbox. Do not install a public endpoint in front of this service.

The controller requests an empty egress allowlist and two private read-only mounts. The provider binds to IPv4 loopback with a fresh random local secret for each invocation. The CLI receives a fresh environment without the controller's credentials. It disables startup network operations with automatic loading of repository context, skills and templates disabled. Repository contents can still contain hostile instructions. Do not grant blanket command execution or follow untrusted instructions from retrieved files.

Only complete, policy-approved tool calls reach the CLI. Verify actual `tool_execution_end` events, feedback correlation and the visible final answer. Tool success does not certify factual accuracy. Review artifacts as untrusted data, including SVG and Python files. `restore` is only for your own trusted checkpoints. Do not store credentials, personal data or valuable original files on the worker. The controller keeps private copies of prompts, results and checkpoints; protect and manage their retention yourself.

Report a vulnerability privately to the maintainer. Do not post transcripts, credentials, sandbox IDs, volumes or model files in issues.

## On-host tool profile

New leases start with outbound access blocked. The optional `network workspacealberta` command replaces the lease-wide allowlist with GitHub and the public WorkspaceAlberta MCP hostname. `network off` blocks new outbound connections. Established connections may continue until closed. Keep the lease single-operator.

Only requests with `--tools workspacealberta` advertise the connectors and enable the server in Prime Agent settings. The adapter turns validated fields into literal arguments for a fixed kernel function. The kernel uses a shallow Git clone without checking out hooks, copying Git metadata or running repository programs. The MCP client uses anonymous HTTPS. The tool inventory is the intersection of current server declarations and reviewed read-only names. The model controls query values. Treat anything in the session as potentially disclosed to the configured service, including data in prior turns and workspace files. Use separate names for public research and private chats.

On-host chat stores requests, responses, CLI events and session history on the leased machine. The interactive gateway client also stores requests and responses locally. Download checkpoints explicitly with `sync` before termination. Never expose the queue or session directories to other users.
