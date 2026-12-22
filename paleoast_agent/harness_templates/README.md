# Harness configuration

Ready-to-adapt MCP client configuration for all seven supported clients. The
server is the same in every case; only the config file location and the wrapper
differ.

| Client | Config file | Scope | Template |
|---|---|---|---|
| Claude Code | `<project>/.mcp.json` or `~/.claude.json` | project or user | `claude-code/` |
| Codex | `<project>/.codex/config.toml` or `~/.codex/config.toml` | project or user | `codex/` |
| Cursor | `<project>/.cursor/mcp.json` or `~/.cursor/mcp.json` | project or user | — (generate) |
| VS Code | `<project>/.vscode/mcp.json` (`servers` key) or the user profile | project or user | — (generate) |
| Claude Desktop | `claude_desktop_config.json` | user only | — (generate) |
| WorkBuddy Code IDE | `%USERPROFILE%\.codebuddy\mcp.json` | user only | `workbuddy/` |
| MiniMax Code | `%USERPROFILE%\.minimax\mcp.json` | user only | `minimax-code/` |

## Generate the config

```bash
paleoast-agent setup --project /path/to/exported-project
```

That detects the installed clients and writes only those entries. To be
explicit:

```bash
paleoast-agent setup --project /path/to/exported-project --client claude-code --scope project
paleoast-agent setup --project /path/to/exported-project --client codex --scope project
paleoast-agent setup --project /path/to/exported-project --client workbuddy
paleoast-agent setup --project /path/to/exported-project --client minimax-code
```

`setup` merges the `paleoast` entry into an existing config, writes a
`.bak` copy first, and never prints the rest of the user's config. Use
`--dry-run` or `--print` to inspect only the generated entry.

Check the installation and every client entry:

```bash
paleoast-agent doctor --project /path/to/exported-project
```

## Plugin packages

These directories are installable packages, not just templates:

- `claude-code/` — `.claude-plugin/plugin.json`, `.claude-plugin/marketplace.json`,
  `.mcp.json`, the `paleoast` skill, and two slash commands
  (`/paleoast-analyze`, `/paleoast-approve`).
- `codex/` — `.codex-plugin/plugin.json`, `config.toml`, and the `paleoast` skill.
- `minimax-code/` — `.minimax-plugin/plugin.json`, `paleoast.mcp.json`,
  `mcp.json`, the skill, and an icon.
- `workbuddy/` — `mcp.json` and the `paleoast` skill with its `config.yaml`.

None of them bundle the Python runtime. Replace the placeholder project path
before publishing, and see `docs/registry-publishing.md` before submitting a
plugin or server to a public marketplace or registry.

## Approval loop

A project exported from the GUI is bound automatically. A project created by
`paleoast-agent project create` or the MCP `project_create` tool is not:
open PaleoAST and choose **File > Connect Agent Project...**, select the
project directory, and confirm the matrix replacement. After that, **File >
Preview Agent Patch...** can approve a patch from that project.

The CLI/MCP never applies a patch by itself. `patch_request_apply` only
queues a GUI approval; `approval_status` must report `applied` before the
project changed.

## Read-only sessions

Start the server with `--read-only` to expose only tools whose
`readOnlyHint` is true. This is useful for an analysis-only session and for
clients that warn about too many tools.

```bash
paleoast-agent-mcp --project /path/to/project --read-only
```

## Security

- The stdio server runs with the user's filesystem permissions; it is not a
  sandbox. Use a dedicated account or container for untrusted projects.
- Project data may be sent to the model provider. The GUI export confirmation
  defaults to **No**.
- Do not commit `agent-bridge.json`; it contains a local Bridge token.
- The templates use `paleoast-agent-mcp` from PATH. In a frozen distribution
  that is not on PATH, replace it with the absolute path to
  `paleoast-agent-mcp.exe`.

## Where to go next

- Five-step guides: `docs/harnesses.md`
- Error codes: `docs/harness-errors.md`
- Protocol and security model: `docs/agent-integration.md`
