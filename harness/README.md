# Harness configuration

Ready-to-adapt MCP client configuration for the four supported harnesses.
The server is the same in every case; only the config file location and
wrapper differ.

| Harness | Config file | Scope | Template |
|---|---|---|---|
| Claude Code | `.mcp.json` or `~/.claude.json` | project or user | `claude-code/.mcp.json` |
| Codex | `~/.codex/config.toml` or `<project>/.codex/config.toml` | user or project | `codex/config.toml` |
| WorkBuddy Code IDE | `%USERPROFILE%\.codebuddy\mcp.json` | user only | `workbuddy/mcp.json` |
| MiniMax Code | `%USERPROFILE%\.minimax\mcp.json` | user only | `minimax-code/mcp.json` |

## Generate the config

```bash
paleoast-agent setup --project /path/to/exported-project --client claude-code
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
`readOnlyHint` is true. This is useful for a analysis-only session and for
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
