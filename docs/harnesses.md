# Harness integration guide

PaleoAST supports Claude Code, Codex, Cursor, VS Code, Claude Desktop,
WorkBuddy Code IDE, and MiniMax Code. This page is the index; each client has
a five-step quick start under docs/harnesses/.

## Per-client quick starts

| Client | Quick start | Config |
|---|---|---|
| Claude Code | [claude-code.md](harnesses/claude-code.md) | .mcp.json / ~/.claude.json |
| Codex | [codex.md](harnesses/codex.md) | ~/.codex/config.toml |
| Cursor | [cursor.md](harnesses/cursor.md) | ~/.cursor/mcp.json |
| VS Code | [vscode.md](harnesses/vscode.md) | .vscode/mcp.json (servers key) |
| Claude Desktop | [claude-desktop.md](harnesses/claude-desktop.md) | claude_desktop_config.json |
| WorkBuddy | [workbuddy.md](harnesses/workbuddy.md) | ~/.codebuddy/mcp.json |
| MiniMax Code | [minimax-code.md](harnesses/minimax-code.md) | ~/.minimax/mcp.json |

Each page covers install, config, verify, first prompt, and troubleshooting.

## Prerequisites

- PaleoAST 1.1.2 or newer, installed with the Agent extra:

  ```bash
  python -m pip install ".[agent]"
  ```

- A project exported from the GUI (**File > Export Agent Project...**) or
  created with `paleoast-agent project create` / the MCP `project_create`
  tool.
- The `paleoast-agent-mcp` executable on PATH. In a frozen distribution that
  is not on PATH, use the absolute path to `paleoast-agent-mcp.exe`.

Generate the config and check it:

```bash
paleoast-agent setup --project /path/to/project --client claude-code
paleoast-agent doctor --project /path/to/project
```

`setup` writes a `.bak` copy before changing an existing file. `--dry-run`
and `--print` show only the generated entry, never the rest of the user's
config.

## Claude Code

Claude Code reads a project-scoped `.mcp.json` or a user-scoped entry in
`~/.claude.json`. The project scope is the easiest for a single exported
project: start Claude Code in the project directory and use
`${CLAUDE_PROJECT_DIR}` in the args.

```json
{
  "mcpServers": {
    "paleoast": {
      "type": "stdio",
      "command": "paleoast-agent-mcp",
      "args": ["--project", "${CLAUDE_PROJECT_DIR}"]
    }
  }
}
```

Or generate it:

```bash
paleoast-agent setup --project /path/to/project --client claude-code --scope project
```

Verify:

```bash
claude mcp list
```

The server should show `Connected`. A project-scoped server may show
`Pending approval` until you approve it in the Claude Code session.

Optional plugin: copy `harness/claude-code` into a plugin directory and
install it with `/plugin install`. The plugin bundles `.mcp.json` and the
`paleoast` skill; it does not bundle the Python runtime.

## Codex

Codex reads `~/.codex/config.toml` for the user scope and
`<project>/.codex/config.toml` for a trusted project. The server block is
TOML, not JSON:

```toml
[mcp_servers.paleoast]
command = "paleoast-agent-mcp"
args = ["--project", "C:/path/to/project"]
startup_timeout_sec = 30
tool_timeout_sec = 600
```

Generate it:

```bash
paleoast-agent setup --project /path/to/project --client codex --scope project
```

Verify:

```bash
codex mcp list
```

Codex reads the server `instructions` field and treats the first 512
characters as the whole-server guidance. The PaleoAST instructions name the
main workflow and the approval boundary; the `paleoast` skill in
`harness/codex/skills` adds the detailed steps.

Raise `tool_timeout_sec` for long analyses. The default is 60 seconds, while
`analysis_run_wait` defaults to a 300-second wait.

## WorkBuddy Code IDE

WorkBuddy Code IDE 5.0+ reads the user-level
`%USERPROFILE%\.codebuddy\mcp.json` (Windows) or
`~/.codebuddy/mcp.json` (macOS/Linux). The file applies to every project in
the current environment; the IDE does not read a project-level MCP file.

```json
{
  "mcpServers": {
    "paleoast": {
      "type": "stdio",
      "command": "paleoast-agent-mcp",
      "args": ["--project", "C:/path/to/project"]
    }
  }
}
```

Generate it:

```bash
paleoast-agent setup --project /path/to/project --client workbuddy
```

Verify in **Settings > MCP > My MCP**. The connection switch in the input
panel shows whether the server is connected; the settings switch shows whether
the config is enabled. They are not the same state.

WorkBuddy does not expand environment variables in `env` or `headers`. Put
absolute paths in `args` and keep tokens out of the file. Some WorkBuddy
builds use `~/.workbuddy/mcp.json`; if the IDE does not show the entry, open
the MCP panel and use **Config MCP** to reveal the path it actually reads.

Optional skill: copy `harness/workbuddy/skills/paleoast` into the WorkBuddy
skills directory and run:

```bash
workbuddy skills add ./harness/workbuddy/skills/paleoast
workbuddy skills scan ./harness/workbuddy/skills/paleoast
```

## MiniMax Code

MiniMax Code reads `%USERPROFILE%\.minimax\mcp.json` (Windows) or
`~/.minimax/mcp.json` (macOS/Linux). The `timeout` field is milliseconds per
tool call.

```json
{
  "mcpServers": {
    "paleoast": {
      "type": "stdio",
      "command": "paleoast-agent-mcp",
      "args": ["--project", "C:/path/to/project"],
      "timeout": 600000
    }
  }
}
```

Generate it:

```bash
paleoast-agent setup --project /path/to/project --client minimax-code
```

Verify:

```bash
mcode mcp list --human
mcode mcp tools paleoast
```

MiniMax Code searches tools on demand. Keep the server instructions and tool
descriptions short; the detailed workflow belongs in the `paleoast` skill.

Optional plugin: `harness/minimax-code` is a MiniMax Plugin package. It
contains `.minimax-plugin/plugin.json`, `paleoast.mcp.json`, the skill, and
an `icon.png`. It does not contain a platform-specific binary or an install
script, so it can be submitted as a Skill/MCP plugin. Replace the placeholder
project path before publishing.

## Finish the approval loop

A project exported from the GUI is bound automatically: the export writes
`agent-bridge.json` and binds the Bridge to that directory. A project created
by `paleoast-agent project create` or the MCP `project_create` tool is not
bound, because the GUI only exported its own matrix.

To approve a patch from a CLI/MCP-created project:

1. Open PaleoAST.
2. Choose **File > Connect Agent Project...**.
3. Select the project directory and confirm that the current spreadsheet and
   cached results will be replaced by the project's matrix.
4. Run the analysis and create the patch with the CLI or MCP tools.
5. Choose **File > Preview Agent Patch...**, select
   `<project>/patches/<patch_id>.json`, review the operations, and choose
   **Apply Patch**.
6. The CLI/MCP caller polls `approval_status` until it reports `applied`.

`patch_request_apply` only queues the request. It returns an `approval_id`
and `pending`; it does not apply the patch. The GUI applies it after a person
approves. If the GUI is closed, rebound to another project, or its data changed
after the request, the caller sees `bridge_unavailable`, `project_not_bound`,
or `stale_approval`.

## Read-only sessions

Start the server with `--read-only` to expose only tools whose
`readOnlyHint` is true:

```bash
paleoast-agent-mcp --project /path/to/project --read-only
```

This removes `project_create`, `project_create_guided`, `job_cancel`,
`patch_request_apply`, and `patch_request_rollback` from the tool list. It
is useful for an analysis-only session and for clients that warn about too many
tools.

## Troubleshooting

| Symptom | Cause | Action |
|---|---|---|
| `bridge_unavailable` | GUI is closed, or the project is not bound. | Open PaleoAST and choose **File > Connect Agent Project...**. |
| `project_not_bound` | Patch preview opened before a project was bound. | Connect the project first. |
| `project_exists` | GUI export target is not empty. | Export to a new or empty directory. |
| `stale_approval` | GUI data changed after the request, or the Bridge rebound. | Re-export or reconnect, then request again. |
| `client_capability_unsupported` | Client does not advertise Roots, Sampling, or Elicitation. | Use the plain project tools; those features are optional. |
| MCP SDK import failure | `[agent]` extra is missing or installed in another interpreter. | `python -m pip install ".[agent]"` with the same Python. |
| Tool call times out | Client tool timeout is shorter than the analysis. | Raise the client timeout or use `analysis_run` + `job_status`. |
| `invalid_config` | Config JSON/TOML is malformed. | Run `paleoast-agent doctor` and fix the reported file. |
| Server starts but tools are missing | `--read-only` is set, or the client disabled tools. | Remove `--read-only` or re-enable the tools in the client. |

## Security

- The stdio server runs with the user's filesystem permissions. It is not a
  sandbox; use a dedicated account or container for untrusted projects.
- Project data may be sent to the model provider. The GUI export confirmation
  defaults to **No**.
- Do not commit `agent-bridge.json`; it contains a local Bridge token.
- The Bridge listens only on loopback and requires the token in that file.
- HTTP transports require a static Bearer token or OIDC for non-loopback
  binds, plus an explicit Host allowlist.
- `--read-only` reduces the tool surface but does not replace OS-level
  isolation.
