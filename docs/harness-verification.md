# Harness verification

This checklist confirms that the PaleoAST MCP server (`paleoast-agent-mcp`)
works end to end in each supported client. It covers Claude Code, Codex,
WorkBuddy, MiniMax Code, Cursor, VS Code, and Claude Desktop.

## Prerequisites

- PaleoAST installed with the Agent extra: `python -m pip install ".[agent]"`.
- A project exported from the GUI (**File > Export Agent Project...**) or
  created with `paleoast-agent project create`.
- The `paleoast-agent-mcp` executable on PATH.
- A PaleoAST server entry already written into each client you want to verify.
  `verify-client` only reads the client config; it never creates one. Run
  `paleoast-agent setup --project <path> --client <id>` first (default
  `--scope user`; add `--scope project` for Claude Code, Codex, Cursor, or VS
  Code). `verify-client` checks the user config first and then the project
  config for those four clients.

## Automated sweep

`scripts/verify_all_harnesses.ps1` runs `paleoast-agent verify-client` for
every client, collects the JSON results, and exits non-zero if any client
fails. Pass the project and optionally a single client:

```powershell
./scripts/verify_all_harnesses.ps1 --project C:/path/to/project
./scripts/verify_all_harnesses.ps1 --project C:/path/to/project --client claude-code
```

Each result reports `verified`, the discovered tool names, the server version,
and `error`. A non-zero exit means at least one client did not complete the
handshake.

## Per-client checklist

For each client, run `paleoast-agent verify-client --client <id> --project
<path>`, confirm the expected tools appear, send the first prompt, and finish
the approval loop.

| Client | verify-client id | Expected tools (sample) | First prompt |
|---|---|---|---|
| Claude Code | `claude-code` | `project_inspect`, `data_summary`, `catalog_list` | "Inspect this project and list the available analyses." |
| Codex | `codex` | `project_inspect`, `catalog_describe`, `snapshot_create` | "Describe the pca analysis parameters." |
| WorkBuddy | `workbuddy` | `project_inspect`, `data_summary`, `analysis_run` | "Summarize the project shape and metadata counts." |
| MiniMax Code | `minimax-code` | `project_inspect`, `catalog_list`, `job_status` | "What analyses are available?" |
| Cursor | `cursor` | `project_inspect`, `snapshot_work`, `result_read` | "Create a working snapshot from base_001." |
| VS Code | `vscode` | `project_inspect`, `run_list`, `patch_preview` | "List the runs in this project." |
| Claude Desktop | `claude-desktop` | `project_inspect`, `data_summary`, `catalog_list` | "Inspect this project and summarize the data." |

The full tool set is documented in [tools.md](tools.md). The server registers
the same tools regardless of client; a client may hide or reorder them.

## Expected tools

A healthy handshake discovers at least `project_inspect`, `data_summary`,
`catalog_list`, and `catalog_describe`. The `full` profile adds
`snapshot_create`, `snapshot_work`, `analysis_run`, `workflow_run`,
`job_status`, `result_read`, `artifact_read`, `patch_create`,
`patch_preview`, `patch_request_apply`, and the remaining tools listed in
[tools.md](tools.md). `--read-only` hides the mutating and approval tools.

## Approval loop

1. `snapshot_create` a base snapshot, then `snapshot_work` a writable copy.
2. `analysis_run` on the working snapshot and poll `job_status` until
   `succeeded`.
3. `patch_create` from the base and working snapshots, then `patch_preview`.
4. `patch_request_apply` returns an `approval_id` and `pending`.
5. In PaleoAST choose **File > Preview Agent Patch...**, select the patch JSON,
   review the operations, and choose **Apply Patch**.
6. Poll `approval_status` until it reports `applied`.

`patch_request_apply` only queues the request; a person must approve in the
GUI. If the GUI is closed, rebound, or its data changed, the caller sees
`bridge_unavailable`, `project_not_bound`, or `stale_approval`.

## Manual UI acceptance

Perform these steps in the desktop application:

1. **File > Export Agent Project...** creates the project and binds the Bridge.
2. **File > Connect Agent Project...** binds an existing project for approval.
3. **File > Preview Agent Patch...** shows operations, hashes, run summaries,
   warnings, and the first loadable PNG thumbnail; the project is unchanged
   while the preview is open.
4. **Apply Patch** in the preview completes the transaction and reloads the
   matrix and cached results.
5. **File > Rollback Agent Patch...** restores the pre-apply project and
   increments the revision.

The window stays responsive during approval transactions, and project
rebind/export is rejected while a transaction is in progress.
