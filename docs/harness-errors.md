# Agent error codes

Every CLI subcommand prints one JSON object and exits non-zero on failure.
Successful results go to **stdout**; errors and skip notices go to **stderr**.
The object always carries a stable `code` and a human-readable `message`:

```json
{"code": "project_not_found", "message": "No project.json under ..."}
```

Multi-client `setup` prints `{"results": [...]}` with one entry per client
(`client`, `written`, `path`), plus a `status` entry when something was
skipped or fell back. This page maps each code to what actually happened and
what to do about it.

## Human-readable output

`setup`, `doctor`, and `verify-client` accept `--human`, which keeps the
same exit codes but prints one line per item instead of JSON:

```bash
paleoast-agent setup --project ./my-project --human
# wrote claude-code -> .mcp.json
# wrote cursor -> /home/me/.cursor/mcp.json

paleoast-agent doctor --project ./my-project --human
# ok   config:claude-code: .mcp.json has the paleoast entry
# FAIL bridge: GUI Bridge is not running for this project
# healthy: no

paleoast-agent verify-client --client cursor --project ./my-project --human
# verified cursor: 15 tools (server 1.2.0)
```

With `--human`, errors become `error: <code>: <message>` and skip notices
become their plain message, still on stderr. Scripts should keep using the
default JSON; `--human` is for reading in a terminal.

## Setup, doctor, verify-client

| Code | Meaning | Fix |
|---|---|---|
| `invalid_client` | `--client` is not one of the seven supported ids. | Use `claude-code`, `codex`, `cursor`, `vscode`, `claude-desktop`, `workbuddy`, or `minimax-code`. |
| `invalid_scope` | `--scope` is neither `user` nor `project`, or a user-only client was given `--scope project`. | Drop `--scope` (defaults to `user`). Claude Desktop, WorkBuddy, and MiniMax Code have no project scope. |
| `invalid_config` | The existing file is not a JSON object, or its `servers`/`mcpServers` value is not an object. | Fix or move the file, then rerun. `setup` writes a `.bak` before changing anything. |
| `client_entry_missing` | The config file exists but has no `paleoast` entry (`verify-client`, `doctor`). | Run `paleoast-agent setup` for that client first. `verify-client` never writes config. |
| `no_clients_detected` | Auto-detection found nothing, so `setup` fell back to the four default clients. | Expected on a clean machine. Pass `--client` or `--all` to be explicit. |
| `scope_skipped` | A client cannot use `--scope project` and was skipped. | Run that client with `--scope user`. |

`setup` writes the config before the client ever starts, so
`client_entry_missing` is almost always "setup was never run for this
client", not a broken install.

## verify-client

| Code | Meaning | Fix |
|---|---|---|
| `verify_command_not_found` | The MCP server command in the client config is not executable. | Use an absolute path to `paleoast-agent-mcp`. |
| `verify_timeout` | The handshake did not finish in the timeout. | Check the install, then raise the timeout. |
| `mcp_not_installed` | The `mcp` package is missing from the interpreter. | `python -m pip install ".[agent]"` with the same Python. |
| `verify_failed` | Any other handshake failure. | Read the message; it names the exception. |

## Project

| Code | Meaning | Fix |
|---|---|---|
| `project_required` | No `--project`, `--default-project`, or `--registry` was given. | Pass `--project <dir>`. |
| `project_not_found` | The directory has no `project.json`. | Point at a project exported from the GUI or created by `project create`. |
| `project_exists` | Creating a project in a directory that already holds one. | Choose a new directory. |
| `project_creation_disabled` | `project_create` was called without `--allow-create`. | Start the server with `--allow-create`, or create the project with the CLI. |
| `project_creation_unavailable` | Registry mode does not allow creation on this server. | Use the CLI or the GUI export. |
| `project_create_failed` | The matrix could not be written. | Check disk space and permissions on the target directory. |
| `invalid_project` / `invalid_project_root` | `project.json` is malformed or the root is not a directory. | Re-export the project. |
| `unsupported_project_version` | The project was written by a newer PaleoAST. | Upgrade PaleoAST. |
| `duplicate_project_root` | The same root is registered twice in a registry. | Remove the duplicate entry. |
| `path_escape` | A requested path resolves outside the project root. | Use a path inside the project. |
| `permission_denied` | The process cannot read or write the path. | Fix file permissions or run under an account that owns the directory. |

## GUI Bridge and approval

| Code | Meaning | Fix |
|---|---|---|
| `bridge_unavailable` | The GUI is closed, or no project is bound to the Bridge. | Open PaleoAST and choose **File > Connect Agent Project...**. |
| `project_not_bound` | Patch preview opened before a project was bound. | Connect the project, then retry. |
| `bridge_error` | The Bridge returned a malformed or oversized response. | Retry; if it persists, restart PaleoAST. |
| `approval_required` | The patch needs a human decision in the GUI. | Choose **File > Preview Agent Patch...** and apply or reject it. |
| `stale_approval` | The GUI data changed, or the Bridge rebound, after the request. | Re-run the analysis and request approval again. |
| `patch_not_found` / `patch_exists` | The patch id is unknown, or already used. | Use the id from `patch_create`; pick a new id to create. |
| `patch_not_applied` / `patch_apply_failed` | The patch is not applied, or applying it failed. | Open the preview and apply it manually. |
| `already_rolled_back` | The active patch was already rolled back. | Nothing to do. |
| `baseline_conflict` | The working snapshot no longer matches the patch baseline. | Re-create the patch from the current baseline. |
| `client_capability_unsupported` | The client does not advertise Roots, Sampling, or Elicitation. | Use the plain project tools; those features are optional. |

## Jobs, snapshots, analysis

| Code | Meaning | Fix |
|---|---|---|
| `job_not_found` | Unknown `job_id`. | List jobs with `job_list`. |
| `job_cancelled` | The job was cancelled before a result arrived. | Re-run it. |
| `job_state_conflict` | The requested transition is not valid from the current state. | Poll `job_status` first. |
| `job_submit_failed` / `job_start_failed` | The worker could not be started. | Check the interpreter and the `[agent]` extra. |
| `job_manager_closed` | The server is shutting down. | Retry after restart. |
| `job_owner_busy` | The GUI is already handling another request for this job. | Wait for the current request to finish. |
| `analysis_not_found` | Unknown analysis name. | Call `catalog_list`. |
| `analysis_failed` | The analysis raised an error. | Read the `run_id` in the error details and inspect the run. |
| `invalid_parameters` / `invalid_workflow` / `invalid_seed` / `invalid_timeout` | Arguments failed validation. | Call `catalog_describe` for the parameter schema. |
| `snapshot_not_found` / `snapshot_exists` / `snapshot_busy` | Unknown snapshot, duplicate id, or a lock is held. | Use `snapshot_create` / `snapshot_work` with a fresh id. |
| `result_not_found` / `artifact_not_found` / `run_not_found` | The job has no result yet, or the id is wrong. | Poll `job_status` until it is terminal. |
| `result_mismatch` | The result does not match the stored manifest. | Re-run the analysis; do not trust the artifact. |

## Transport and protocol

| Code | Meaning | Fix |
|---|---|---|
| `invalid_json` | The request body is not valid JSON. | Fix the client payload. |
| `invalid_arguments` | Arguments failed schema validation (also used by the CLI for mutually exclusive flags). | Read the message; it names the offending argument. |
| `insufficient_scope` | The token lacks a required scope. | Request the missing scope from the OIDC provider. |
| `unsupported_type` | A value has a type the tool does not accept. | Send the documented type. |
| `invalid_sampling_response` | The client returned an unusable sampling result. | Retry, or avoid `plan_analysis`. |
| `resource_too_large` | The payload exceeds the server limit. | Read a narrower artifact or raise the limit. |
| `resource_io_error` / `io_error` | Reading or writing a resource failed. | Check the path and permissions. |
| `client_request_failed` | The client rejected a request (Roots, Sampling, Elicitation). | Confirm the client supports it. |

Codes that only appear inside storage or worker plumbing (`invalid_lock_root`,
`invalid_manifest`, `job_store_io_error`, `registry_io_error`,
`workflow_io_error`, `backup_missing`, `key_collision`, `non_finite_value`,
`invalid_matrix`, `invalid_patch`, `invalid_result`, `invalid_run_record`,
`invalid_job_record`, `invalid_identifier`, `invalid_command`,
`invalid_limit`, `invalid_offset`, `invalid_max_records`,
`invalid_max_workers`, `invalid_profile`, `invalid_json`,
`invalid_registry`, `invalid_registry_path`, `invalid_job_payload`,
`invalid_tolerance`, `invalid_project_name`, `job_cancel_watch_failed`,
`job_shutdown_failed`, `job_submit_failed`, `unsupported_project_version`)
mean the on-disk state is inconsistent. Report the code and the command that
produced it; do not hand-edit `project.json`.
