# PaleoAST Agent integration

PaleoAST's Agent integration exchanges a reproducible project with an external
Agent or MCP client. The Qt-free `paleoast_agent` package owns project validation,
snapshots, analysis, artifacts, and patches; the desktop application owns the
human approval decision.

## 1. What the integration does and does not do

The integration provides:

- A versioned on-disk project containing the current matrix, metadata, cached
  results, workflow recipe, figures, and run manifests.
- Immutable base snapshots and separate working copies for Agent analysis.
- A typed catalog of PaleoAST analyses, with parameter validation and optional
  random seeds.
- JSON command-line access and a local stdio MCP server.
- Patch previews with file operations, hashes, run summaries, warnings, and
  figure thumbnails.
- GUI-approved patch apply and rollback, with audit records and transaction
  recovery evidence when a filesystem swap cannot be completed.

It does **not**:

- Bundle a model, call a model provider, or provide a chat window.
- Execute arbitrary Python, shell commands, or model-generated code. There is
  no separate restricted-mode switch; the restriction is the typed CLI/MCP
  surface. Installed PaleoAST plugins are trusted Python code and still run
  with the user's privileges.
- Apply a patch automatically. The CLI and MCP server can request approval,
  but a person must approve in the running GUI.
- Turn stdio into a sandbox. The MCP process has the operating-system
  permissions of the account that launches it.
- Guarantee bit-identical output across different PaleoAST, Python, dependency,
  or platform versions. Run manifests record the information needed to assess
  reproducibility.

## 2. GUI: export, run an Agent, preview, approve, reject, or roll back

1. Load the data you want to analyze in PaleoAST.
2. Choose **File > Export Agent Project...** and select a new or empty
   directory. A non-empty directory is rejected.
3. Read the **Agent Data Export** confirmation. The export includes the current
   matrix, metadata, cached results, and project files, and an Agent may send
   this data to its model provider. The default answer is **No**.
4. After confirmation, PaleoAST creates the project and a base snapshot named
   `before_agent_001`, then binds the GUI Bridge to that directory.
5. Run your external Agent/MCP client against the exported project using the
   stdio command in section 4. PaleoAST does not have a **Run Agent** button;
   the MCP client is the Agent entry point.
6. The Agent should create a working snapshot, run analysis there, and create a
   patch. In PaleoAST, choose **File > Preview Agent Patch...** and select the
   patch JSON file.
7. Review the preview: each add/modify/delete operation and SHA-256, run
   summaries, warnings, and the first loadable PNG thumbnail. Choose **Apply
   Patch** to approve or **Cancel** to reject. No project change is made while
   the preview is open.
8. To undo the active applied patch, choose **File > Rollback Agent Patch...**,
   select the same patch, and confirm. PaleoAST restores the pre-apply project
   and reloads its matrix and cached results.

The GUI Bridge listens only on loopback at an OS-assigned port. While a project
is bound, `agent-bridge.json` in that project contains the connection address
and a secret token. Do not share or commit this file. Closing the GUI removes
the connection file when it still belongs to that Bridge.

## 3. CLI

Install the optional MCP extra if you also want `paleoast-agent-mcp`:

```bash
python -m pip install ".[agent]"
```

The CLI writes one JSON result to stdout. Typed errors are written as JSON to
stderr. Exit code `0` means success, `2` means invalid arguments or input, and
`1` means an execution/tool failure.

Inspect a project and list available analyses:

```bash
paleoast-agent project inspect --root /path/to/project
paleoast-agent catalog list
paleoast-agent catalog describe --name pca
```

Create a base snapshot and a working copy:

```bash
paleoast-agent snapshot create --root /path/to/project --id base_001
paleoast-agent snapshot work --root /path/to/project --base base_001 --id agent_001
```

Run one analysis synchronously. `--params` is a JSON object and `--seed` is
optional:

```bash
paleoast-agent analysis run --root /path/to/project --work agent_001 --analysis pca --params '{"n_components": 2}' --seed 123
```

Run a recipe from inside the working snapshot. The recipe must be an object
with a `steps` list; each step names an `analysis` and may contain `params`:

```bash
paleoast-agent workflow run --root /path/to/project --work agent_001 --recipe workflows/custom.json --seed 123
```

Create and preview a patch:

```bash
paleoast-agent patch create --root /path/to/project --base base_001 --work agent_001 --id patch_001
paleoast-agent patch preview --root /path/to/project --id patch_001
```

Request GUI approval or query an approval. These commands require the exported
project to be bound to a running PaleoAST GUI Bridge:

```bash
paleoast-agent patch request-apply --root /path/to/project --id patch_001
paleoast-agent approval status --root /path/to/project --id APPROVAL_ID
paleoast-agent patch request-rollback --root /path/to/project --id patch_001
```

There is intentionally no CLI command that applies a patch without approval.
Snapshot, patch, and run identifiers must be short safe path segments: start
with a letter or digit, then use letters, digits, `_`, or `-` (maximum 64
characters).

## 4. MCP stdio

Install the `agent` extra and launch the server with an absolute project path:

```bash
python -m pip install ".[agent]"
paleoast-agent-mcp --project /path/to/project
```

An MCP client should own the process and communicate over stdin/stdout. A
typical stdio server configuration is:

```json
{
  "command": "paleoast-agent-mcp",
  "args": ["--project", "/absolute/path/to/project"]
}
```

Do not run the server interactively for normal use, and do not treat its
stdout as a log channel; it is the MCP wire stream. The declared optional
dependency is exactly `mcp>=1.26,<2`.

### Tools

| Tool | Arguments | Purpose |
|---|---|---|
| `project_inspect` | none | Project name, revision, shape, label previews, and run count. |
| `data_summary` | none | Project summary plus metadata counts. |
| `catalog_list` | none | Available analysis names, categories, and descriptions. |
| `catalog_describe` | `name` | Analysis category, description, and parameter schema. |
| `snapshot_create` | `snapshot_id` | Create an immutable base snapshot. |
| `snapshot_work` | `base_snapshot_id`, `working_snapshot_id` | Copy a base snapshot to a new working snapshot. |
| `analysis_run` | `working_snapshot_id`, `analysis`, `params`, optional `seed`, `timeout_s` | Start a background analysis and return `job_id`; timeout is a positive finite number of seconds. |
| `workflow_run` | `working_snapshot_id`, `steps`, optional `seed`, `timeout_s` | Start a background recipe and return `job_id`; timeout is a positive finite number of seconds. |
| `job_status` | `job_id` | Poll status, progress, result summaries, or typed errors. |
| `job_cancel` | `job_id` | Request cancellation and return the resulting status. |
| `artifact_read` | `working_snapshot_id`, `path` | Return artifact path, SHA-256, and resource URI. |
| `result_read` | `working_snapshot_id`, `run_id` | Return a compact run record and resource URI. |
| `patch_create` | `base_snapshot_id`, `working_snapshot_id`, `patch_id` | Create a patch from two snapshots. |
| `patch_preview` | `patch_id` | Return operations, hashes, run summaries, figures, and warnings. |
| `patch_request_apply` | `patch_id` | Ask the GUI for approval; returns `approval_id` and `pending`. |
| `patch_request_rollback` | `patch_id` | Ask the GUI to approve rollback of the active applied patch. |
| `approval_status` | `approval_id` | Poll the GUI approval state. |

### Resources

- `paleoast://project/summary`
- `paleoast://project/schema`
- `paleoast://project/data`
- `paleoast://project/runs`
- `paleoast://snapshot/{snapshot_id}/results`
- `paleoast://snapshot/{snapshot_id}/result/{run_id}`
- `paleoast://snapshot/{snapshot_id}/artifact/{artifact_path}`

Resource paths are project-relative and URL-encoded where required. MCP tool
failures are returned as structured error objects; resource failures surface as
an error whose message contains the structured JSON error.

## 5. Project package layout and reproducibility manifest

A newly exported project has this layout:

```text
project.json
data/matrix.json
workflows/recipe.json
results/
figures/
manifests/
snapshots/
patches/
.paleoast/
```

`project.json` declares `format = paleoast_project_v1` and
`schema_version = 1`, together with the current revision, timestamps, current
matrix/workflow paths, and run history. Runtime files appear as they are used:

- `results/*.json` contains run records; failed runs can also have a `.log`.
- `figures/` contains generated PNG/SVG artifacts.
- `manifests/<run_id>.json` contains the reproducibility manifest.
- `snapshots/<id>/` contains base or working project copies.
- `patches/<patch_id>.json` contains the proposed file operations and hashes.
- `.paleoast/apply-journal.json` records the active applied or rolled-back
  transaction.
- `audit.jsonl` records tool, actor, status, detail keys, and hashes rather
  than raw parameter values or Bridge tokens.
- `agent-bridge.json` exists only while the GUI Bridge is bound to the
  project.

Each run manifest records `run_id`, `analysis`, `params`, `input_hash`, the
PaleoAST and Python versions, start/finish times, duration, `seed`,
`seed_reason`, status, warnings, error, and artifact paths/kinds/SHA-256
hashes. If no seed is supplied, `seed_reason` is
`caller_did_not_supply_seed`. Compare the stable semantic fields when checking
reproducibility; timestamps, durations, and artifact ordering are not stable.

Project and snapshot hashes exclude `snapshots`, `patches`, `audit.jsonl`,
`agent-bridge.json`, and `.paleoast`. The manifest does not pin every
third-party dependency version, so retain the Python environment used for a
published analysis as well.

## 6. Security boundaries

- **Restricted surface:** CLI and MCP expose project operations and catalog
  analyses, not arbitrary code execution. Workflow recipes are data, not Python.
  Only install trusted PaleoAST plugins and dependencies.
- **Project-root boundary:** internal paths must be safe relative paths.
  Absolute paths, parent traversal, Windows drive/ADS syntax, backslashes, NUL
  bytes, and symlinks resolving outside the project are rejected. The project
  root itself is chosen by the user or MCP configuration.
- **Stdio is not a sandbox:** the server and its spawned analysis processes
  run with the user's filesystem and network permissions. Project resources
  can be read by the MCP client, and the client or Agent may send project data
  to its model provider. Use a dedicated account or OS/container isolation for
  untrusted projects.
- **Data egress:** GUI export requires explicit confirmation and defaults to
  **No**. MCP server instructions also warn that project data may be sent to
  the model provider.
- **Bridge:** the GUI Bridge is loopback-only and token-authenticated. The
  token is a local secret, not a user credential. The Bridge is not a public or
  remote API.
- **Approval:** CLI/MCP apply and rollback operations only request approval.
  The GUI performs the mutation after a person approves. Pending approvals are
  in memory and are invalidated if the GUI binds a different project or its matrix/cache
  state changes after export. Approval is bound to the exported GUI state hash.
- **Audit:** audit entries contain hashes and key names, not raw parameter
  values or Bridge tokens. CLI/MCP audit writes are best-effort: an audit I/O
  failure is logged without changing an already-successful operation into a
  failure. GUI Bridge responses expose `audit_error` separately. Audit records
  are operational metadata, not a tamper-proof security log.

## 7. Rollback and conflict behavior

A patch records its base snapshot, working snapshot, base hash, input matrix
hash, and per-file operations/hashes. Previewing lists the proposed changes;
requesting apply revalidates them.

Before apply, PaleoAST checks that:

1. The base snapshot still matches the patch's `base_hash`.
2. The current project matches that same baseline.
3. The working matrix and every changed file match their recorded hashes.

A mismatch fails with `baseline_conflict` or `patch_content_mismatch`; the
project is not changed. Do not edit the exported project between creating the
base snapshot and requesting apply. After a legitimate edit, create a fresh
base snapshot, working copy, and patch from the new state.

Apply creates a `before_apply_*` backup snapshot and swaps in a staged copy.
Rollback is limited to the active applied transaction recorded in
`.paleoast/apply-journal.json`; it is not an arbitrary history restore. It
restores the backup, preserves snapshots/patches and runtime audit/Bridge
files, increments the revision, appends a `rolled_back` history entry, and
marks the journal `rolled_back`. A second rollback fails with
`already_rolled_back`; a patch that is not the active transaction fails with
`patch_not_applied`.

Failed apply or rollback attempts restore the previous project root when
possible. If restoration itself fails, PaleoAST reports
`transaction_recovery_required` and preserves a sibling transaction directory.
Do not delete that directory; it contains the old/failed roots needed for
manual recovery.

## 8. Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| GUI Agent actions are disabled or report `bridge_unavailable` | The loopback Bridge could not start or was closed. | Restart PaleoAST, confirm local socket access is allowed, and export the project again. Do not recreate `agent-bridge.json` by hand. |
| MCP apply/rollback cannot connect | The GUI is closed, another project is bound, or the connection file is stale. | Keep PaleoAST open on the exported project and retry. A clean GUI close removes its connection file. |
| `baseline_conflict` | The base snapshot or current project changed after patch creation. | Create a new base snapshot, working copy, and patch from the current state; do not bypass the hash check. |
| `patch_content_mismatch` | A working file or matrix no longer matches the patch hash. | Recreate the working snapshot and patch from trusted files. |
| `unsupported_project_version` | The project schema is newer than this PaleoAST build. | Use a matching PaleoAST version or re-export from the GUI. Do not hand-edit `schema_version`. |
| MCP SDK import failure | The optional `agent` extra is missing or installed in another interpreter. | Run `python -m pip install ".[agent]"` with the same Python used for `paleoast-agent-mcp`, then check `paleoast-agent-mcp --help`. |
| Approval remains `pending` | No person has decided in the GUI, or the GUI was restarted. | Return to the open preview/rollback dialog. Restarting loses in-memory approvals; request a new approval. |
| `stale_approval` | GUI data changed after export or the Bridge rebound to another project. | Discard the old approval and export/request again from the current GUI state. |
| `patch_not_applied` or `backup_missing` | The patch is not the active applied transaction, or its backup snapshot is missing. | Roll back the active patch first, or restore a known-good project copy. |
| `path_escape` | A path is absolute, contains traversal/drive/ADS syntax, or uses an escaping symlink. | Use a project-relative path and keep all linked content inside the project root. |
| `transaction_recovery_required` | The filesystem swap and restoration both failed. | Stop writing to the project, retain the reported transaction directory, and recover from its preserved roots with support. |
