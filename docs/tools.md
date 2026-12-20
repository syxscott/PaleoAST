# PaleoAST MCP tools

The PaleoAST MCP server (`paleoast-agent-mcp`) exposes typed project tools
over stdio, Streamable HTTP, or SSE. Every project tool also accepts an
optional `project_id` when the server was started with `--registry`; omit it
to use `--default-project`.

## Tool profiles and read-only mode

The server exposes a subset of tools chosen by `--profile`:

- `core` — project inspection, validation, catalog, and project listing.
- `analysis` — core plus snapshots, analysis/workflow jobs, results, and artifacts.
- `full` (default) — every tool, including project creation and patch approval.

`--read-only` removes any tool whose `readOnlyHint` is not true, so mutating
and approval tools (`project_create`, `project_create_guided`, `snapshot_create`,
`snapshot_work`, `analysis_run`, `workflow_run`, `job_cancel`, `patch_create`,
`patch_request_apply`, `patch_request_rollback`) are hidden. Use it for an
analysis-only session or a client that warns about too many tools.

## Tools

`project_list` is registered only when the server runs with `--registry`; the
other tools below are always available in the `full` profile.

| Tool | Read-only | Purpose | Example call |
|---|---|---|---|
| `project_list` | yes | List projects in a `--registry` server. | `{"name": "project_list", "arguments": {}}` |
| `project_inspect` | yes | Project name, revision, shape, label previews, and run count. | `{"name": "project_inspect", "arguments": {}}` |
| `project_create` | no | Create a project from a matrix payload when started with `--allow-create`. | `{"name": "project_create", "arguments": {"name": "demo", "matrix": {...}}}` |
| `project_validate` | yes | Validate the bound project and return its hash and summary. | `{"name": "project_validate", "arguments": {}}` |
| `data_summary` | yes | Project summary plus metadata counts. | `{"name": "data_summary", "arguments": {}}` |
| `catalog_list` | yes | Available analysis names, categories, and descriptions. | `{"name": "catalog_list", "arguments": {}}` |
| `catalog_describe` | yes | Analysis category, description, and parameter schema. | `{"name": "catalog_describe", "arguments": {"name": "pca"}}` |
| `snapshot_create` | no | Create an immutable base snapshot. | `{"name": "snapshot_create", "arguments": {"snapshot_id": "base_001"}}` |
| `snapshot_work` | no | Copy a base snapshot to a new working snapshot. | `{"name": "snapshot_work", "arguments": {"base_snapshot_id": "base_001", "working_snapshot_id": "agent_001"}}` |
| `analysis_run` | no | Start a background analysis and return `job_id`. | `{"name": "analysis_run", "arguments": {"working_snapshot_id": "agent_001", "analysis": "pca", "params": {}}}` |
| `workflow_run` | no | Start a background recipe and return `job_id`. | `{"name": "workflow_run", "arguments": {"working_snapshot_id": "agent_001", "steps": []}}` |
| `job_status` | yes | Poll status, progress, result summaries, or typed errors. | `{"name": "job_status", "arguments": {"job_id": "JOB_ID"}}` |
| `job_cancel` | no | Request cancellation and return the resulting status. | `{"name": "job_cancel", "arguments": {"job_id": "JOB_ID"}}` |
| `job_list` | yes | List persisted jobs with bounded pagination. | `{"name": "job_list", "arguments": {"limit": 20, "offset": 0}}` |
| `run_list` | yes | List compact run records with pagination. | `{"name": "run_list", "arguments": {"working_snapshot_id": "agent_001"}}` |
| `artifact_read` | yes | Return artifact path, SHA-256, and resource URI. | `{"name": "artifact_read", "arguments": {"working_snapshot_id": "agent_001", "path": "results/run.json"}}` |
| `result_read` | yes | Return a compact run record and resource URI. | `{"name": "result_read", "arguments": {"working_snapshot_id": "agent_001", "run_id": "run_001"}}` |
| `artifact_link` | yes | Return a text summary and a resource link for an artifact. | `{"name": "artifact_link", "arguments": {"working_snapshot_id": "agent_001", "path": "results/run.json"}}` |
| `result_link` | yes | Return a compact summary and a resource link for a result. | `{"name": "result_link", "arguments": {"working_snapshot_id": "agent_001", "run_id": "run_001"}}` |
| `patch_create` | no | Create a hashed patch from two snapshots. | `{"name": "patch_create", "arguments": {"base_snapshot_id": "base_001", "working_snapshot_id": "agent_001", "patch_id": "patch_001"}}` |
| `patch_preview` | yes | Return operations, hashes, run summaries, figures, and warnings. | `{"name": "patch_preview", "arguments": {"patch_id": "patch_001"}}` |
| `patch_request_apply` | no | Ask the GUI for approval; returns `approval_id` and `pending`. | `{"name": "patch_request_apply", "arguments": {"patch_id": "patch_001"}}` |
| `patch_request_rollback` | no | Ask the GUI to approve rollback of the active applied patch. | `{"name": "patch_request_rollback", "arguments": {"patch_id": "patch_001"}}` |
| `approval_status` | yes | Poll the GUI approval state. | `{"name": "approval_status", "arguments": {"approval_id": "APPROVAL_ID"}}` |
| `analysis_run_wait` | yes | Wait for a job while emitting MCP progress notifications. | `{"name": "analysis_run_wait", "arguments": {"job_id": "JOB_ID", "timeout_s": 300}}` |
| `client_roots` | yes | List roots advertised by a client that supports the Roots capability. | `{"name": "client_roots", "arguments": {}}` |
| `plan_analysis` | yes | Ask a sampling-capable client to plan from project and catalog metadata. | `{"name": "plan_analysis", "arguments": {"objective": "compare two taxa"}}` |
| `project_create_guided` | no | Elicit confirmation, then create a project. | `{"name": "project_create_guided", "arguments": {"name": "demo", "matrix": {...}}}` |

## Typical sequence

1. `project_inspect` or `data_summary` to confirm the bound project.
2. `catalog_list` then `catalog_describe` to learn the parameter schema.
3. `snapshot_create` then `snapshot_work` to get a writable snapshot.
4. `analysis_run` (or `workflow_run`) then `job_status` until terminal.
5. `result_read` or `artifact_read` to read the output.
6. `patch_create` then `patch_preview`, then `patch_request_apply` and
   `approval_status` to finish the approval loop.

## Resources

The server also registers `paleoast://project/summary`,
`paleoast://project/schema`, `paleoast://project/data`,
`paleoast://project/runs`, and the snapshot-scoped result/artifact URIs, plus
the `analysis_plan` and `result_summary` prompts. See
[agent-integration.md](agent-integration.md) for details.
