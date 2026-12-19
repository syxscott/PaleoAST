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
- JSON command-line access and MCP transports over stdio, Streamable HTTP, or SSE.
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

   If the project was created by `paleoast-agent project create` or the MCP
   `project_create` tool, choose **File > Connect Agent Project...** instead
   of exporting. The GUI loads the project's matrix and cached results and
   binds the Bridge, so the approval dialog can find that project's patches.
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

Approval transactions and their audit/project IO run on a Bridge worker thread,
so the window stays responsive. The preview closes only after a successful
apply. Project rebind/export is rejected while an approval transaction is in
progress; if the GUI data changes during the transaction, the project update is
not pushed over those edits.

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
`1` means an execution/tool failure. Use `paleoast-agent --help` for the full
command tree or `paleoast-agent --version` for the installed package version.

Create a project without the GUI from a PaleoAST matrix JSON file. `import` is an
alias whose project name defaults to the destination directory name:

```bash
paleoast-agent project create --root /path/to/new-project --name demo --matrix /path/to/matrix.json
paleoast-agent project import --root /path/to/imported-project --matrix /path/to/matrix.json
paleoast-agent project validate --root /path/to/project
```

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

Pass `--timeout SECONDS` to run through the persistent Job manager. The command
still waits for completion, but the job record can be inspected or cancelled
from another terminal:

```bash
paleoast-agent analysis run --root /path/to/project --work agent_001 --analysis pca --params '{"n_components": 2}' --timeout 300
paleoast-agent job list --root /path/to/project --limit 20 --offset 0
paleoast-agent job status --root /path/to/project --id JOB_ID
paleoast-agent job cancel --root /path/to/project --id JOB_ID
paleoast-agent job wait --root /path/to/project --id JOB_ID --timeout 300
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

Manage a standalone multi-project registry without starting the GUI or MCP
server. Registry paths are independent of any project; registered roots must
already exist:

```bash
paleoast-agent registry add --registry /path/to/projects.json --id demo --root /path/to/project --name "Demo project"
paleoast-agent registry list --registry /path/to/projects.json
paleoast-agent registry resolve --registry /path/to/projects.json --id demo
paleoast-agent registry remove --registry /path/to/projects.json --id demo
```

Verify a stored run against a baseline run, or export the exact installed
Python distribution versions for later reproduction:

```bash
paleoast-agent repro verify --root /path/to/project --run RUN_ID --baseline BASELINE_RUN_ID --rtol 1e-7 --atol 1e-12
paleoast-agent repro export-lock --output /path/to/environment-lock.json
python scripts/repro_matrix.py
```

The verifier ignores run identity, timestamps, durations, artifact ordering,
and byte-level artifact hashes, while comparing semantic manifest/result
values with explicit numeric tolerances. It reports environment, artifact,
result, and semantic differences separately.

## 4. MCP transports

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
dependencies are `mcp>=1.26,<2` and `PyJWT[crypto]>=2.10,<3`.

### Harness clients

Ready-to-adapt configs and skills for Claude Code, Codex, WorkBuddy Code IDE,
and MiniMax Code live in `harness/`; the step-by-step guide is
`docs/harnesses.md`. Generate and check a config with:

```bash
paleoast-agent setup --project /path/to/project --client claude-code
paleoast-agent doctor --project /path/to/project
```

`setup` merges the entry into the client's config, writes a `.bak` copy
first, and never prints the rest of the user's config. `--read-only` exposes
only read-only tools.

### Streamable HTTP and SSE

Use `--transport streamable-http` for the `/mcp` endpoint or `--transport sse`
for the legacy `/sse` endpoint. Both default to `127.0.0.1:8000`:

```bash
paleoast-agent-mcp --project /path/to/project --transport streamable-http --host 127.0.0.1 --port 8000
paleoast-agent-mcp --project /path/to/project --transport sse --host 127.0.0.1 --port 8000
```

Set `PALEOAST_MCP_TOKEN` to require a static Bearer token. The environment
variable is preferred because `--auth-token` can expose the token in process
listings. A non-loopback bind address requires both a token and at least one
`--allowed-host` value; repeat `--allowed-host` and `--allowed-origin` as needed.
Loopback defaults allow only local Host/Origin values and enable DNS-rebinding
protection; both bare loopback values (default ports) and explicit ports are
accepted. The built-in listener speaks plain HTTP, so use a TLS reverse proxy
or a trusted private network for remote deployments.

For a remote deployment, set `--public-url` to the absolute HTTP(S) URL clients
actually use, for example `https://paleoast.example/mcp`, and set
`--allowed-host` to the public Host. That URL is advertised in
protected-resource metadata. When binding to `0.0.0.0` or `::` without
`--public-url`, metadata discovery is disabled and 401 responses omit
`resource_metadata`; Bearer authentication remains required.

For OIDC/JWT authentication, configure an issuer and audience instead of a
static token. The verifier accepts asymmetric JWT algorithms only, validates
issuer/audience/expiry/not-before, caches and rotates JWKS on unknown `kid`,
and enforces any required scopes. Issuer and JWKS URLs must use HTTPS except
on loopback hosts:

```bash
paleoast-agent-mcp --project /path/to/project --transport streamable-http \
  --host 0.0.0.0 --port 8000 --public-url https://paleoast.example/mcp \
  --allowed-host paleoast.example --oidc-issuer https://idp.example/realms/paleoast \
  --oidc-audience paleoast-agent --oidc-scope analysis:read --oidc-scope analysis:run
```

TLS can be terminated directly by the listener with `--tls-cert` and
`--tls-key`, or by a trusted reverse proxy. HTTP listeners also expose an
unauthenticated liveness endpoint at `/healthz` and Prometheus counters at
`/metrics` (override with `--metrics-path`). `--rate-limit N` enables a
per-client-IP token bucket of N requests/minute; `--rate-limit-burst`
controls the burst size and defaults to N. Health and metrics routes are not
rate limited. The limiter and counters are process-local, so use a proxy or
external metrics stack for multi-process deployments.

To create a project through MCP, start an empty destination with
`--allow-create` and call `project_create`. Without that flag the tool returns
`project_creation_disabled`.

### Tools

| Tool | Arguments | Purpose |
|---|---|---|
| `project_list` | none | List projects in a `--registry` server. |
| `project_inspect` | none | Project name, revision, shape, label previews, and run count. |
| `project_create` | `name`, `matrix` | Create a project from a matrix payload when started with `--allow-create`. |
| `project_validate` | none | Validate the bound project and return its content hash and summary. |
| `data_summary` | none | Project summary plus metadata counts. |
| `catalog_list` | none | Available analysis names, categories, and descriptions. |
| `catalog_describe` | `name` | Analysis category, description, and parameter schema. |
| `snapshot_create` | `snapshot_id` | Create an immutable base snapshot. |
| `snapshot_work` | `base_snapshot_id`, `working_snapshot_id` | Copy a base snapshot to a new working snapshot. |
| `analysis_run` | `working_snapshot_id`, `analysis`, `params`, optional `seed`, `timeout_s` | Start a background analysis and return `job_id`; timeout is a positive finite number of seconds. |
| `workflow_run` | `working_snapshot_id`, `steps`, optional `seed`, `timeout_s` | Start a background recipe and return `job_id`; timeout is a positive finite number of seconds. |
| `job_status` | `job_id` | Poll status, progress, result summaries, or typed errors. |
| `job_cancel` | `job_id` | Request cancellation and return the resulting status. |
| `job_list` | optional `limit`, `offset` | List persisted jobs with bounded pagination. |
| `artifact_read` | `working_snapshot_id`, `path` | Return artifact path, SHA-256, and resource URI. |
| `result_read` | `working_snapshot_id`, `run_id` | Return a compact run record and resource URI. |
| `run_list` | optional `working_snapshot_id`, `limit`, `offset` | List compact run records with pagination. |
| `patch_create` | `base_snapshot_id`, `working_snapshot_id`, `patch_id` | Create a patch from two snapshots. |
| `patch_preview` | `patch_id` | Return operations, hashes, run summaries, figures, and warnings. |
| `patch_request_apply` | `patch_id` | Ask the GUI for approval; returns `approval_id` and `pending`. |
| `patch_request_rollback` | `patch_id` | Ask the GUI to approve rollback of the active applied patch. |
| `approval_status` | `approval_id` | Poll the GUI approval state. |
| `analysis_run_wait` | `job_id`, optional `timeout_s`, `poll_interval_s` | Wait for a job while emitting MCP progress notifications. |
| `client_roots` | none | List roots advertised by a client that supports the Roots capability. |
| `plan_analysis` | `objective`, optional `analysis`, `working_snapshot_id`, `max_tokens` | Ask a sampling-capable client to plan from project summary and catalog metadata only. |
| `project_create_guided` | `name`, `matrix` | Elicit confirmation, then delegate to the audited `project_create` tool. |

Every project tool also accepts an optional `project_id` when the server was
started with `--registry`; omit it to use `--default-project`.

The server also registers the `analysis_plan` and `result_summary` prompts,
plus completion handlers for analysis names and snapshot identifiers. Client
capability requests fail with `client_capability_unsupported` when the client
does not advertise Roots, Sampling, or Elicitation.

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
an error whose message contains the structured JSON error. List resources are
limited to 100 items and artifact resources to 16 MiB; use `run_list` to paginate
larger result sets.

Jobs are persisted under `.paleoast/jobs/` with a default retention limit of 200
terminal records; active queued/running records may temporarily exceed that
limit and are never pruned. Each record carries an owner PID and instance ID,
and the Manager holds an OS-level owner lock. Starting an MCP server marks only
queued/running records whose owner lock is no longer held as `job_interrupted`;
jobs owned by another live Manager are left untouched. CLI job commands do not
perform this recovery, so they cannot interrupt another active server's jobs.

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
- `.paleoast/jobs/` contains persistent Job records and cancellation markers.
- `audit.jsonl` records tool, actor, status, detail keys, and hashes rather
  than raw parameter values or Bridge tokens.
- `agent-bridge.json` exists only while the GUI Bridge is bound to the
  project.

Each run manifest records `run_id`, `analysis`, `params`, `input_hash`, the
PaleoAST and Python versions, start/finish times, duration, `seed`,
`seed_reason`, status, warnings, error, and artifact paths/kinds/SHA-256
hashes. The `software` field also records platform, machine, and available
third-party dependency versions. The `plugin` field records the plugin module,
qualified class name, category, description, and a best-effort SHA-256 hash of
the bound `analyze` callable source block (including decorators when available).
If no seed is supplied, `seed_reason` is
`caller_did_not_supply_seed`. Compare the stable semantic fields when checking
reproducibility; timestamps, durations, and artifact ordering are not stable.

Project and snapshot hashes exclude `snapshots`, `patches`, `audit.jsonl`,
`agent-bridge.json`, and `.paleoast`. The manifest records the dependencies that
are installed and relevant to the run, but it is not a complete environment
lock; use `paleoast-agent repro export-lock` to capture exact installed
distribution versions and retain the Python environment used for a published
analysis as well.

## 6. Security boundaries

- **Restricted surface:** CLI and MCP expose project operations and catalog
  analyses, not arbitrary code execution. Workflow recipes are data, not Python.
  Only install trusted PaleoAST plugins and dependencies.
- **Project-root boundary:** internal paths must be safe relative paths.
  Absolute paths, parent traversal, Windows drive/ADS syntax, backslashes, NUL
  bytes, and symlinks resolving outside the project are rejected. Run-result
  listing rejects symbolic links and junctions entirely. The project root itself
  is chosen by the user or MCP configuration.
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
- **HTTP/SSE:** loopback listeners enable DNS-rebinding protection and local
  Host/Origin allowlists. Non-loopback listeners require a static Bearer token
  or OIDC configuration and an explicit Host allowlist. TLS can be terminated
  by the listener with `--tls-cert`/`--tls-key` or by a trusted reverse proxy;
  keep plain HTTP on a trusted private network only. Never commit tokens or
  place them in client URLs.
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
| `job_interrupted` | An MCP server recovered queued/running records whose owner Manager was no longer alive. | Inspect the job record and rerun from a valid working snapshot if needed. |
| HTTP `401` | The Bearer token is missing or incorrect. | Set `PALEOAST_MCP_TOKEN` for the server and send the same token in the client Authorization header. |
| Wildcard-bind `401` has no `resource_metadata` | `--public-url` was not configured, so discovery metadata is intentionally omitted. | Set `--public-url` to the absolute URL clients use and allow its Host with `--allowed-host`. |
| HTTP `421` or `403` | The Host or Origin header is not allowed. | Add the exact deployment host/origin with `--allowed-host`/`--allowed-origin`; do not disable DNS-rebinding protection. |
| `resource_too_large` | A list resource exceeds 100 items or an artifact exceeds 16 MiB. | Use `run_list` pagination or read the artifact from the project filesystem. |

## 9. Multi-project MCP mode

Single-project mode remains the default. For a long-lived server, create a
standalone registry and start with `--registry`; `--default-project` selects
the project used when a tool call omits `project_id`:

```bash
paleoast-agent-mcp --registry /path/to/projects.json --default-project demo --transport streamable-http
```

Every project tool accepts an optional `project_id`. The server resolves the
root through the registry for each call, audits against that project, and
keeps Job managers isolated per root. Project-scoped resource aliases use
`paleoast://projects/{project_id}/...`; the original `paleoast://project/...`
and `paleoast://snapshot/...` URIs continue to address the default project.

## 10. Reproducibility verification

Use `paleoast-agent repro verify` to compare two runs in the same project.
The command exits 0 when semantic results match within the requested
tolerances and 1 when they do not. Use `paleoast-agent repro export-lock` to
capture exact installed distribution versions without environment variables.
`scripts/repro_matrix.py` runs PCA, PCoA, and NMDS twice with a fixed seed and
fails if any semantic comparison differs.

A matching result is evidence of repeatability in the recorded environment,
not proof of cross-platform or cross-version bit identity.

## 11. Deployment assets

The repository includes:

- `deploy/Dockerfile` and `deploy/docker-compose.yml` for a non-root,
  read-only container bound to loopback by default.
- `deploy/paleoast-agent-mcp.service` for a hardened systemd unit.
- `deploy/nginx.conf.example` for TLS reverse-proxy deployment.
- `deploy/install-windows-service.ps1` for a low-privilege Windows Service.
- `examples/mcp_client.py` for a minimal official-SDK stdio client.

The container Compose file requires `PALEOAST_MCP_TOKEN` at runtime and uses
`/healthz` for its health check. Remote deployments should terminate TLS at
a trusted proxy or configure `--tls-cert`/`--tls-key`, use OIDC or a static
Bearer token, and keep tokens out of command lines, images, and source control.
