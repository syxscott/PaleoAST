# PaleoAST analyses

PaleoAST exposes a typed MCP surface. It does not execute arbitrary Python or
shell commands, and it never applies a patch without a person approving it in
the PaleoAST desktop app.

## Setup

1. Export the project from PaleoAST with **File > Export Agent Project...**.
2. Add the server to `%USERPROFILE%\.codebuddy\mcp.json` (WorkBuddy Code IDE
   reads the user-level file for every project):

   ```json
   {
     "mcpServers": {
       "paleoast": {
         "type": "stdio",
         "command": "paleoast-agent-mcp",
         "args": ["--project", "C:/path/to/paleoast-project"]
       }
     }
   }
   ```

3. Open **Settings > MCP > My MCP** and confirm the server is connected.
4. If the project was created by the CLI or MCP `project_create` tool, open
   PaleoAST and choose **File > Connect Agent Project...** before asking for
   approval.

## Workflow

1. `project_inspect` -> `catalog_describe` -> `snapshot_create` ->
   `snapshot_work`.
2. `analysis_run` with an explicit `seed` when the analysis is stochastic.
3. `analysis_run_wait` or poll `job_status`. Long analyses can exceed the
   client's tool timeout; prefer the job tools.
4. `result_read` for the compact result; read the linked resource only when
   the full record is needed.
5. `patch_create` -> `patch_preview` -> `patch_request_apply`.
6. Poll `approval_status`; report success only when it says `applied`.

## Rules

- Do not edit project files by hand; the hash checks will reject the project.
- Do not read the full matrix into the conversation. Use `data_summary` and
  the `paleoast://project/schema` resource.
- A returned `patch_request_apply` is a request, not an applied patch.
- WorkBuddy does not expand environment variables in `env` or `headers`;
  put absolute paths in `args` and keep tokens out of the config file.
