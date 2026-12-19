---
name: paleoast
description: Run PaleoAST paleontological analyses through the MCP server and approve resulting patches in the desktop app. Use when the user asks for PCA, PCoA, NMDS, diversity, clustering, stratigraphy, or another PaleoAST analysis on an exported project.
---

# PaleoAST analyses

The PaleoAST MCP server exposes a typed, read-mostly analysis surface. It does
not execute arbitrary Python or shell commands, and it never applies a patch
without a person approving it in the PaleoAST desktop app.

## Before the first call

1. Export the project from PaleoAST with **File > Export Agent Project...**.
2. Start Claude Code in that project directory, or point the server at it with
   `--project <absolute path>`.
3. If the project was created by the CLI or MCP `project_create` tool, open
   PaleoAST and choose **File > Connect Agent Project...** to bind it before
   asking for approval.

## Workflow

1. `project_inspect` to confirm the project, shape, and run count.
2. `catalog_describe` for the analysis you intend to run. Use the returned
   parameter schema; do not invent parameters.
3. `snapshot_create` for an immutable base, then `snapshot_work` for a
   working copy.
4. `analysis_run` with the working snapshot id, analysis name, params, and an
   explicit `seed` when the analysis is stochastic.
5. `analysis_run_wait` (or poll `job_status`) until the job reaches a
   terminal state. Long analyses can exceed the client's default tool timeout;
   prefer the job tools over a single blocking call.
6. `result_read` for the compact result, then read the linked resource when
   the full record is needed.
7. `patch_create` from the base and working snapshots, then `patch_preview`.
8. `patch_request_apply` only when the user has reviewed the preview.
   `approval_status` must report `applied` before you tell the user the
   project changed.

## Rules

- Never edit `project.json`, `data/matrix.json`, snapshots, or patches by
  hand. The hash checks will reject the project.
- Do not read the full matrix into the conversation. Use `data_summary` and
  `project/schema`; read `paleoast://project/data` only when the user asks
  for the raw values.
- Do not claim a patch was applied because the request returned. The request
  only queues a GUI approval.
- If the client does not support Roots, Sampling, or Elicitation, the
  corresponding tools return `client_capability_unsupported`; continue with
  the plain project tools.
