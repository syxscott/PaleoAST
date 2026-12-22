# Claude Code

> **中文速览** · 配置：`<project>/.mcp.json`（项目级）或 `~/.claude.json`（用户级）。
> 生成：``paleoast-agent setup --project <项目> --client claude-code --scope project``。
> 验证：`claude mcp list` 显示 `Connected`。
> 第一条提示词：Inspect the PaleoAST project, list the available analyses, and run PCA with seed 42 on a working snapshot. Do not apply any patch until I approve it.
> 正文为英文；错误码见 [harness-errors.md](harness-errors.md)。

## 1. Install

    python -m pip install ".[agent]"

Confirm the server executable is on PATH:

    paleoast-agent-mcp --help

## 2. Configure

Project scope (recommended for one exported project):

    claude mcp add --scope project paleoast -- paleoast-agent-mcp --project /path/to/project

User scope:

    claude mcp add --scope user paleoast -- paleoast-agent-mcp --project /path/to/project

Or let PaleoAST write the config:

    paleoast-agent setup --project /path/to/project --client claude-code --scope project

## 3. Verify

    claude mcp list
    paleoast-agent doctor --project /path/to/project

The server should show Connected. A project-scoped server may show
Pending approval until you approve it in the session.

## 4. First prompt

> Inspect the PaleoAST project, list the available analyses, and run PCA with
> seed 42 on a working snapshot. Do not apply any patch until I approve it.

## 5. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Pending approval | Project-scoped server not approved | Approve it in the Claude Code session |
| Failed to connect | paleoast-agent-mcp not on PATH | Use the absolute path or reinstall the agent extra |
| project_not_found | Wrong --project path | Point at a directory containing project.json |
| bridge_unavailable | GUI closed or project not bound | Open PaleoAST and choose File > Connect Agent Project... |
