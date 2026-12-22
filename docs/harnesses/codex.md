# Codex

> **中文速览** · 配置：`<project>/.codex/config.toml`（项目级）或 `~/.codex/config.toml`（用户级）。
> 生成：``paleoast-agent setup --project <项目> --client codex --scope project``。
> 验证：`codex mcp list`。
> 第一条提示词：Inspect the PaleoAST project, describe the PCA parameters, run it with seed 42, and show the compact result. Do not request patch approval yet.
> 正文为英文；错误码见 [harness-errors.md](harness-errors.md)。

## 1. Install

    python -m pip install ".[agent]"

## 2. Configure

User scope:

    codex mcp add paleoast -- paleoast-agent-mcp --project /path/to/project

Project scope (trusted project only): move the generated block to
<project>/.codex/config.toml, or let PaleoAST write it:

    paleoast-agent setup --project /path/to/project --client codex --scope project

The TOML block is:

    [mcp_servers.paleoast]
    command = "paleoast-agent-mcp"
    args = ["--project", "/path/to/project"]
    startup_timeout_sec = 30
    tool_timeout_sec = 600

## 3. Verify

    codex mcp list
    paleoast-agent doctor --project /path/to/project

## 4. First prompt

> Inspect the PaleoAST project, describe the PCA parameters, run it with seed
> 42, and show the compact result. Do not request patch approval yet.

## 5. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Handshake timeout | Default 60s too short | Raise tool_timeout_sec |
| Project not trusted | Project-scoped config ignored | Trust the project or use user scope |
| bridge_unavailable | GUI closed or project not bound | Open PaleoAST and connect the project |
