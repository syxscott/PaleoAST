# VS Code

> **中文速览** · 配置：`<project>/.vscode/mcp.json`（项目级，注意是 `servers` 键）或 `%APPDATA%\Code\User\mcp.json`（用户级）。
> 生成：``paleoast-agent setup --project <项目> --client vscode --scope project``。
> 验证：Chat > MCP 面板显示已连接。
> 第一条提示词：Inspect the PaleoAST project, list the available analyses, and run PCA with seed 42. Do not apply any patch until I approve it.
> 正文为英文；错误码见 [harness-errors.md](harness-errors.md)。

## 1. Install

    python -m pip install ".[agent]"

## 2. Configure

Project scope: <project>/.vscode/mcp.json
User scope:

- Windows: %APPDATA%\Code\User\mcp.json
- macOS: ~/Library/Application Support/Code/User/mcp.json
- Linux: ~/.config/Code/User/mcp.json

VS Code uses the servers key, not mcpServers:

    {
      "servers": {
        "paleoast": {
          "type": "stdio",
          "command": "paleoast-agent-mcp",
          "args": ["--project", "/path/to/project"]
        }
      }
    }

Or generate it:

    paleoast-agent setup --project /path/to/project --client vscode --scope project

## 3. Verify

Open Chat > MCP (or run the MCP command palette action) and confirm the
server is connected.

## 4. First prompt

> Inspect the PaleoAST project, list the available analyses, and run PCA with
> seed 42. Do not apply any patch until I approve it.

## 5. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Server not listed | Used mcpServers instead of servers | Use the servers key |
| Failed to connect | paleoast-agent-mcp not on PATH | Use the absolute path |
| bridge_unavailable | GUI closed or project not bound | Open PaleoAST and connect the project |
