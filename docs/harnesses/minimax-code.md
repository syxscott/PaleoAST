# MiniMax Code

> **中文速览** · 配置：`~/.minimax/mcp.json`（仅用户级）。
> 生成：``paleoast-agent setup --project <项目> --client minimax-code``。
> 验证：`mcode mcp list --human`。
> 第一条提示词：检查 PaleoAST 项目，列出可用分析，用 seed 42 跑一次 PCA，先不要申请补丁。
> 正文为英文；错误码见 [harness-errors.md](harness-errors.md)。

## 1. Install

    python -m pip install ".[agent]"

## 2. Configure

MiniMax Code reads:

- Windows: %USERPROFILE%\.minimax\mcp.json
- macOS/Linux: ~/.minimax/mcp.json

    {
      "mcpServers": {
        "paleoast": {
          "type": "stdio",
          "command": "paleoast-agent-mcp",
          "args": ["--project", "/path/to/project"],
          "timeout": 600000
        }
      }
    }

Or generate it:

    paleoast-agent setup --project /path/to/project --client minimax-code

## 3. Verify

    mcode mcp list --human
    mcode mcp tools paleoast

## 4. First prompt

> 检查 PaleoAST 项目，列出可用分析，用 seed 42 跑一次 PCA，先不要申请补丁。

## 5. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Tool call times out | timeout too short | Raise it to 600000 ms |
| Tools not found | Server not enabled | Check the MCP service panel |
| bridge_unavailable | GUI closed or project not bound | Open PaleoAST and connect the project |
