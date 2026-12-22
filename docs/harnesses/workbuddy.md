# WorkBuddy Code IDE

> **中文速览** · 配置：`~/.codebuddy/mcp.json`（仅用户级）。
> 生成：``paleoast-agent setup --project <项目> --client workbuddy``。
> 验证：Settings > MCP > My MCP 显示已连接。
> 第一条提示词：检查 PaleoAST 项目，列出可用分析，用 seed 42 跑一次 PCA，先不要申请补丁。
> 正文为英文；错误码见 [harness-errors.md](harness-errors.md)。

## 1. Install

    python -m pip install ".[agent]"

## 2. Configure

WorkBuddy reads the user-level file:

- Windows: %USERPROFILE%\.codebuddy\mcp.json
- macOS/Linux: ~/.codebuddy/mcp.json

Some builds read ~/.workbuddy/mcp.json; paleoast-agent setup detects both and
prefers .codebuddy.

    {
      "mcpServers": {
        "paleoast": {
          "type": "stdio",
          "command": "paleoast-agent-mcp",
          "args": ["--project", "/path/to/project"]
        }
      }
    }

Or generate it:

    paleoast-agent setup --project /path/to/project --client workbuddy

## 3. Verify

Open Settings > MCP > My MCP and confirm the server is connected. The switch
in the input panel shows connection state; the settings switch shows whether
the config is enabled.

## 4. First prompt

> 检查 PaleoAST 项目，列出可用分析，用 seed 42 跑一次 PCA，先不要申请补丁。

## 5. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Server not listed | Wrong config path | Use Config MCP to reveal the path |
| env/headers not expanded | WorkBuddy does not expand them | Put absolute paths in args |
| bridge_unavailable | GUI closed or project not bound | Open PaleoAST and connect the project |
