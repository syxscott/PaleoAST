# WorkBuddy Code IDE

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
