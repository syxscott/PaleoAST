# Claude Desktop

> **中文速览** · 配置：`%APPDATA%\Claude\claude_desktop_config.json`（仅用户级）。
> 生成：``paleoast-agent setup --project <项目> --client claude-desktop``。
> 验证：重启后 Settings > Developer > Edit Config 能看到 paleoast。
> 第一条提示词：Inspect the PaleoAST project, list the available analyses, and run PCA with seed 42. Do not apply any patch until I approve it.
> 正文为英文；错误码见 [harness-errors.md](harness-errors.md)。

## 1. Install

    python -m pip install ".[agent]"

## 2. Configure

Claude Desktop reads:

- Windows: %APPDATA%\Claude\claude_desktop_config.json
- macOS: ~/Library/Application Support/Claude/claude_desktop_config.json
- Linux: ~/.config/Claude/claude_desktop_config.json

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

    paleoast-agent setup --project /path/to/project --client claude-desktop

## 3. Verify

Restart Claude Desktop, open Settings > Developer > Edit Config, and confirm
the paleoast entry is present. The server should appear in the client.

## 4. First prompt

> Inspect the PaleoAST project, list the available analyses, and run PCA with
> seed 42. Do not apply any patch until I approve it.

## 5. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Server not listed | Config not reloaded | Restart Claude Desktop |
| Failed to connect | paleoast-agent-mcp not on PATH | Use the absolute path |
| bridge_unavailable | GUI closed or project not bound | Open PaleoAST and connect the project |
