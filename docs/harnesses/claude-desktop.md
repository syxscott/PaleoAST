# Claude Desktop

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
