# Cursor

## 1. Install

    python -m pip install ".[agent]"

## 2. Configure

User scope: ~/.cursor/mcp.json
Project scope: <project>/.cursor/mcp.json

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

    paleoast-agent setup --project /path/to/project --client cursor

## 3. Verify

Open Cursor Settings > MCP and confirm the server is connected. You can also
run:

    paleoast-agent doctor --project /path/to/project

## 4. First prompt

> Inspect the PaleoAST project, list the available analyses, and run PCA with
> seed 42. Do not apply any patch until I approve it.

## 5. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Server not listed | Wrong config path | Check ~/.cursor/mcp.json or .cursor/mcp.json |
| Failed to connect | paleoast-agent-mcp not on PATH | Use the absolute path |
| bridge_unavailable | GUI closed or project not bound | Open PaleoAST and connect the project |
