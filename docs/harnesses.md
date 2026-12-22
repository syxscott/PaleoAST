# Harness integration guide / 客户端接入指南

PaleoAST's MCP server connects to seven clients: Claude Code, Codex, Cursor,
VS Code, Claude Desktop, WorkBuddy Code IDE, and MiniMax Code.

这一页只做三件事：帮你选客户端、给你一条命令、告诉你三个命令的分工。
每个客户端的五步教程在 `docs/harnesses/<client>.md`（正文英文，页首有中文速览）。

## 1. 选客户端 / Choose a client

**Project scope** 表示配置写在项目目录里，跟着项目走，适合"这个项目只给这个
客户端用"；**user scope** 写在用户目录，对所有项目生效。

| Client | Project scope | Config file | Five steps |
|---|---|---|---|
| Claude Code | yes | `<project>/.mcp.json` or `~/.claude.json` | [guide](harnesses/claude-code.md) |
| Codex | yes | `<project>/.codex/config.toml` or `~/.codex/config.toml` | [guide](harnesses/codex.md) |
| Cursor | yes | `<project>/.cursor/mcp.json` or `~/.cursor/mcp.json` | [guide](harnesses/cursor.md) |
| VS Code | yes | `<project>/.vscode/mcp.json` (`servers` key) | [guide](harnesses/vscode.md) |
| Claude Desktop | no — user only | `claude_desktop_config.json` | [guide](harnesses/claude-desktop.md) |
| WorkBuddy Code IDE | no — user only | `~/.codebuddy/mcp.json` | [guide](harnesses/workbuddy.md) |
| MiniMax Code | no — user only | `~/.minimax/mcp.json` | [guide](harnesses/minimax-code.md) |

选错的唯一后果是"配了但不生效"：给 Claude Desktop、WorkBuddy 或 MiniMax Code
加 `--scope project` 会被跳过并输出 `scope_skipped`。

## 2. 一条命令 / One command

```bash
paleoast-agent setup --project ./my-project
```

它探测你机器上装了的客户端，只给这些客户端写配置。多个客户端时输出
`{"results": [...]}`，每项含 `client`、`entry`、`path`、`written`（下面节选）：

```json
{"results": [
  {"client": "claude-code", "written": true, "path": "/path/to/project/.mcp.json"},
  {"client": "cursor", "written": true, "path": "/home/you/.cursor/mcp.json"}
]}
```

一个客户端时直接输出该对象。探测为空会回退到 Claude Code / Codex / WorkBuddy /
MiniMax Code，并在 stderr 输出 `no_clients_detected`。

显式控制（`--client`、`--detect`、`--all` 互斥）：

```bash
paleoast-agent setup --project ./my-project --client cursor
paleoast-agent setup --project ./my-project --all --scope project
```

## 3. 三个命令的分工 / What each command does

| Command | Job | Writes files? |
|---|---|---|
| `paleoast-agent setup` | Write or update the client config; keeps a `.bak` copy | yes |
| `paleoast-agent doctor` | Read-only health check: config, Bridge, project binding | no |
| `paleoast-agent verify-client` | Start a real MCP handshake and list the tools the client sees | no |

顺序是 `setup` → `doctor` → 在客户端里发第一条提示词。`verify-client`
只读配置，从不创建配置；没跑过 `setup` 会返回 `client_entry_missing`。

三个命令都支持 `--human`：退出码不变，输出从 JSON 换成逐行摘要（例如
`wrote claude-code -> .mcp.json`、`healthy: no`）。脚本继续用默认 JSON。

## 4. 出错时 / When something fails

每个命令失败时打印 `{"code": ..., "message": ...}`。错误码、含义与处置见
[harness-errors.md](harness-errors.md)。

## 5. 审批闭环 / Finish the approval loop

从 GUI 导出的项目会自动绑定：导出时写入 `agent-bridge.json` 并把 Bridge 绑到
该目录。用 `paleoast-agent project create` 或 MCP `project_create` 创建的
项目不会自动绑定，因为 GUI 只导出过自己的矩阵。

要让这类项目走审批：

1. 打开 PaleoAST。
2. 选择 **File > Connect Agent Project...**。
3. 选择项目目录，确认当前表格与缓存结果会被项目矩阵替换。
4. 用 CLI 或 MCP 跑分析并创建 patch。
5. 选择 **File > Preview Agent Patch...**，选中 `<project>/patches/<patch_id>.json`，
   核对操作后点 **Apply Patch**。
6. 调用方轮询 `approval_status` 直到 `applied`。

`patch_request_apply` 只是排队，返回 `approval_id` 与 `pending`，不会自己
应用。GUI 关闭、改绑项目、或在请求之后数据发生变化时，调用方会看到
`bridge_unavailable`、`project_not_bound` 或 `stale_approval`。

## 6. 只读会话 / Read-only sessions

```bash
paleoast-agent-mcp --project /path/to/project --read-only
```

只暴露 `readOnlyHint` 为真的工具，移除 `project_create`、
`project_create_guided`、`job_cancel`、`patch_request_apply`、
`patch_request_rollback`。适合只做分析，或客户端抱怨工具太多时。

## 7. 安全 / Security

- stdio server 以当前用户权限运行，不是沙箱；不可信项目请用独立账户或容器。
- 项目数据可能发送给模型提供方；GUI 导出确认框默认选 **No**。
- 不要提交 `agent-bridge.json`，里面有本地 Bridge token。
- Bridge 只监听回环地址，并要求该文件里的 token。
- HTTP 传输在非回环绑定下要求静态 Bearer token 或 OIDC，并显式配置 Host 白名单。
- `--read-only` 缩小工具面，但不替代操作系统级隔离。

## 8. 语言 / Language

索引页与每页页首速览为中文，五步教程正文为英文。若英文版成为维护瓶颈，
以英文页为准，中文速览只保留路径、命令与验证三行。
