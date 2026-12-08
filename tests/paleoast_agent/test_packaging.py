import ast
import importlib.util
import sys
import textwrap
import tomllib
from pathlib import Path

import pytest
import yaml


def test_agent_entry_points_and_extra_are_declared():
    payload = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    scripts = payload["project"]["scripts"]
    extras = payload["project"]["optional-dependencies"]

    assert scripts["paleoast-agent"] == "paleoast_agent.cli:main"
    assert scripts["paleoast-agent-mcp"] == "paleoast_agent.mcp:main"
    assert extras["agent"] == ["mcp>=1.26,<2", "PyJWT[crypto]>=2.10,<3"]
    assert any(requirement.lower().startswith("pyyaml") for requirement in extras["dev"])
    assert "paleoast_agent*" in payload["tool"]["setuptools"]["packages"]["find"]["include"]


def test_agent_is_in_quality_tool_source_lists():
    payload = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))

    assert "paleoast_agent" in payload["tool"]["coverage"]["run"]["source"]
    assert "paleoast_agent" in payload["tool"]["ruff"]["lint"]["isort"]["known-first-party"]


def _strip_shell_comment(line: str) -> str:
    quote: str | None = None
    escaped = False
    for index, character in enumerate(line):
        if escaped:
            escaped = False
            continue
        if character in ("\\", "`") and quote != "'":
            escaped = True
            continue
        if quote is not None:
            if character == quote:
                quote = None
            continue
        if character in ("'", '"'):
            quote = character
            continue
        if character == "#" and (index == 0 or line[index - 1].isspace()):
            return line[:index].rstrip()
    return line.rstrip()


def _command_lines(job: dict) -> list[str]:
    commands = []
    for step in job["steps"]:
        run = step.get("run")
        if not isinstance(run, str):
            continue
        for line in run.splitlines():
            command = _strip_shell_comment(line).strip()
            if command:
                commands.append(command)
    return commands


def test_ci_full_matrix_installs_agent_extra_and_runs_mcp_tests():
    workflow = yaml.safe_load(Path(".github/workflows/ci.yml").read_text(encoding="utf-8"))
    matrix_job = workflow["jobs"]["test"]
    commands = _command_lines(matrix_job)
    install = 'pip install -e ".[dev,full,agent]"'
    pytest_command = (
        'pytest tests/ tests_morpho3d_macroevolution/ -m "not cross_validation" --tb=short --cov --cov-report=xml'
    )

    assert install in commands
    assert pytest_command in commands
    assert commands.index(install) < commands.index(pytest_command)
    assert all("--ignore=tests/paleoast_agent/test_mcp.py" not in command for command in commands)


def _called(tree: ast.AST, name: str) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name
    ]


def test_pyinstaller_spec_builds_gui_and_both_agent_executables():
    tree = ast.parse(Path("PaleoAST.spec").read_text(encoding="utf-8"))
    executables = {}
    for call in _called(tree, "EXE"):
        keywords = {keyword.arg: keyword.value for keyword in call.keywords}
        executables[ast.literal_eval(keywords["name"])] = ast.literal_eval(keywords["console"])

    assert executables == {
        "PaleoAST": False,
        "paleoast-agent": True,
        "paleoast-agent-mcp": True,
    }
    collect = _called(tree, "COLLECT")[0]
    collected_names = {argument.id for argument in collect.args if isinstance(argument, ast.Name)}
    assert {"exe", "agent_exe", "mcp_exe"} <= collected_names


def test_pyinstaller_spec_includes_runtime_data_assets() -> None:
    tree = ast.parse(Path("PaleoAST.spec").read_text(encoding="utf-8"))
    datas = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "datas" for target in node.targets)
    )
    entries = []
    for entry in datas.elts:
        assert isinstance(entry, ast.Tuple) and len(entry.elts) == 2
        source_parts = {
            node.value
            for node in ast.walk(entry.elts[0])
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        entries.append((source_parts, ast.literal_eval(entry.elts[1])))

    required = (
        ({"data", "astronomy", "la04.npz"}, "data/astronomy"),
        ({"data", "stratigraphy", "lr04_5320ka.txt"}, "data/stratigraphy"),
        ({"data", "examples", "*"}, "data/examples"),
        ({"data", "golden", "*"}, "data/golden"),
    )
    for source_parts, destination in required:
        assert any(
            source_parts <= actual_source and actual_destination == destination
            for actual_source, actual_destination in entries
        ), f"PyInstaller datas is missing {sorted(source_parts)} -> {destination}"


def test_pyinstaller_spec_collects_all_agent_entry_scripts_and_modules():
    source = Path("PaleoAST.spec").read_text(encoding="utf-8")
    tree = ast.parse(source)
    analysis = _called(tree, "Analysis")[0]
    scripts = ast.unparse(analysis.args[0])

    assert "main.py" in scripts
    assert "packaging/agent_entry.py" in scripts
    assert "packaging/mcp_entry.py" in scripts
    assert "paleoast_agent/cli.py" not in scripts
    assert "paleoast_agent/mcp.py" not in scripts

    hiddenimports = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "hiddenimports" for target in node.targets)
    )
    hidden_names = {
        node.value for node in ast.walk(hiddenimports) if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert {
        "paleoast_agent",
        "paleoast_agent.cli",
        "paleoast_agent.mcp",
        "paleoast_agent.auth",
        "paleoast_agent.operations",
        "paleoast_agent.http_runtime",
        "paleoast_agent.http_transport",
        "paleoast_agent.job_store",
        "paleoast_agent.registry",
    } <= hidden_names
    assert any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "collect_submodules"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "paleoast_agent"
        for node in ast.walk(tree)
    )


@pytest.mark.parametrize(
    ("script", "module"),
    [
        ("packaging/agent_entry.py", "paleoast_agent.cli"),
        ("packaging/mcp_entry.py", "paleoast_agent.mcp"),
    ],
)
def test_frozen_agent_wrappers_import_package_main(script: str, module: str) -> None:
    path = Path(script)
    assert path.is_file(), f"Missing frozen Agent wrapper: {script}"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=script)
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)]

    assert len(imports) == 1
    assert imports[0].level == 0
    assert imports[0].module == module
    assert [alias.name for alias in imports[0].names] == ["main"]

    exits = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Raise)
        and isinstance(node.exc, ast.Call)
        and isinstance(node.exc.func, ast.Name)
        and node.exc.func.id == "SystemExit"
    ]
    assert len(exits) == 1
    exit_call = exits[0].exc
    assert isinstance(exit_call, ast.Call)
    assert len(exit_call.args) == 1
    main_call = exit_call.args[0]
    assert isinstance(main_call, ast.Call)
    assert isinstance(main_call.func, ast.Name)
    assert main_call.func.id == "main"
    assert not main_call.args
    assert not main_call.keywords


def test_pyinstaller_spec_routes_each_executable_to_its_entry_script() -> None:
    tree = ast.parse(Path("PaleoAST.spec").read_text(encoding="utf-8"))
    expected_scripts = {
        "PaleoAST": "main",
        "paleoast-agent": "agent_entry",
        "paleoast-agent-mcp": "mcp_entry",
    }
    actual_scripts = {}
    for call in _called(tree, "EXE"):
        keywords = {keyword.arg: keyword.value for keyword in call.keywords}
        actual_scripts[ast.literal_eval(keywords["name"])] = ast.literal_eval(call.args[1].args[0])

    assert actual_scripts == expected_scripts
    entry_names = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "_ENTRY_SCRIPT_NAMES" for target in node.targets)
    )
    assert ast.literal_eval(entry_names) == {"main", "agent_entry", "mcp_entry"}


def _load_frozen_smoke():
    path = Path("scripts/frozen_mcp_smoke.py")
    assert path.is_file(), "Missing frozen MCP protocol smoke script"
    spec = importlib.util.spec_from_file_location("frozen_mcp_smoke", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_fake_mcp_server(path: Path) -> None:
    path.write_text(
        textwrap.dedent(
            """\
            import json
            import sys

            if "--help" in sys.argv:
                raise SystemExit(0)
            for line in sys.stdin:
                request = json.loads(line)
                method = request.get("method")
                if method == "notifications/initialized":
                    continue
                if method == "initialize":
                    result = {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "fake-mcp", "version": "1.0"},
                    }
                elif method == "tools/list":
                    result = {"tools": [{"name": "frozen_tool", "inputSchema": {"type": "object"}}]}
                else:
                    print(json.dumps({"jsonrpc": "2.0", "id": request.get("id"), "error": {"code": -32601}}), flush=True)
                    continue
                print(json.dumps({"jsonrpc": "2.0", "id": request.get("id"), "result": result}), flush=True)
            """
        ),
        encoding="utf-8",
    )


def _write_mcp_server_with_initialize_response(path: Path, response: dict) -> None:
    valid = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "protocolVersion": "2025-06-18",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "fake-mcp", "version": "1.0"},
        },
    }
    path.write_text(
        textwrap.dedent(
            f"""\
            import json
            import sys

            response = {response!r}
            valid = {valid!r}
            for line in sys.stdin:
                request = json.loads(line)
                method = request.get("method")
                if method == "notifications/initialized":
                    continue
                if method == "initialize":
                    print(json.dumps(response), flush=True)
                    print(json.dumps(valid), flush=True)
                elif method == "tools/list":
                    print(json.dumps({{"jsonrpc": "2.0", "id": request.get("id"), "result": {{"tools": [{{"name": "frozen_tool"}}]}}}}), flush=True)
            """
        ),
        encoding="utf-8",
    )


def test_frozen_mcp_smoke_requires_real_initialize_and_tools_list(tmp_path):
    smoke = _load_frozen_smoke()
    server = tmp_path / "fake_mcp.py"
    _write_fake_mcp_server(server)

    result = smoke.run_smoke([sys.executable, str(server)], timeout=5)

    assert result["server"] == "fake-mcp"
    assert result["tools"] == ["frozen_tool"]


def test_frozen_mcp_smoke_rejects_response_without_jsonrpc(tmp_path):
    smoke = _load_frozen_smoke()
    server = tmp_path / "missing_jsonrpc.py"
    _write_mcp_server_with_initialize_response(
        server,
        {
            "id": 1,
            "result": {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fake-mcp", "version": "1.0"},
            },
        },
    )

    with pytest.raises(RuntimeError, match="jsonrpc"):
        smoke.run_smoke([sys.executable, str(server)], timeout=2)


def test_frozen_mcp_smoke_rejects_boolean_response_id(tmp_path):
    smoke = _load_frozen_smoke()
    server = tmp_path / "boolean_id.py"
    _write_mcp_server_with_initialize_response(
        server,
        {
            "jsonrpc": "2.0",
            "id": True,
            "result": {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fake-mcp", "version": "1.0"},
            },
        },
    )

    with pytest.raises(RuntimeError, match="id type"):
        smoke.run_smoke([sys.executable, str(server)], timeout=2)


def test_frozen_mcp_smoke_does_not_accept_help_only_server(tmp_path):
    smoke = _load_frozen_smoke()
    server = tmp_path / "help_only.py"
    server.write_text(
        "import sys\nif '--help' in sys.argv:\n    raise SystemExit(0)\nraise SystemExit(0)\n", encoding="utf-8"
    )

    with pytest.raises(RuntimeError, match="initialize"):
        smoke.run_smoke([sys.executable, str(server)], timeout=2)


def test_frozen_mcp_smoke_reports_missing_mcp_sdk(tmp_path):
    smoke = _load_frozen_smoke()
    server = tmp_path / "missing_sdk.py"
    server.write_text(
        "import sys\nprint('MCP support requires the optional agent extra', file=sys.stderr)\nraise SystemExit(2)\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="MCP support requires"):
        smoke.run_smoke([sys.executable, str(server)], timeout=2)


def test_frozen_mcp_smoke_uses_only_standard_library():
    source = Path("scripts/frozen_mcp_smoke.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".", 1)[0])

    assert not imports & {"mcp", "paleoast_agent"}
