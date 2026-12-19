import ast
import glob
import importlib.util
import json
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


def _load_script(name: str):
    path = Path("scripts") / name
    assert path.is_file(), f"Missing script: {path}"
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_harness_tree(root: Path) -> Path:
    for client in ("claude-code", "codex", "workbuddy", "minimax-code"):
        skill = root / client / "skills" / "paleoast"
        skill.mkdir(parents=True)
        (root / client / "mcp.json").write_text("{}\n", encoding="utf-8")
        (skill / "SKILL.md").write_text("# skill\n", encoding="utf-8")
    (root / "README.md").write_text("# harness\n", encoding="utf-8")
    return root


def test_collect_harness_copies_all_templates_and_writes_the_manifest(tmp_path: Path) -> None:
    collect = _load_script("collect_harness.py")
    source = _make_harness_tree(tmp_path / "harness")
    destination = tmp_path / "harness_templates"

    manifest = collect.collect(source, destination)

    assert (destination / "README.md").is_file()
    for client in collect.CLIENT_IDS:
        assert (destination / client / "mcp.json").is_file()
        assert (destination / client / "skills" / "paleoast" / "SKILL.md").is_file()
    payload = json.loads((destination / collect.MANIFEST_NAME).read_text(encoding="utf-8"))
    listed = {entry["path"] for entry in payload["files"]}
    assert "README.md" in listed
    assert f"{collect.CLIENT_IDS[0]}/mcp.json" in listed
    assert len(payload["files"]) == len(listed)
    assert manifest == payload


def test_collect_harness_is_idempotent(tmp_path: Path) -> None:
    collect = _load_script("collect_harness.py")
    source = _make_harness_tree(tmp_path / "source")
    destination = tmp_path / "out"

    first = collect.collect(source, destination)
    second = collect.collect(source, destination)

    assert first == second
    on_disk = {path.relative_to(destination).as_posix() for path in destination.rglob("*") if path.is_file()}
    assert on_disk == {entry["path"] for entry in first["files"]} | {collect.MANIFEST_NAME}


def test_collect_harness_fails_loudly_when_a_template_is_missing(tmp_path: Path) -> None:
    collect = _load_script("collect_harness.py")
    empty = tmp_path / "harness"
    empty.mkdir()

    with pytest.raises(collect.HarnessTemplateError):
        collect.collect(empty, tmp_path / "out")


def test_committed_harness_templates_match_the_harness_tree() -> None:
    harness_dir = Path("harness")
    templates = Path("paleoast_agent") / "harness_templates"
    assert templates.is_dir()
    source_files = {
        path.relative_to(harness_dir).as_posix()
        for path in harness_dir.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    }
    target_files = {
        path.relative_to(templates).as_posix()
        for path in templates.rglob("*")
        if path.is_file()
        and path.name not in {"__init__.py", "MANIFEST.json"}
        and "__pycache__" not in path.parts
        and path.suffix != ".pyc"
    }
    assert source_files == target_files
    for relative in sorted(source_files):
        assert (harness_dir / relative).read_bytes() == (templates / relative).read_bytes(), relative


def test_render_harness_templates_replaces_the_placeholder(tmp_path: Path) -> None:
    render = _load_script("render_harness_templates.py")
    source = Path("harness")
    project = tmp_path / "exported project"
    project.mkdir()
    output = tmp_path / "rendered"

    summary = render.render(source, project, output)

    expected = project.resolve().as_posix()
    assert summary["files"] > 0
    assert summary["replaced"] > 0
    rendered_json = sorted(output.rglob("*.json"))
    rendered_toml = sorted(output.rglob("*.toml"))
    assert rendered_json and rendered_toml
    for path in [*rendered_json, *rendered_toml]:
        text = path.read_text(encoding="utf-8")
        assert render.PLACEHOLDER not in text
        if path.suffix == ".json":
            json.loads(text)
        else:
            tomllib.loads(text)
    for path in source.rglob("*"):
        if not path.is_file() or path.suffix not in render.RENDER_SUFFIXES:
            continue
        if render.PLACEHOLDER not in path.read_text(encoding="utf-8"):
            continue
        assert expected in (output / path.relative_to(source)).read_text(encoding="utf-8"), path
    assert (output / "minimax-code" / "icon.png").is_file()
    assert (output / "workbuddy" / "skills" / "paleoast" / "config.yaml").is_file()


def test_package_data_ships_harness_templates() -> None:
    payload = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    package_data = payload["tool"]["setuptools"]["package-data"]
    assert "**/*" in package_data["paleoast_agent.harness_templates"]
    include = payload["tool"]["setuptools"]["packages"]["find"]["include"]
    assert "paleoast_agent.harness_templates" in include
    templates = Path("paleoast_agent/harness_templates")
    assert (templates / "__init__.py").is_file()
    assert (templates / "README.md").is_file()
    assert (templates / "MANIFEST.json").is_file()
    for client in ("claude-code", "codex", "workbuddy", "minimax-code"):
        assert (templates / client).is_dir(), client


def test_package_data_patterns_cover_hidden_template_files() -> None:
    payload = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    patterns = payload["tool"]["setuptools"]["package-data"]["paleoast_agent.harness_templates"]
    base = Path("paleoast_agent/harness_templates")
    matched = set()
    for pattern in patterns:
        for match in glob.glob((base / pattern).as_posix(), recursive=True):
            path = Path(match)
            if path.is_file():
                matched.add(path.relative_to(base).as_posix())
    on_disk = {path.relative_to(base).as_posix() for path in base.rglob("*") if path.is_file()}
    # ``**/*`` skips dot-files, so a pattern set that misses them fails here.
    assert on_disk <= matched


def test_harness_templates_are_importable_from_the_package() -> None:
    from paleoast_agent import harness_templates

    root = harness_templates.template_root()
    assert (root / "README.md").is_file()
    assert (root / "MANIFEST.json").is_file()
    assert (root / "claude-code" / ".mcp.json").is_file()
