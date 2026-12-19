from __future__ import annotations

import ast
import configparser
import copy
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "deploy"
REQUIRED_ASSETS = (
    "deploy/Dockerfile",
    ".dockerignore",
    "deploy/docker-compose.yml",
    "deploy/paleoast-agent-mcp.service",
    "deploy/nginx.conf.example",
    "deploy/install-windows-service.ps1",
    "examples/mcp_client.py",
)


def _read(relative: str) -> str:
    path = ROOT / relative
    assert path.is_file(), f"Missing deployment asset: {relative}"
    return path.read_text(encoding="utf-8")


def _workflow(relative: str) -> dict:
    return yaml.safe_load(_read(relative))


def _job(workflow: dict, name: str) -> dict:
    assert name in workflow["jobs"], f"Missing workflow job: {name}"
    return workflow["jobs"][name]


def _step(job: dict, name: str) -> dict:
    matches = [step for step in job["steps"] if step.get("name") == name]
    assert len(matches) == 1, f"Expected one workflow step named {name!r}, found {len(matches)}"
    return matches[0]


def _inline_python(step: dict) -> str:
    run = step["run"]
    if "<<'PY'" in run:
        return run.split("<<'PY'", 1)[1].split("\nPY", 1)[0]
    match = re.search(r"@'\n(.*?)\n'@ \| python -", run, re.DOTALL)
    assert match is not None, "Expected an inline Python script in the workflow step"
    return match.group(1)


def _literal_assignments(source: str) -> dict[str, object]:
    values: dict[str, object] = {}
    for node in ast.parse(source).body:
        if not isinstance(node, ast.Assign):
            continue
        try:
            value = ast.literal_eval(node.value)
        except (TypeError, ValueError):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                values[target.id] = value
    return values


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
    for step in job.get("steps", [job]):
        run = step.get("run")
        if not isinstance(run, str):
            continue
        for line in run.splitlines():
            command = _strip_shell_comment(line).strip()
            if command:
                commands.append(command)
    return commands


def _command_index(job: dict, command: str) -> int:
    commands = _command_lines(job)
    assert command in commands, f"Missing active workflow command: {command}"
    return commands.index(command)


def _assert_command_order(job: dict, first: str, second: str) -> None:
    assert _command_index(job, first) < _command_index(job, second), f"Expected {first!r} before {second!r}"


def _assert_ci_full_matrix(workflow: dict) -> None:
    matrix_job = _job(workflow, "test")
    install = 'pip install -e ".[dev,full,agent]"'
    pytest_command = (
        'pytest tests/ tests_morpho3d_macroevolution/ -m "not cross_validation" --tb=short --cov --cov-report=xml'
    )

    _assert_command_order(matrix_job, install, pytest_command)
    assert all("--ignore=tests/paleoast_agent/test_mcp.py" not in command for command in _command_lines(matrix_job))


def _assert_release_validate(workflow: dict) -> None:
    validate = _job(workflow, "validate")
    install = 'python -m pip install -e ".[dev,full,agent]"'
    pytest_command = 'pytest tests/ tests_morpho3d_macroevolution/ -m "not cross_validation" -p no:cacheprovider --tb=short --cov --cov-report=xml'

    _assert_command_order(validate, install, pytest_command)
    assert "coverage report" in _command_lines(validate)
    assert all("--ignore=tests/paleoast_agent/test_mcp.py" not in command for command in _command_lines(validate))


def _step_index_with_command(job: dict, command: str) -> int:
    for index, step in enumerate(job["steps"]):
        if command in step.get("run", ""):
            return index
    raise AssertionError(f"Missing workflow command: {command}")


@pytest.mark.parametrize("relative", REQUIRED_ASSETS)
def test_required_deployment_assets_exist(relative: str) -> None:
    assert (ROOT / relative).is_file(), f"Missing deployment asset: {relative}"


def test_ci_agent_job_covers_all_supported_platforms_and_python_versions() -> None:
    agent = _job(_workflow(".github/workflows/ci.yml"), "agent")

    assert agent["runs-on"] == "${{ matrix.os }}"
    assert agent["strategy"]["fail-fast"] is False
    assert agent["strategy"]["matrix"]["os"] == ["ubuntu-latest", "windows-latest", "macos-latest"]
    assert agent["strategy"]["matrix"]["python-version"] == ["3.11", "3.12", "3.13"]
    assert any(step.get("if") == "runner.os == 'Linux'" for step in agent["steps"])
    _assert_command_order(
        agent,
        'pip install -e ".[dev,full,agent]"',
        "pytest tests/paleoast_agent/ -p no:cacheprovider --tb=short",
    )


def test_windows_release_installs_agent_and_validates_both_artifacts() -> None:
    windows = _job(_workflow(".github/workflows/release.yml"), "build-windows")

    _command_index(windows, 'python -m pip install -e ".[full,agent]" "pyinstaller>=6"')
    assert "python packaging/make_msi.py --validate" in _command_lines(_step(windows, "Build and validate MSI"))
    archive = _command_lines(_step(windows, "Create and validate portable ZIP and verify MSI"))
    assert "corrupt = bundle.testzip()" in archive
    assert "required_archive_files" in "\n".join(archive)
    assert any("windows-x64.msi" in command for command in archive)
    assert any("windows-x64-portable.zip" in command for command in archive)


def test_windows_release_uses_utf8_for_python_output() -> None:
    windows = _job(_workflow(".github/workflows/release.yml"), "build-windows")
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "cp1252"
    env.update({key: str(value) for key, value in windows.get("env", {}).items()})

    result = subprocess.run(
        [sys.executable, "-c", "print('PaleoAST 打包工具')"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=30,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "PaleoAST 打包工具"


def test_windows_release_validates_frozen_payload_and_archive_data() -> None:
    windows = _job(_workflow(".github/workflows/release.yml"), "build-windows")
    source = _inline_python(_step(windows, "Create and validate portable ZIP and verify MSI"))
    assignments = _literal_assignments(source)

    assert assignments.get("required_executables") == ("PaleoAST.exe", "paleoast-agent.exe", "paleoast-agent-mcp.exe")
    assert assignments.get("required_data_files") == (
        "_internal/data/astronomy/la04.npz",
        "_internal/data/stratigraphy/lr04_5320ka.txt",
    )
    assert assignments.get("required_data_prefixes") == ("_internal/data/examples/", "_internal/data/golden/")
    assert assignments.get("required_archive_files") == (
        "PaleoAST.exe",
        "paleoast-agent.exe",
        "paleoast-agent-mcp.exe",
        "_internal/data/astronomy/la04.npz",
        "_internal/data/stratigraphy/lr04_5320ka.txt",
    )
    assert assignments.get("required_archive_prefixes") == ("_internal/data/examples/", "_internal/data/golden/")

    tree = ast.parse(source)
    payload_check_index = next(
        (
            index
            for index, node in enumerate(tree.body)
            if isinstance(node, ast.For) and ast.unparse(node.iter) == "(*required_executables, *required_data_files)"
        ),
        None,
    )
    archive_write_index = next(
        (
            index
            for index, node in enumerate(tree.body)
            if isinstance(node, ast.With) and "zipfile.ZipFile(archive, 'w'" in ast.unparse(node)
        ),
        None,
    )
    assert payload_check_index is not None, "Missing frozen payload file validation"
    assert archive_write_index is not None, "Missing ZIP creation step"
    assert payload_check_index < archive_write_index
    assert "(payload / relative).is_file()" in ast.unparse(tree.body[payload_check_index])
    assert any(
        isinstance(node, ast.For)
        and ast.unparse(node.iter) == "required_data_prefixes"
        and "payload / prefix" in ast.unparse(node)
        and "rglob('*')" in ast.unparse(node)
        for node in tree.body
    )
    archive_check = next(
        node for node in tree.body if isinstance(node, ast.With) and "bundle.testzip()" in ast.unparse(node)
    )
    archive_source = ast.unparse(archive_check)
    assert "required_archive_files" in archive_source
    assert "required_archive_prefixes" in archive_source
    assert "name.startswith(prefix)" in archive_source


def test_release_version_consistency_script_accepts_current_repository() -> None:
    validate = _job(_workflow(".github/workflows/release.yml"), "validate")
    source = _inline_python(_step(validate, "Verify version consistency and tag"))
    env = os.environ.copy()
    env.pop("GITHUB_REF_NAME", None)

    result = subprocess.run(
        [sys.executable, "-c", source],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "version ok:" in result.stdout


def test_publish_pypi_waits_for_validation_and_windows_artifacts() -> None:
    publish = _job(_workflow(".github/workflows/release.yml"), "publish-pypi")

    assert publish["needs"] == ["validate", "build-windows"]


def test_release_validate_runs_full_tests_and_coverage_gate() -> None:
    _assert_release_validate(_workflow(".github/workflows/release.yml"))


def test_ci_full_matrix_installs_before_running_tests() -> None:
    _assert_ci_full_matrix(_workflow(".github/workflows/ci.yml"))


def test_create_release_waits_for_pypi_and_windows_artifacts() -> None:
    create = _job(_workflow(".github/workflows/release.yml"), "create-release")

    assert {"validate", "publish-pypi", "build-windows"} <= set(create["needs"])


def test_release_tag_conditions_use_valid_github_expression_quotes() -> None:
    workflow = _workflow(".github/workflows/release.yml")

    for job_name in ("publish-pypi", "create-release"):
        condition = _job(workflow, job_name)["if"]
        assert condition == "startsWith(github.ref, 'refs/tags/v')"


@pytest.mark.parametrize(
    ("relative", "job_name", "assertion", "install", "pytest_command"),
    [
        (
            ".github/workflows/ci.yml",
            "test",
            _assert_ci_full_matrix,
            'pip install -e ".[dev,full,agent]"',
            'pytest tests/ tests_morpho3d_macroevolution/ -m "not cross_validation" --tb=short --cov --cov-report=xml',
        ),
        (
            ".github/workflows/release.yml",
            "validate",
            _assert_release_validate,
            'python -m pip install -e ".[dev,full,agent]"',
            'pytest tests/ tests_morpho3d_macroevolution/ -m "not cross_validation" -p no:cacheprovider --tb=short --cov --cov-report=xml',
        ),
    ],
)
@pytest.mark.parametrize(
    "mutation",
    [
        "comment-install",
        "inline-comment-install",
        "comment-pytest",
        "inline-comment-pytest",
        "swap",
    ],
)
def test_workflow_assertions_reject_comment_and_order_mutations(
    relative: str,
    job_name: str,
    assertion,
    install: str,
    pytest_command: str,
    mutation: str,
) -> None:
    workflow = copy.deepcopy(_workflow(relative))
    job = _job(workflow, job_name)
    install_index = _step_index_with_command(job, install)
    pytest_index = _step_index_with_command(job, pytest_command)

    if mutation == "swap":
        job["steps"][install_index], job["steps"][pytest_index] = (
            job["steps"][pytest_index],
            job["steps"][install_index],
        )
    else:
        target = install if mutation.endswith("install") else pytest_command
        replacement = f"# {target}" if mutation.startswith("comment-") else f"echo disabled # {target}"
        for step in job["steps"]:
            if target in step.get("run", ""):
                step["run"] = step["run"].replace(target, replacement)

    with pytest.raises(AssertionError):
        assertion(workflow)


def test_windows_release_smokes_frozen_agent_artifacts_after_packaging() -> None:
    windows = _job(_workflow(".github/workflows/release.yml"), "build-windows")
    smoke = _command_lines(_step(windows, "Smoke test frozen Agent entry points"))

    assert any(re.fullmatch(r'& "?(?:\./)?dist/PaleoAST/paleoast-agent\.exe"? --help', command) for command in smoke)
    assert any(re.fullmatch(r'& "?(?:\./)?dist/PaleoAST/paleoast-agent\.exe"? --version', command) for command in smoke)
    assert any(
        re.fullmatch(r'& "?(?:\./)?dist/PaleoAST/paleoast-agent-mcp\.exe"? --help', command) for command in smoke
    )
    assert any(
        re.fullmatch(
            r'python scripts/frozen_mcp_smoke\.py --exe "?(?:\./)?dist/PaleoAST/paleoast-agent-mcp\.exe"?',
            command,
        )
        for command in smoke
    )
    names = [step.get("name") for step in windows["steps"]]
    assert names.index("Build and validate MSI") < names.index("Smoke test frozen Agent entry points")
    assert names.index("Create and validate portable ZIP and verify MSI") < names.index(
        "Smoke test frozen Agent entry points"
    )


def test_dockerfile_builds_a_non_root_agent_image() -> None:
    dockerfile = _read("deploy/Dockerfile")
    directives = [
        line.strip() for line in dockerfile.splitlines() if line.strip() and not line.lstrip().startswith("#")
    ]

    assert any(line.startswith("FROM ") for line in directives)
    assert any(line.startswith("COPY ") for line in directives)
    assert '".[full,agent]"' in dockerfile
    assert "USER 10001:10001" in directives
    assert 'ENTRYPOINT ["paleoast-agent-mcp"]' in directives
    assert "PALEOAST_MCP_TOKEN" not in dockerfile


def test_root_dockerignore_protects_build_context() -> None:
    ignored = set(_read(".dockerignore").splitlines())

    assert {
        ".git",
        ".superpowers",
        ".venv",
        "dist",
        "build",
        "**/__pycache__",
        "**/.pytest_cache",
        "**/.mypy_cache",
        "**/.ruff_cache",
        "tests",
        ".env",
    } <= ignored


def test_compose_requires_runtime_token_and_only_publishes_loopback() -> None:
    compose = _read("deploy/docker-compose.yml")

    assert "context: .." in compose
    assert "dockerfile: deploy/Dockerfile" in compose
    assert "${PALEOAST_MCP_TOKEN:?" in compose
    assert '"127.0.0.1:8765:8000"' in compose
    assert "--transport" in compose
    assert "streamable-http" in compose
    assert "--allowed-host" in compose
    assert "PALEOAST_PROJECT_ROOT" in compose


def test_compose_requires_project_root_and_supports_runtime_ownership() -> None:
    compose = _read("deploy/docker-compose.yml")

    assert "${PALEOAST_PROJECT_ROOT:?" in compose
    assert "${PALEOAST_PROJECT_ROOT:-" not in compose
    assert ':/projects/default"' in compose
    assert 'user: "${PALEOAST_UID:-10001}:${PALEOAST_GID:-10001}"' in compose
    assert "owned by" in compose.lower()
    assert "PALEOAST_UID" in compose
    assert "PALEOAST_GID" in compose


def test_compose_healthcheck_requests_health_endpoint() -> None:
    compose = _read("deploy/docker-compose.yml")
    healthcheck = compose.split("    healthcheck:", 1)[1]

    assert "/healthz" in healthcheck
    assert "urllib.request.urlopen" in healthcheck
    assert "r.status == 200" in healthcheck
    assert "socket.create_connection" not in healthcheck


def test_systemd_unit_is_structurally_valid_and_loopback_only() -> None:
    unit = _read("deploy/paleoast-agent-mcp.service")
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    parser.read_string(unit)

    assert parser.has_section("Unit")
    assert parser.has_section("Service")
    assert parser.has_section("Install")
    assert parser["Service"]["User"] == "paleoast"
    assert parser["Service"]["Restart"] == "on-failure"
    assert parser["Service"]["NoNewPrivileges"] == "true"
    assert parser["Service"]["EnvironmentFile"] == "-/etc/paleoast-agent.env"
    assert "--host 127.0.0.1" in parser["Service"]["ExecStart"]
    assert "--auth-token" not in unit


def test_nginx_example_has_balanced_standalone_configuration() -> None:
    nginx = _read("deploy/nginx.conf.example")
    without_comments = "\n".join(line.split("#", 1)[0] for line in nginx.splitlines())

    assert without_comments.count("{") == without_comments.count("}")
    assert re.search(r"^events\s*\{", without_comments, flags=re.MULTILINE)
    assert re.search(r"^http\s*\{", without_comments, flags=re.MULTILINE)
    assert "location = /mcd" not in nginx
    assert "location = /mcp" in nginx
    assert "listen 127.0.0.1:8088;" in nginx
    assert "proxy_http_version 1.1;" in nginx
    assert "proxy_pass http://paleoast_agent_mcp;" in nginx
    assert "proxy_set_header Host 127.0.0.1:8765;" in nginx
    assert "proxy_set_header Host $host;" not in nginx
    assert "ssl_certificate" not in nginx


def test_windows_service_script_parses_and_uses_low_privilege_loopback_account() -> None:
    script = _read("deploy/install-windows-service.ps1")
    pwsh = shutil.which("pwsh") or shutil.which("powershell")
    if pwsh is None:
        pytest.skip("PowerShell is unavailable for parser validation")

    env = os.environ.copy()
    env["PALEOAST_SERVICE_SCRIPT"] = str(ROOT / "deploy/install-windows-service.ps1")
    command = (
        "$tokens = $null; $errors = $null; "
        "[System.Management.Automation.Language.Parser]::ParseFile("
        "$env:PALEOAST_SERVICE_SCRIPT, [ref]$tokens, [ref]$errors) > $null; "
        "if ($errors.Count -gt 0) { $errors | Out-String | Write-Error; exit 1 }"
    )
    result = subprocess.run(
        [pwsh, "-NoProfile", "-NonInteractive", "-Command", command],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "sc.exe create" in script
    assert "NT AUTHORITY\\LocalService" in script
    assert '"--host", "127.0.0.1"' in script
    assert "--auth-token" not in script


def test_reference_client_uses_official_sdk_and_embeds_no_credentials() -> None:
    source = _read("examples/mcp_client.py")
    tree = ast.parse(source, filename="examples/mcp_client.py")
    imports = {
        (node.module, alias.name) for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for alias in node.names
    }

    assert ("mcp", "ClientSession") in imports
    assert ("mcp", "StdioServerParameters") in imports
    assert ("mcp.client.stdio", "stdio_client") in imports
    assert "session.initialize()" in source
    assert "session.call_tool(" in source
    assert "--auth-token" not in source
    assert not re.search(r"(?i)(bearer\s+[A-Za-z0-9._-]{8,}|sk-[A-Za-z0-9]{8,})", source)


@pytest.mark.parametrize("relative", REQUIRED_ASSETS)
def test_deployment_assets_do_not_embed_credentials(relative: str) -> None:
    source = _read(relative)

    assert "--auth-token" not in source
    assert "PALEOAST_MCP_TOKEN=" not in source
    assert not re.search(r"(?i)(bearer\s+[A-Za-z0-9._-]{8,}|sk-[A-Za-z0-9]{8,})", source)


def test_compose_configuration_is_valid_when_docker_is_available() -> None:
    compose = ROOT / "deploy/docker-compose.yml"
    assert compose.is_file(), "Missing deployment asset: deploy/docker-compose.yml"
    docker = shutil.which("docker")
    if docker is None:
        pytest.skip("Docker is unavailable for Compose validation")

    env = os.environ.copy()
    env["PALEOAST_MCP_TOKEN"] = "validation-only-not-a-real-credential"
    env["PALEOAST_PROJECT_ROOT"] = str(ROOT)
    result = subprocess.run(
        [docker, "compose", "-f", str(compose), "config", "--quiet"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def _pyproject_version() -> str:
    match = re.search(r'^version\s*=\s*"([^"]+)"', _read("pyproject.toml"), re.MULTILINE)
    assert match is not None, "pyproject.toml is missing [project].version"
    return match.group(1)


def test_server_json_is_valid_registry_metadata() -> None:
    server = json.loads(_read("server.json"))

    assert isinstance(server, dict)
    assert server["name"] == "io.github.syxscott/paleoast"
    assert re.fullmatch(r"[a-zA-Z0-9.-]+/[a-zA-Z0-9._-]+", server["name"])
    assert server["version"] == _pyproject_version()
    assert isinstance(server["description"], str) and server["description"]
    remotes = server["remotes"]
    assert isinstance(remotes, list) and remotes
    assert any(remote.get("type") == "streamable-http" for remote in remotes)


def test_server_json_embeds_no_secrets() -> None:
    source = _read("server.json")

    assert "--auth-token" not in source
    assert "PALEOAST_MCP_TOKEN=" not in source
    assert not re.search(r"(?i)(bearer\s+[A-Za-z0-9._-]{8,}|sk-[A-Za-z0-9]{8,})", source)


def test_dockerfile_agent_omits_qt_and_xcb_packages() -> None:
    dockerfile = _read("deploy/Dockerfile.agent")
    lowered = dockerfile.lower()

    for package in ("libegl1", "libgl1", "libxkbcommon0", "libxcb", "pyqt6"):
        assert package not in lowered, f"deploy/Dockerfile.agent must not install {package}"
    assert '".[agent]"' in dockerfile
    assert "USER 10001:10001" in dockerfile
    assert 'ENTRYPOINT ["paleoast-agent-mcp"]' in dockerfile
    assert "EXPOSE 8000" in dockerfile
    assert "/healthz" in dockerfile
    assert '"scikit-learn>=1.7.2"' in dockerfile, "slim image must ship scikit-learn for kmeans/lda"
    assert '"statsmodels>=0.15.0"' in dockerfile, "slim image must ship statsmodels for the analysis plugins"


def _dockerfile_agent_requirements() -> set[str]:
    """Package names installed by deploy/Dockerfile.agent's pip install block."""
    dockerfile = _read("deploy/Dockerfile.agent")

    requirements = re.findall(r'^\s*"([^"]+)"', dockerfile, re.MULTILINE)
    names = set()
    for requirement in requirements:
        match = re.match(r"[A-Za-z0-9._-]+", requirement)
        if match is not None:
            names.add(match.group(0).lower())
    return names


def test_dockerfile_agent_dependency_list_covers_analysis_stack() -> None:
    # Regression guard: the slim image advertises kmeans/kmeans_elbow/lda, which
    # need scikit-learn, and other analyses need statsmodels. If the pip list
    # drops either package the container fails at analysis_run time while
    # catalog_list still advertises the tools.
    requirements = _dockerfile_agent_requirements()

    assert {"numpy", "scipy", "matplotlib", "scikit-learn", "statsmodels"} <= requirements
    assert {"mcp", "pyjwt"} <= requirements


def test_compose_declares_the_slim_agent_service() -> None:
    compose = _read("deploy/docker-compose.yml")

    assert "dockerfile: deploy/Dockerfile.agent" in compose


def test_docker_smoke_script_compiles() -> None:
    source = (ROOT / "scripts/docker_smoke.py").read_text(encoding="utf-8")

    compile(source, "scripts/docker_smoke.py", "exec")


def test_registry_publishing_doc_warns_against_unapproved_publish() -> None:
    doc = _read("docs/registry-publishing.md")
    lowered = doc.lower()

    assert "do not publish without user approval" in lowered
    assert "public url" in lowered
