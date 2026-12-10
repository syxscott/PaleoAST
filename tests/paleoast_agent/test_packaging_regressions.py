from __future__ import annotations

import ast
import importlib
import importlib.util
import os
import shutil
import subprocess
import sys
import types
import xml.etree.ElementTree as ET
from importlib import metadata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WIX_NS = {"w": "http://schemas.microsoft.com/wix/2006/wi"}


def _load_packaging_module(name: str):
    path = ROOT / "packaging" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"packaging_regression_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_validate_does_not_suppress_light_ice_checks(tmp_path, monkeypatch) -> None:
    make_msi = _load_packaging_module("make_msi")
    payload = tmp_path / "payload"
    payload.mkdir()
    (payload / "PaleoAST.exe").write_bytes(b"")
    monkeypatch.setattr(make_msi, "PAYLOAD", payload)
    monkeypatch.setattr(make_msi, "OBJ", tmp_path / "wixobj")
    monkeypatch.setattr(make_msi, "MSI", tmp_path / "PaleoAST.msi")
    monkeypatch.setattr(make_msi, "find_tool", lambda name: tmp_path / name)
    monkeypatch.setattr(sys, "argv", ["make_msi.py", "--validate"])

    commands: list[list[str]] = []

    def fake_run(argv: list[str]) -> None:
        command = [str(arg) for arg in argv]
        commands.append(command)
        if Path(command[0]).name == "light.exe":
            make_msi.MSI.write_bytes(b"msi")

    monkeypatch.setattr(make_msi, "run", fake_run)

    assert make_msi.main() == 0
    link = next(command for command in commands if Path(command[0]).name == "light.exe")
    assert not any(arg.lower().startswith("-sice") for arg in link), link


def _cx_freeze_executables(source: str) -> dict[str, str]:
    tree = ast.parse(source)
    executables: dict[str, str] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != "Executable":
            continue
        keywords = {keyword.arg: keyword.value for keyword in node.keywords}
        target_name = ast.literal_eval(keywords["target_name"])
        scripts = [
            item.value
            for item in ast.walk(keywords["script"])
            if isinstance(item, ast.Constant) and isinstance(item.value, str) and item.value.endswith(".py")
        ]
        assert len(scripts) == 1
        executables[target_name] = scripts[0]
    return executables


@pytest.mark.parametrize("source_kind", ["template", "checked_in"])
def test_cx_freeze_builds_gui_and_both_agent_executables(source_kind: str) -> None:
    build_msi = _load_packaging_module("build_msi")
    if source_kind == "template":
        source = build_msi.SETUP_TEMPLATE.format(
            root=".",
            product="PaleoAST",
            version="1.2.0",
            description="test",
            author="test",
            build_dir="build",
            package_lines='                "paleoast_agent",',
        )
    else:
        source = (ROOT / "packaging" / "cx_freeze_setup.py").read_text(encoding="utf-8")

    assert _cx_freeze_executables(source) == {
        "PaleoAST.exe": "main.py",
        "paleoast-agent.exe": "agent_entry.py",
        "paleoast-agent-mcp.exe": "mcp_entry.py",
    }


def _fake_agent_environment(
    monkeypatch,
    build_msi,
    *,
    versions: dict[str, str] | None = None,
    missing_distributions: tuple[str, ...] = (),
    empty_modules: tuple[str, ...] = (),
    missing_symbols: tuple[tuple[str, str], ...] = (),
) -> None:
    installed = {"mcp": "1.26.0", "pyjwt": "2.10.0"}
    installed.update({name.lower(): version for name, version in (versions or {}).items()})
    api = {
        "mcp.server.fastmcp": ("FastMCP", "Context"),
        "mcp.server.fastmcp.tools.base": ("Tool",),
        "mcp.server.fastmcp.exceptions": ("ToolError",),
        "mcp.server.auth.middleware.auth_context": ("get_access_token",),
        "mcp.server.auth.provider": ("AccessToken",),
        "mcp.server.transport_security": ("TransportSecuritySettings",),
        "mcp.server.auth.settings": ("AuthSettings",),
        "mcp.shared.exceptions": ("McpError",),
        "mcp.types": (
            "ToolAnnotations",
            "ClientCapabilities",
            "Completion",
            "ElicitationCapability",
            "FormElicitationCapability",
            "PromptReference",
            "ResourceTemplateReference",
            "RootsCapability",
            "SamplingCapability",
            "SamplingMessage",
            "TextContent",
        ),
        "jwt": (
            "PyJWK",
            "get_unverified_header",
            "InvalidAlgorithmError",
            "InvalidKeyError",
            "decode",
            "InvalidTokenError",
        ),
    }
    modules: dict[str, types.ModuleType] = {}
    for module_name, symbols in api.items():
        module = types.ModuleType(module_name)
        for symbol in symbols:
            setattr(module, symbol, object())
        modules[module_name] = module
    for module_name in empty_modules:
        modules[module_name] = types.ModuleType(module_name)
    for module_name, symbol in missing_symbols:
        delattr(modules[module_name], symbol)

    def fake_import_module(name: str) -> types.ModuleType:
        try:
            return modules[name]
        except KeyError as exc:
            raise ModuleNotFoundError(name) from exc

    def fake_version(distribution: str) -> str:
        normalized = distribution.lower()
        if normalized in {name.lower() for name in missing_distributions}:
            raise metadata.PackageNotFoundError(distribution)
        return installed[normalized]

    monkeypatch.setattr(importlib, "import_module", fake_import_module)
    monkeypatch.setattr(metadata, "version", fake_version)


def test_agent_dependency_probe_accepts_supported_versions_and_api(monkeypatch) -> None:
    build_msi = _load_packaging_module("build_msi")
    _fake_agent_environment(monkeypatch, build_msi)

    build_msi.ensure_agent_dependencies()


def test_agent_dependency_probe_rejects_empty_modules(monkeypatch) -> None:
    build_msi = _load_packaging_module("build_msi")
    _fake_agent_environment(monkeypatch, build_msi, empty_modules=("mcp.server.fastmcp", "jwt"))

    with pytest.raises(RuntimeError) as excinfo:
        build_msi.ensure_agent_dependencies()

    message = str(excinfo.value)
    assert "FastMCP" in message
    assert "PyJWK" in message


@pytest.mark.parametrize(
    ("distribution", "installed_version"),
    [
        ("mcp", "1.25.0"),
        ("mcp", "2.0.0"),
        ("PyJWT", "2.9.0"),
        ("PyJWT", "3.0.0"),
    ],
)
def test_agent_dependency_probe_rejects_unsupported_versions(
    monkeypatch, distribution: str, installed_version: str
) -> None:
    build_msi = _load_packaging_module("build_msi")
    _fake_agent_environment(monkeypatch, build_msi, versions={distribution: installed_version})

    with pytest.raises(RuntimeError, match=distribution):
        build_msi.ensure_agent_dependencies()


@pytest.mark.parametrize(
    ("module_name", "symbol"),
    [
        ("mcp.server.fastmcp", "FastMCP"),
        ("mcp.types", "ToolAnnotations"),
        ("jwt", "PyJWK"),
    ],
)
def test_agent_dependency_probe_rejects_missing_api(monkeypatch, module_name: str, symbol: str) -> None:
    build_msi = _load_packaging_module("build_msi")
    _fake_agent_environment(monkeypatch, build_msi, missing_symbols=((module_name, symbol),))

    with pytest.raises(RuntimeError, match=symbol):
        build_msi.ensure_agent_dependencies()


@pytest.mark.parametrize("missing_distributions", [("mcp",), ("PyJWT",), ("mcp", "PyJWT")])
def test_cx_freeze_build_fails_before_freezing_when_agent_dependency_missing(
    tmp_path, monkeypatch, capsys, missing_distributions
) -> None:
    build_msi = _load_packaging_module("build_msi")
    _fake_agent_environment(monkeypatch, build_msi, missing_distributions=missing_distributions)
    missing_modules = tuple("jwt" if name.lower() == "pyjwt" else name for name in missing_distributions)
    dist = tmp_path / "dist"
    setup_py = tmp_path / "cx_freeze_setup.py"
    setup_py.write_text("", encoding="utf-8")
    setup_writes: list[bool] = []
    commands: list[list[str]] = []

    def fake_write_setup() -> Path:
        setup_writes.append(True)
        return setup_py

    def fake_run(argv: list[str], **kwargs) -> subprocess.CompletedProcess:
        command = [str(arg) for arg in argv]
        commands.append(command)
        if command[-1] == "bdist_msi":
            dist.mkdir(parents=True, exist_ok=True)
            (dist / "PaleoAST.msi").write_bytes(b"msi")
            return subprocess.CompletedProcess(argv, 0)
        returncode = int(any(command[-1] == f"import {module}" for module in missing_modules))
        return subprocess.CompletedProcess(argv, returncode)

    monkeypatch.setattr(build_msi, "DIST", dist)
    monkeypatch.setattr(build_msi, "BUILD_DIR", tmp_path / "frozen")
    monkeypatch.setattr(build_msi, "ensure_cx_freeze", lambda: None)
    monkeypatch.setattr(build_msi, "write_setup", fake_write_setup)
    monkeypatch.setattr(build_msi.subprocess, "run", fake_run)

    assert build_msi.main() == 1
    assert not setup_writes
    assert not any(command[-1] == "bdist_msi" for command in commands)
    assert not any("pip" in command for command in commands)
    error = capsys.readouterr().err
    assert all(distribution.lower() in error.lower() for distribution in missing_distributions)


def _capture_cx_freeze_setup(source: str, monkeypatch) -> dict:
    captured: dict = {}

    class Executable:
        def __init__(self, **kwargs) -> None:
            pass

    def setup(**kwargs) -> None:
        captured.update(kwargs)

    fake_cx_freeze = types.ModuleType("cx_Freeze")
    fake_cx_freeze.Executable = Executable
    fake_cx_freeze.setup = setup
    monkeypatch.setitem(sys.modules, "cx_Freeze", fake_cx_freeze)
    exec(
        compile(source, "<cx_freeze_setup>", "exec"),
        {"__file__": str(ROOT / "packaging" / "cx_freeze_setup.py"), "__name__": "__main__"},
    )
    return captured


@pytest.mark.parametrize("source_kind", ["template", "checked_in"])
def test_cx_freeze_freezes_current_project_version_metadata(source_kind: str, tmp_path, monkeypatch) -> None:
    build_msi = _load_packaging_module("build_msi")
    if source_kind == "template":
        source = build_msi.SETUP_TEMPLATE.format(
            root=str(ROOT),
            product="PaleoAST",
            version="1.2.0",
            description="test",
            author="test",
            build_dir=str(tmp_path / "build"),
            package_lines='                "paleoast_agent",',
        )
    else:
        source = (ROOT / "packaging" / "cx_freeze_setup.py").read_text(encoding="utf-8")

    captured = _capture_cx_freeze_setup(source, monkeypatch)
    include_files = captured["options"]["build_exe"]["include_files"]
    dist_info_entries = [
        (Path(source_path), Path(target_path))
        for source_path, target_path in include_files
        if str(target_path).endswith(".dist-info")
    ]
    assert len(dist_info_entries) == 1
    source_dir, target_dir = dist_info_entries[0]
    assert target_dir.name == f"paleoast-{build_msi.VERSION}.dist-info"
    metadata = (source_dir / "METADATA").read_text(encoding="utf-8")
    assert "Name: paleoast\n" in metadata
    assert f"Version: {build_msi.VERSION}\n" in metadata

    frozen_root = tmp_path / "frozen"
    frozen_root.mkdir()
    shutil.copytree(source_dir, frozen_root / target_dir)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(frozen_root)
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "from importlib.metadata import version; print(version('paleoast'))",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == build_msi.VERSION


def _component_guids(path: Path) -> dict[str, str]:
    root = ET.parse(path).getroot()
    guids: dict[str, str] = {}
    for component in root.findall(".//w:Component", WIX_NS):
        guid = component.attrib["Guid"]
        for file in component.findall("w:File", WIX_NS):
            guids[file.attrib["Name"]] = guid
    return guids


def test_component_guids_do_not_change_when_an_earlier_file_is_added(tmp_path, monkeypatch) -> None:
    harvest = _load_packaging_module("harvest_payload")
    payload = tmp_path / "payload"
    payload.mkdir()
    for name in ("PaleoAST.exe", "zeta.bin"):
        (payload / name).write_bytes(b"")
    output = tmp_path / "_payload.wxs"
    monkeypatch.setattr(harvest, "PAYLOAD", payload)
    monkeypatch.setattr(harvest, "OUT", output)

    assert harvest.main() == 0
    before = _component_guids(output)

    (payload / "000-new.bin").write_bytes(b"")
    assert harvest.main() == 0
    after = _component_guids(output)

    assert after["PaleoAST.exe"] == before["PaleoAST.exe"]
    assert after["zeta.bin"] == before["zeta.bin"]
