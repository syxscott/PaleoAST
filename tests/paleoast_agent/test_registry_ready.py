from __future__ import annotations

import importlib.util
import json
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str):
    path = ROOT / "scripts" / name
    assert path.is_file(), f"Missing script: {path}"
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_inputs(
    tmp_path: Path,
    *,
    url: str = "https://mcp.paleoast.io/mcp",
    name: str = "io.github.syxscott/paleoast",
    version: str = "1.2.0",
    pyproject_version: str = "1.2.0",
    extra: dict[str, Any] | None = None,
    raw: str | None = None,
) -> tuple[Path, Path]:
    server = {
        "name": name,
        "version": version,
        "remotes": [{"type": "streamable-http", "url": url}],
    }
    if extra:
        server.update(extra)
    server_json = tmp_path / "server.json"
    if raw is not None:
        server_json.write_text(raw, encoding="utf-8")
    else:
        server_json.write_text(json.dumps(server), encoding="utf-8")
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(f'[project]\nname = "paleoast"\nversion = "{pyproject_version}"\n', encoding="utf-8")
    return server_json, pyproject


def _by_name(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {item["name"]: item for item in report["checks"]}


def test_valid_https_url_is_ready(tmp_path: Path) -> None:
    check = _load_script("check_registry_ready.py")
    server_json, pyproject = _make_inputs(tmp_path)
    report = check.check_registry_ready(server_json, pyproject)
    assert report["ready"] is True
    assert all(item["ok"] for item in report["checks"])


def test_placeholder_url_fails(tmp_path: Path) -> None:
    check = _load_script("check_registry_ready.py")
    server_json, pyproject = _make_inputs(tmp_path, url="https://paleoast.example.com/mcp")
    report = check.check_registry_ready(server_json, pyproject)
    assert report["ready"] is False
    assert _by_name(report)["url_not_placeholder"]["ok"] is False


def test_localhost_url_fails(tmp_path: Path) -> None:
    check = _load_script("check_registry_ready.py")
    server_json, pyproject = _make_inputs(tmp_path, url="http://localhost:8000/mcp")
    report = check.check_registry_ready(server_json, pyproject)
    assert report["ready"] is False
    assert _by_name(report)["url_https"]["ok"] is False
    assert _by_name(report)["url_not_placeholder"]["ok"] is False


def test_http_url_fails(tmp_path: Path) -> None:
    check = _load_script("check_registry_ready.py")
    server_json, pyproject = _make_inputs(tmp_path, url="http://mcp.paleoast.io/mcp")
    report = check.check_registry_ready(server_json, pyproject)
    assert report["ready"] is False
    assert _by_name(report)["url_https"]["ok"] is False


def test_version_mismatch_fails(tmp_path: Path) -> None:
    check = _load_script("check_registry_ready.py")
    server_json, pyproject = _make_inputs(tmp_path, version="1.2.0", pyproject_version="1.3.0")
    report = check.check_registry_ready(server_json, pyproject)
    assert report["ready"] is False
    assert _by_name(report)["version_matches_pyproject"]["ok"] is False


def test_missing_file_fails(tmp_path: Path) -> None:
    check = _load_script("check_registry_ready.py")
    report = check.check_registry_ready(tmp_path / "nope.json", tmp_path / "nope.toml")
    assert report["ready"] is False
    assert _by_name(report)["valid_json"]["ok"] is False


def test_missing_streamable_http_remote_fails(tmp_path: Path) -> None:
    check = _load_script("check_registry_ready.py")
    server_json, pyproject = _make_inputs(
        tmp_path, extra={"remotes": [{"type": "sse", "url": "https://mcp.paleoast.io/mcp"}]}
    )
    report = check.check_registry_ready(server_json, pyproject)
    assert report["ready"] is False
    assert _by_name(report)["remotes_streamable_http"]["ok"] is False


def test_non_reverse_dns_name_fails(tmp_path: Path) -> None:
    check = _load_script("check_registry_ready.py")
    server_json, pyproject = _make_inputs(tmp_path, name="paleoast")
    report = check.check_registry_ready(server_json, pyproject)
    assert report["ready"] is False
    assert _by_name(report)["name_reverse_dns"]["ok"] is False


def test_secret_in_server_json_fails(tmp_path: Path) -> None:
    check = _load_script("check_registry_ready.py")
    server_json, pyproject = _make_inputs(tmp_path, extra={"api_key": "sk-live-123"})
    report = check.check_registry_ready(server_json, pyproject)
    assert report["ready"] is False
    assert _by_name(report)["no_secrets"]["ok"] is False


def test_invalid_json_fails(tmp_path: Path) -> None:
    check = _load_script("check_registry_ready.py")
    server_json, pyproject = _make_inputs(tmp_path, raw="{not json")
    report = check.check_registry_ready(server_json, pyproject)
    assert report["ready"] is False
    assert _by_name(report)["valid_json"]["ok"] is False


def test_cli_exits_zero_when_ready(tmp_path: Path, capsys) -> None:
    check = _load_script("check_registry_ready.py")
    server_json, pyproject = _make_inputs(tmp_path)
    code = check.main(["--server-json", str(server_json), "--pyproject", str(pyproject)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ready"] is True


def test_cli_exits_one_when_not_ready(tmp_path: Path, capsys) -> None:
    check = _load_script("check_registry_ready.py")
    server_json, pyproject = _make_inputs(tmp_path, url="https://paleoast.example.com/mcp")
    code = check.main(["--server-json", str(server_json), "--pyproject", str(pyproject)])
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ready"] is False


def test_committed_server_json_matches_pyproject_version() -> None:
    server = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert server["version"] == project["project"]["version"]
