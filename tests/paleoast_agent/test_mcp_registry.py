from __future__ import annotations

import asyncio
import json
import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from pydantic import ValidationError

import paleoast_agent.http_runtime as http_runtime
import paleoast_agent.mcp as mcp_adapter
from models.data_matrix import DataMatrix
from paleoast_agent.errors import AgentError
from paleoast_agent.project import ProjectStore
from paleoast_agent.registry import ProjectRegistry
from paleoast_agent.snapshots import SnapshotService


def make_project(tmp_path: Path, name: str, values: list[list[float]]) -> Path:
    root = tmp_path / name
    ProjectStore(root).create(name=name.title(), matrix=DataMatrix(values, col_labels=["x", "y"]))
    return root


def call_tool(server: Any, name: str, arguments: dict[str, Any] | None = None) -> Any:
    result = asyncio.run(server.call_tool(name, arguments or {}))
    if isinstance(result, tuple):
        content, structured = result
        if structured is not None:
            return structured["result"] if set(structured) == {"result"} else structured
        result = content
    if isinstance(result, dict):
        return result
    if isinstance(result, list):
        texts = [json.loads(item.text) for item in result if hasattr(item, "text")]
        return texts[0] if len(texts) == 1 else texts
    return result


def read_json_resource(server: Any, uri: str) -> Any:
    contents = list(asyncio.run(server.read_resource(uri)))
    assert len(contents) == 1
    content = contents[0].content
    text = content.decode("utf-8") if isinstance(content, bytes) else content
    return json.loads(text)


def write_run(snapshot: Path, run_id: str, summary: str) -> None:
    record = {
        "run_id": run_id,
        "analysis": "pca",
        "status": "succeeded",
        "summary": summary,
        "data": {"scores": [[1.0, 2.0]]},
        "warnings": [],
        "error": None,
    }
    path = snapshot / "results" / f"{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


@pytest.fixture
def project_root(tmp_path: Path) -> Path:
    return make_project(tmp_path, "demo", [[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]])


@pytest.fixture
def registry_projects(tmp_path: Path) -> tuple[ProjectRegistry, dict[str, Path]]:
    roots = {
        "alpha": make_project(tmp_path, "alpha", [[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]]),
        "beta": make_project(tmp_path, "beta", [[2.0, 3.0], [5.0, 8.0], [9.0, 14.0], [12.0, 17.0]]),
    }
    registry = ProjectRegistry(tmp_path / "registry.json")
    registry.add("alpha", roots["alpha"], name="Alpha")
    registry.add("beta", roots["beta"], name="Beta")
    return registry, roots


@pytest.fixture
def registry_server(registry_projects: tuple[ProjectRegistry, dict[str, Path]]):
    registry, roots = registry_projects

    def resolve(project_id: str | None = None) -> Path:
        return registry.resolve(project_id or "alpha")

    server = mcp_adapter.build_server(
        Path("unused"),
        project_resolver=resolve,
        project_lister=registry.list,
    )
    try:
        yield server, registry, roots
    finally:
        server._paleoast_jobs.close()


def test_project_list_and_project_tools_are_isolated(
    registry_server: tuple[Any, ProjectRegistry, dict[str, Path]],
) -> None:
    server, registry, roots = registry_server

    assert call_tool(server, "project_list") == registry.list()
    assert call_tool(server, "project_inspect", {"project_id": "alpha"})["name"] == "Alpha"
    assert call_tool(server, "project_inspect", {"project_id": "beta"})["name"] == "Beta"
    assert call_tool(server, "data_summary", {"project_id": "beta"})["shape"] == [4, 2]

    for project_id, root in roots.items():
        audit = json.loads((root / "audit.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        assert audit["project_root"] == str(root.resolve())
        assert audit["tool"] == "data_summary" if project_id == "beta" else audit["tool"] == "project_inspect"

    missing = call_tool(server, "project_inspect", {"project_id": "missing"})
    assert missing["error"]["code"] == "project_not_found"


def test_every_discovered_tool_accepts_optional_project_id(
    registry_server: tuple[Any, ProjectRegistry, dict[str, Path]],
) -> None:
    server, _, _ = registry_server
    tools = asyncio.run(server.list_tools())

    assert "project_list" in {tool.name for tool in tools}
    for tool in tools:
        schema = tool.inputSchema
        assert "project_id" in schema["properties"], tool.name
        assert "project_id" not in schema.get("required", []), tool.name


def test_project_resource_aliases_and_legacy_uris(
    registry_server: tuple[Any, ProjectRegistry, dict[str, Path]],
) -> None:
    server, _, roots = registry_server
    for project_id, root in roots.items():
        snapshots = SnapshotService(ProjectStore(root))
        snapshots.create("base_001")
        working = snapshots.create_working_copy("base_001", "agent_001")
        write_run(working, "run_001", f"{project_id} result")

    assert read_json_resource(server, "paleoast://projects/beta/project/summary")["name"] == "Beta"
    assert read_json_resource(server, "paleoast://project/summary")["name"] == "Alpha"
    assert (
        read_json_resource(server, "paleoast://projects/beta/snapshot/agent_001/result/run_001")["summary"]
        == "beta result"
    )
    assert read_json_resource(server, "paleoast://snapshot/agent_001/result/run_001")["summary"] == "alpha result"

    templates = {template.uriTemplate for template in asyncio.run(server.list_resource_templates())}
    assert "paleoast://projects/{project_id}/project/summary" in templates
    assert "paleoast://projects/{project_id}/snapshot/{snapshot_id}/artifact/{artifact_path}" in templates


def test_job_managers_are_project_scoped_and_all_closed(
    registry_projects: tuple[ProjectRegistry, dict[str, Path]], monkeypatch: pytest.MonkeyPatch
) -> None:
    registry, roots = registry_projects
    created: list[FakeJobManager] = []

    class FakeJobManager:
        def __init__(self, project_root: Path) -> None:
            self.project_root = project_root
            self.closed = False
            created.append(self)

        def submit(
            self,
            working_snapshot_id: str,
            analysis: str,
            params: dict[str, Any],
            seed: int | None,
            timeout_s: float | None,
        ) -> str:
            job_id = f"{self.project_root.name}-job"
            self.jobs = getattr(self, "jobs", {})
            self.jobs[job_id] = {"status": "succeeded", "project_root": str(self.project_root)}
            return job_id

        def submit_workflow(
            self, working_snapshot_id: str, steps: list[dict[str, Any]], seed: int | None, timeout_s: float | None
        ) -> str:
            return self.submit(working_snapshot_id, "workflow", {}, seed, timeout_s)

        def status(self, job_id: str) -> dict[str, Any]:
            jobs = getattr(self, "jobs", {})
            if job_id not in jobs:
                raise AgentError("job_not_found", f"Unknown job: {job_id}")
            return jobs[job_id]

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(mcp_adapter, "JobManager", FakeJobManager)
    server = mcp_adapter.build_server(
        Path("unused"),
        project_resolver=lambda project_id: roots[str(project_id)],
        project_lister=registry.list,
    )
    try:
        alpha_job = call_tool(
            server,
            "analysis_run",
            {"project_id": "alpha", "working_snapshot_id": "agent_001", "analysis": "pca", "params": {}},
        )["job_id"]
        beta_job = call_tool(
            server,
            "analysis_run",
            {"project_id": "beta", "working_snapshot_id": "agent_001", "analysis": "pca", "params": {}},
        )["job_id"]

        assert alpha_job == "alpha-job"
        assert beta_job == "beta-job"
        assert call_tool(server, "job_status", {"project_id": "alpha", "job_id": alpha_job})["project_root"] == str(
            roots["alpha"].resolve()
        )
        assert (
            call_tool(server, "job_status", {"project_id": "alpha", "job_id": beta_job})["error"]["code"]
            == "job_not_found"
        )

        async def report_progress(*_args: Any) -> None:
            return None

        waited = asyncio.run(
            server._tool_manager._tools["analysis_run_wait"].fn(
                ctx=SimpleNamespace(report_progress=report_progress),
                project_id="beta",
                job_id=beta_job,
                timeout_s=1.0,
            )
        )
        assert waited["project_root"] == str(roots["beta"].resolve())
    finally:
        server._paleoast_jobs.close()

    assert {manager.project_root for manager in created} == {root.resolve() for root in roots.values()}
    assert all(manager.closed for manager in created)


def test_non_dict_tool_scope_errors_use_typed_envelope(
    registry_projects: tuple[ProjectRegistry, dict[str, Path]], monkeypatch: pytest.MonkeyPatch
) -> None:
    registry, _ = registry_projects
    monkeypatch.setattr("paleoast_agent.auth._current_access_token", lambda: SimpleNamespace(scopes=[]))
    server = mcp_adapter.build_server(
        Path("unused"),
        project_resolver=lambda project_id: registry.resolve(project_id or "alpha"),
        project_lister=registry.list,
        operations_config={"tool_scopes": {"catalog_list": ["catalog:read"]}},
    )
    try:
        payload = call_tool(server, "catalog_list", {"project_id": "alpha"})
        assert payload["error"]["code"] == "insufficient_scope"

        monkeypatch.setattr(
            "paleoast_agent.auth._current_access_token", lambda: SimpleNamespace(scopes=["catalog:read"])
        )
        catalog = call_tool(server, "catalog_list", {"project_id": "alpha"})
        assert isinstance(catalog, list)
        assert "pca" in {item["name"] for item in catalog}
    finally:
        server._paleoast_jobs.close()


def test_non_dict_tool_agent_errors_use_typed_envelope(
    registry_server: tuple[Any, ProjectRegistry, dict[str, Path]], monkeypatch: pytest.MonkeyPatch
) -> None:
    server, _, _ = registry_server

    def fail_catalog(_self: Any) -> list[dict[str, Any]]:
        raise AgentError("catalog_unavailable", "Catalog is unavailable")

    monkeypatch.setattr(mcp_adapter.CatalogService, "list", fail_catalog)
    payload = call_tool(server, "catalog_list", {"project_id": "alpha"})

    assert payload["error"]["code"] == "catalog_unavailable"


def _resolve_output_schema(schema: dict[str, Any], root: dict[str, Any]) -> dict[str, Any]:
    reference = schema.get("$ref")
    if reference is None:
        return schema
    assert reference.startswith("#/")
    resolved: Any = root
    for part in reference[2:].split("/"):
        resolved = resolved[part]
    assert isinstance(resolved, dict)
    return resolved


def test_non_dict_tool_error_output_schema_is_strict(
    registry_server: tuple[Any, ProjectRegistry, dict[str, Path]],
) -> None:
    server, _, _ = registry_server
    tool = server._tool_manager._tools["catalog_list"]
    schema = tool.output_schema
    assert schema is not None

    result_schema = schema["properties"]["result"]
    branches = result_schema.get("anyOf", [result_schema])
    error_branches = [branch for branch in branches if "error" in branch.get("properties", {}) or "$ref" in branch]
    assert error_branches, "catalog_list must declare a dedicated typed error envelope"
    error_schema = _resolve_output_schema(error_branches[0], schema)
    assert error_schema["additionalProperties"] is False
    assert error_schema["required"] == ["error"]
    error_value_schema = _resolve_output_schema(error_schema["properties"]["error"], schema)
    assert error_value_schema["additionalProperties"] is False
    assert set(error_value_schema["required"]) == {"code", "message", "details", "retryable", "traceback"}

    output_model = tool.fn_metadata.output_model
    valid_error = {
        "error": {
            "code": "insufficient_scope",
            "message": "Required OIDC scopes are missing",
            "details": {},
            "retryable": False,
            "traceback": None,
        }
    }
    output_model.model_validate({"result": [{"name": "pca"}]})
    output_model.model_validate({"result": valid_error})
    with pytest.raises(ValidationError):
        output_model.model_validate({"result": {"unexpected": True}})
    with pytest.raises(ValidationError):
        output_model.model_validate({"result": {"error": {"code": "insufficient_scope"}}})
    with pytest.raises(ValidationError):
        output_model.model_validate({"result": {**valid_error, "unexpected": True}})


def _cross_project_result_link(roots: dict[str, Path], result_root: Path) -> Path:
    write_run(roots["alpha"], "secret_run", "ALPHA_SECRET")
    result_root.mkdir(parents=True, exist_ok=True)
    link = result_root / "leak.json"
    try:
        link.symlink_to(roots["alpha"] / "results" / "secret_run.json")
    except OSError as exc:
        pytest.skip(f"symlink creation is not permitted on this host: {exc}")
    return link


def test_project_runs_alias_rejects_cross_project_symlink(
    registry_server: tuple[Any, ProjectRegistry, dict[str, Path]],
) -> None:
    server, _, roots = registry_server
    _cross_project_result_link(roots, roots["beta"] / "results")

    with pytest.raises(ValueError) as caught:
        read_json_resource(server, "paleoast://projects/beta/project/runs")

    message = str(caught.value)
    assert '"code": "path_escape"' in message or '"code":"path_escape"' in message
    assert "ALPHA_SECRET" not in message


def test_snapshot_results_alias_rejects_cross_project_symlink(
    registry_server: tuple[Any, ProjectRegistry, dict[str, Path]],
) -> None:
    server, _, roots = registry_server
    SnapshotService(ProjectStore(roots["beta"])).create("base_001")
    _cross_project_result_link(roots, roots["beta"] / "snapshots" / "base_001" / "results")

    with pytest.raises(ValueError) as caught:
        read_json_resource(server, "paleoast://projects/beta/snapshot/base_001/results")

    message = str(caught.value)
    assert '"code": "path_escape"' in message or '"code":"path_escape"' in message
    assert "ALPHA_SECRET" not in message


@pytest.mark.skipif(os.name != "nt", reason="Windows junction regression test")
def test_project_runs_alias_rejects_in_project_junction(
    registry_server: tuple[Any, ProjectRegistry, dict[str, Path]],
) -> None:
    server, _, roots = registry_server
    project_root = roots["beta"]
    results = project_root / "results"
    results.rmdir()
    (project_root / "private.json").write_text(json.dumps({"summary": "PRIVATE_SECRET"}), encoding="utf-8")
    environment = {
        **os.environ,
        "PALEOAST_TEST_JUNCTION_LINK": str(results),
        "PALEOAST_TEST_JUNCTION_TARGET": str(project_root),
    }
    created = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "New-Item -ItemType Junction -Path $env:PALEOAST_TEST_JUNCTION_LINK "
            "-Target $env:PALEOAST_TEST_JUNCTION_TARGET -ErrorAction Stop | Out-Null",
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    if created.returncode != 0:
        pytest.skip(f"junction creation is not permitted on this host: {created.stderr.strip()}")
    try:
        with pytest.raises(ValueError) as caught:
            read_json_resource(server, "paleoast://projects/beta/project/runs")
        message = str(caught.value)
        assert '"code": "path_escape"' in message or '"code":"path_escape"' in message
        assert "PRIVATE_SECRET" not in message
    finally:
        results.rmdir()


def test_tool_scopes_apply_to_core_and_protocol_tools(project_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("paleoast_agent.auth._current_access_token", lambda: SimpleNamespace(scopes=[]))
    server = mcp_adapter.build_server(
        project_root,
        operations_config={"tool_scopes": {"project_inspect": ["projects:read"], "analysis_run_wait": ["jobs:read"]}},
    )
    try:
        assert call_tool(server, "project_inspect")["error"]["code"] == "insufficient_scope"
        assert (
            call_tool(server, "analysis_run_wait", {"job_id": "missing", "timeout_s": 1.0})["error"]["code"]
            == "insufficient_scope"
        )

        monkeypatch.setattr(
            "paleoast_agent.auth._current_access_token", lambda: SimpleNamespace(scopes=["projects:read"])
        )
        assert call_tool(server, "project_inspect")["name"] == "Demo"
    finally:
        server._paleoast_jobs.close()


def test_main_wires_registry_resolver_and_project_lister(
    registry_projects: tuple[ProjectRegistry, dict[str, Path]], monkeypatch: pytest.MonkeyPatch
) -> None:
    registry, roots = registry_projects
    captured: dict[str, Any] = {}

    class FakeJobs:
        closed = False

        def close(self) -> None:
            self.closed = True

    class FakeServer:
        _paleoast_jobs = FakeJobs()

        def run(self, transport: str) -> None:
            captured["transport"] = transport

    def fake_build(project_root: Path, **kwargs: Any) -> FakeServer:
        captured["project_root"] = project_root
        captured.update(kwargs)
        return FakeServer()

    monkeypatch.setattr(mcp_adapter, "build_server", fake_build)
    assert mcp_adapter.main(["--registry", str(registry.path), "--default-project", "alpha"]) == 0

    assert captured["transport"] == "stdio"
    assert captured["project_resolver"](None) == roots["alpha"].resolve()
    assert captured["project_resolver"]("beta") == roots["beta"].resolve()
    assert captured["project_lister"]() == registry.list()
    assert FakeServer._paleoast_jobs.closed


def _write_tls_files(tmp_path: Path) -> tuple[Path, Path]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.now(UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    cert_path = tmp_path / "cert.pem"
    key_path = tmp_path / "key.pem"
    cert_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return cert_path, key_path


def test_main_http_options_use_run_http_server(
    project_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cert_path, key_path = _write_tls_files(tmp_path)
    captured: dict[str, Any] = {}

    class FakeJobs:
        closed = False

        def close(self) -> None:
            self.closed = True

    class FakeServer:
        _paleoast_jobs = FakeJobs()

        def streamable_http_app(self) -> Any:
            raise AssertionError("run_http_server should be mocked in this test")

        def run(self, transport: str) -> None:
            raise AssertionError("HTTP transport must use run_http_server")

    fake_server = FakeServer()
    monkeypatch.setattr(mcp_adapter, "build_server", lambda root, **kwargs: fake_server)
    monkeypatch.setattr(
        http_runtime,
        "run_http_server",
        lambda server, transport, config: captured.update(server=server, transport=transport, config=config),
    )

    assert (
        mcp_adapter.main(
            [
                "--project",
                str(project_root),
                "--transport",
                "streamable-http",
                "--oidc-issuer",
                "https://issuer.example",
                "--oidc-audience",
                "paleoast-agent",
                "--oidc-scope",
                "projects:read",
                "--oidc-scope",
                "jobs:read",
                "--tls-cert",
                str(cert_path),
                "--tls-key",
                str(key_path),
                "--rate-limit",
                "60",
                "--rate-limit-burst",
                "10",
                "--metrics-path",
                "/internal/metrics",
                "--trusted-proxy",
                "127.0.0.1",
                "--trusted-proxy",
                "10.0.0.0/8",
            ]
        )
        == 0
    )

    config = captured["config"]
    assert captured["server"] is fake_server
    assert captured["transport"] == "streamable-http"
    assert config.oidc_issuer == "https://issuer.example"
    assert config.oidc_audience == "paleoast-agent"
    assert config.oidc_scopes == ("projects:read", "jobs:read")
    assert config.tls_cert == cert_path
    assert config.tls_key == key_path
    assert config.rate_limit_per_minute == 60
    assert config.rate_limit_burst == 10
    assert config.metrics_path == "/internal/metrics"
    assert config.trusted_proxies == ("127.0.0.1", "10.0.0.0/8")
    assert fake_server._paleoast_jobs.closed
