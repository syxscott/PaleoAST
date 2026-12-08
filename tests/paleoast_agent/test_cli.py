from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

import pytest
from setuptools import find_packages

import paleoast_agent.cli as cli
from models.data_matrix import DataMatrix
from paleoast_agent.cli import main
from paleoast_agent.errors import AgentError
from paleoast_agent.job_store import JobStore
from paleoast_agent.matrix_codec import encode_matrix
from paleoast_agent.project import ProjectStore
from paleoast_agent.snapshots import SnapshotService
from tests.paleoast_agent.figure_artifact_fixture import assert_figure_artifacts_not_blank, figure_artifact_plugin

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ERROR_KEYS = {"code", "message", "details", "retryable", "traceback"}


def make_project(tmp_path: Path) -> Path:
    root = tmp_path / "demo"
    ProjectStore(root).create(
        name="demo", matrix=DataMatrix([[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]], col_labels=["x", "y"])
    )
    return root


def make_working_project(tmp_path: Path) -> Path:
    store = ProjectStore(make_project(tmp_path))
    snapshots = SnapshotService(store)
    snapshots.create("base_001")
    return snapshots.create_working_copy("base_001", "agent_001")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def assert_typed_error(capsys, code: str) -> dict:
    streams = capsys.readouterr()
    assert streams.out == ""
    payload = json.loads(streams.err)
    assert set(payload) == ERROR_KEYS
    assert payload["code"] == code
    return payload


def test_project_inspect_emits_json(tmp_path, capsys):
    root = tmp_path / "demo"
    ProjectStore(root).create(name="demo", matrix=DataMatrix([[1.0, 2.0]], col_labels=["x", "y"]))

    exit_code = main(["project", "inspect", "--root", str(root)])

    assert exit_code == 0
    streams = capsys.readouterr()
    assert streams.err == ""
    payload = json.loads(streams.out)
    assert payload["name"] == "demo"
    assert payload["shape"] == [1, 2]


def test_snapshot_create_and_work_emit_json(tmp_path, capsys):
    root = make_project(tmp_path)

    assert main(["snapshot", "create", "--root", str(root), "--id", "base_001"]) == 0
    created = json.loads(capsys.readouterr().out)
    assert created["snapshot_id"] == "base_001"
    assert created["hash"]
    assert (root / "snapshots" / "base_001" / "project.json").exists()

    assert main(["snapshot", "work", "--root", str(root), "--base", "base_001", "--id", "agent_001"]) == 0
    worked = json.loads(capsys.readouterr().out)
    assert worked["working_snapshot_id"] == "agent_001"
    assert Path(worked["path"]) == root / "snapshots" / "agent_001"
    assert (root / "snapshots" / "agent_001" / "project.json").exists()


def test_catalog_list_emits_json_without_project_audit(tmp_path, capsys):
    assert main(["catalog", "list"]) == 0

    streams = capsys.readouterr()
    assert streams.err == ""
    catalog = json.loads(streams.out)
    assert "pca" in {entry["name"] for entry in catalog}
    assert not (tmp_path / "audit.jsonl").exists()


def test_analysis_run_emits_run_record_and_artifacts(tmp_path, capsys):
    work = make_working_project(tmp_path)

    exit_code = main(
        [
            "analysis",
            "run",
            "--root",
            str(work.parent.parent),
            "--work",
            "agent_001",
            "--analysis",
            "pca",
            "--params",
            '{"n_components": 2}',
            "--seed",
            "123",
        ]
    )

    assert exit_code == 0
    streams = capsys.readouterr()
    assert streams.err == ""
    payload = json.loads(streams.out)
    assert payload["status"] == "succeeded"
    assert payload["analysis"] == "pca"
    assert payload["seed"] == 123
    manifest = read_json(work / "manifests" / f"{payload['run_id']}.json")
    artifact_paths = {artifact["path"] for artifact in manifest["artifacts"]}
    assert f"results/{payload['run_id']}.json" in artifact_paths
    assert any(path.endswith("_pca_scores.png") for path in artifact_paths)
    assert any(path.endswith("_pca_scores.svg") for path in artifact_paths)
    assert all((work / path).stat().st_size > 0 for path in artifact_paths)
    assert read_json(work / "results" / f"{payload['run_id']}.json") == payload


def test_analysis_failure_uses_execution_exit_code(tmp_path, capsys):
    work = make_working_project(tmp_path)

    exit_code = main(
        [
            "analysis",
            "run",
            "--root",
            str(work.parent.parent),
            "--work",
            "agent_001",
            "--analysis",
            "pca",
            "--params",
            '{"method": "not_a_method"}',
        ]
    )

    assert exit_code == 1
    payload = assert_typed_error(capsys, "analysis_failed")
    assert payload["details"]["run_id"]
    run_id = payload["details"]["run_id"]
    assert (work / "results" / f"{run_id}.log").exists()
    assert read_json(work / "manifests" / f"{run_id}.json")["status"] == "failed"


def test_workflow_run_emits_records_and_artifacts(tmp_path, capsys):
    work = make_working_project(tmp_path)
    recipe_path = work / "workflows" / "custom.json"
    recipe_path.write_text(
        json.dumps({"steps": [{"analysis": "pca", "params": {"n_components": 1}}]}),
        encoding="utf-8",
    )

    exit_code = main(
        [
            "workflow",
            "run",
            "--root",
            str(work.parent.parent),
            "--work",
            "agent_001",
            "--recipe",
            "workflows/custom.json",
            "--seed",
            "7",
        ]
    )

    assert exit_code == 0
    streams = capsys.readouterr()
    assert streams.err == ""
    records = json.loads(streams.out)
    assert len(records) == 1
    assert records[0]["status"] == "succeeded"
    assert records[0]["seed"] == 7
    assert read_json(work / "workflows" / "recipe.json")["steps"][0]["analysis"] == "pca"
    assert list((work / "figures").glob("*_pca_scores.png"))


@pytest.mark.parametrize("recipe", ["../outside.json", "/outside/recipe.json"])
def test_workflow_recipe_must_resolve_inside_working_snapshot(tmp_path, capsys, recipe):
    work = make_working_project(tmp_path)

    exit_code = main(["workflow", "run", "--root", str(work.parent.parent), "--work", "agent_001", "--recipe", recipe])

    assert exit_code == 2
    assert_typed_error(capsys, "path_escape")


@pytest.mark.parametrize("recipe", [{}, {"steps": None}, {"steps": {}}, {"steps": "pca"}, []])
def test_workflow_payload_validation_returns_typed_error(tmp_path, capsys, recipe):
    work = make_working_project(tmp_path)
    recipe_path = work / "workflows" / "invalid.json"
    recipe_path.write_text(json.dumps(recipe), encoding="utf-8")

    exit_code = main(
        [
            "workflow",
            "run",
            "--root",
            str(work.parent.parent),
            "--work",
            "agent_001",
            "--recipe",
            "workflows/invalid.json",
        ]
    )

    assert exit_code == 2
    assert_typed_error(capsys, "invalid_workflow")


@pytest.mark.parametrize(
    ("params", "code"),
    [
        ("{", "invalid_json"),
        ("[]", "invalid_parameters"),
        ('{"not_a_parameter": 1}', "invalid_parameters"),
        ('{"n_components": "two"}', "invalid_parameters"),
    ],
)
def test_analysis_json_parameter_errors_use_argument_exit_code(tmp_path, capsys, params, code):
    work = make_working_project(tmp_path)

    exit_code = main(
        [
            "analysis",
            "run",
            "--root",
            str(work.parent.parent),
            "--work",
            "agent_001",
            "--analysis",
            "pca",
            "--params",
            params,
        ]
    )

    assert exit_code == 2
    assert_typed_error(capsys, code)


def test_unknown_analysis_uses_argument_exit_code(tmp_path, capsys):
    work = make_working_project(tmp_path)

    exit_code = main(
        ["analysis", "run", "--root", str(work.parent.parent), "--work", "agent_001", "--analysis", "missing"]
    )

    assert exit_code == 2
    assert_typed_error(capsys, "analysis_not_found")


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["project", "inspect"],
        ["analysis", "run", "--root", "somewhere", "--work", "agent_001", "--analysis", "pca", "--seed", "later"],
        ["exec", "print('not allowed')"],
    ],
)
def test_argument_errors_are_json_and_exit_two(capsys, argv):
    assert main(argv) == 2
    assert_typed_error(capsys, "invalid_arguments")


def test_project_format_error_uses_argument_exit_code(tmp_path, capsys):
    root = tmp_path / "invalid"
    root.mkdir()
    (root / "project.json").write_text("{}", encoding="utf-8")

    assert main(["project", "inspect", "--root", str(root)]) == 2
    assert_typed_error(capsys, "invalid_project")


def test_unsupported_project_version_uses_argument_exit_code(tmp_path, capsys):
    root = make_project(tmp_path)
    manifest_path = root / "project.json"
    manifest = read_json(manifest_path)
    manifest["schema_version"] = 999
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert main(["project", "inspect", "--root", str(root)]) == 2
    assert_typed_error(capsys, "unsupported_project_version")


def test_unexpected_execution_failure_uses_execution_exit_code(tmp_path, capsys, monkeypatch):
    root = make_project(tmp_path)

    def fail(args):
        raise RuntimeError("unexpected failure")

    monkeypatch.setattr(cli, "_dispatch", fail)

    assert main(["project", "inspect", "--root", str(root)]) == 1
    assert_typed_error(capsys, "tool_error")


def test_patch_create_and_preview_emit_json(tmp_path, capsys):
    work = make_working_project(tmp_path)
    root = work.parent.parent
    (work / "results" / "run_001.json").write_text(
        json.dumps(
            {
                "run_id": "run_001",
                "analysis": "pca",
                "status": "succeeded",
                "summary": "PCA complete",
                "warnings": [],
                "error": None,
            }
        ),
        encoding="utf-8",
    )

    exit_code = main(
        ["patch", "create", "--root", str(root), "--base", "base_001", "--work", "agent_001", "--id", "patch_001"]
    )
    assert exit_code == 0
    streams = capsys.readouterr()
    assert streams.err == ""
    created = json.loads(streams.out)
    assert created["patch_id"] == "patch_001"
    assert ("add", "results/run_001.json") in {(item["op"], item["path"]) for item in created["changes"]}

    exit_code = main(["patch", "preview", "--root", str(root), "--id", "patch_001"])
    assert exit_code == 0
    streams = capsys.readouterr()
    assert streams.err == ""
    preview = json.loads(streams.out)
    assert preview["patch_id"] == "patch_001"
    assert preview["runs"][0]["status"] == "succeeded"
    assert "data" not in preview["runs"][0]


@pytest.mark.parametrize(
    ("command", "action", "method", "params"),
    [
        ("patch", "request-apply", "request_apply_patch", {"patch_id": "patch_001"}),
        ("patch", "request-rollback", "request_rollback_patch", {"patch_id": "patch_001"}),
        ("approval", "status", "approval_status", {"approval_id": "approval_001"}),
    ],
)
def test_bridge_commands_dispatch_typed_requests(tmp_path, capsys, monkeypatch, command, action, method, params):
    root = make_project(tmp_path)
    calls = []

    class FakeBridgeClient:
        def __init__(self, project_root):
            calls.append(("root", project_root))

        def request(self, request_method, request_params):
            calls.append((request_method, request_params))
            return {"status": "pending"}

    monkeypatch.setattr(cli, "BridgeClient", FakeBridgeClient)

    exit_code = main([command, action, "--root", str(root), "--id", next(iter(params.values()))])

    assert exit_code == 0
    streams = capsys.readouterr()
    assert streams.err == ""
    assert json.loads(streams.out) == {"status": "pending"}
    assert calls == [("root", root), (method, params)]


def test_cli_audit_omits_bridge_tokens_and_raw_parameter_values(tmp_path, capsys):
    work = make_working_project(tmp_path)
    token = "bridge-secret-token"
    sensitive = "raw-sensitive-payload"
    (work.parent.parent / "agent-bridge.json").write_text(
        json.dumps({"host": "127.0.0.1", "port": 12345, "token": token, "project_root": str(work.parent.parent)}),
        encoding="utf-8",
    )

    exit_code = main(
        [
            "analysis",
            "run",
            "--root",
            str(work.parent.parent),
            "--work",
            "agent_001",
            "--analysis",
            "pca",
            "--params",
            json.dumps({"n_components": 1, "private_note": sensitive}),
        ]
    )

    assert exit_code == 2
    assert_typed_error(capsys, "invalid_parameters")
    audit_text = (work.parent.parent / "audit.jsonl").read_text(encoding="utf-8")
    assert token not in audit_text
    assert sensitive not in audit_text
    assert "private_note" not in audit_text
    audit_entry = json.loads(audit_text)
    assert audit_entry["tool"] == "analysis_run"
    assert audit_entry["actor"] == "cli"
    assert audit_entry["status"] == "failed"


def test_cli_audit_records_success_without_argument_values(tmp_path, capsys):
    root = make_project(tmp_path)

    assert main(["project", "inspect", "--root", str(root)]) == 0
    capsys.readouterr()

    audit_text = (root / "audit.jsonl").read_text(encoding="utf-8")
    entry = json.loads(audit_text)
    assert entry["tool"] == "project_inspect"
    assert entry["actor"] == "cli"
    assert entry["status"] == "succeeded"
    assert entry["detail_keys"] == ["args_sha256"]


def test_cli_import_is_qt_free_in_fresh_process():
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import sys

                import paleoast_agent.cli
                import paleoast_agent.bridge_client

                qt_modules = sorted(
                    name for name in sys.modules if name == "PyQt6" or name.startswith("PyQt6.")
                )
                assert not qt_modules, qt_modules
                assert "models.state_manager" not in sys.modules
                assert "utils.event_bus" not in sys.modules
                """
            ),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert completed.returncode == 0, completed.stderr


def test_console_script_is_registered():
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert pyproject["project"]["scripts"]["paleoast-agent"] == "paleoast_agent.cli:main"


def test_cli_analysis_saves_figure_artifacts_once(tmp_path, capsys, monkeypatch):
    work = make_working_project(tmp_path)

    with figure_artifact_plugin(monkeypatch) as plugin:
        exit_code = main(
            [
                "analysis",
                "run",
                "--root",
                str(work.parent.parent),
                "--work",
                "agent_001",
                "--analysis",
                plugin.analysis,
            ]
        )

    assert exit_code == 0
    streams = capsys.readouterr()
    assert streams.err == ""
    payload = json.loads(streams.out)
    assert_figure_artifacts_not_blank(work, payload["run_id"])
    assert len(plugin.save_calls) == 1


def test_cli_workflow_saves_figure_artifacts_once(tmp_path, capsys, monkeypatch):
    work = make_working_project(tmp_path)

    with figure_artifact_plugin(monkeypatch) as plugin:
        recipe_path = work / "workflows" / "figure.json"
        recipe_path.write_text(json.dumps({"steps": [{"analysis": plugin.analysis, "params": {}}]}), encoding="utf-8")
        exit_code = main(
            [
                "workflow",
                "run",
                "--root",
                str(work.parent.parent),
                "--work",
                "agent_001",
                "--recipe",
                "workflows/figure.json",
            ]
        )

    assert exit_code == 0
    streams = capsys.readouterr()
    assert streams.err == ""
    records = json.loads(streams.out)
    assert_figure_artifacts_not_blank(work, records[0]["run_id"])
    assert len(plugin.save_calls) == 1


def test_catalog_describe_emits_analysis_details(tmp_path, capsys):
    assert main(["catalog", "describe", "--name", "pca"]) == 0

    streams = capsys.readouterr()
    assert streams.err == ""
    detail = json.loads(streams.out)
    assert detail["name"] == "pca"
    assert detail["parameters"]
    assert all({"name", "kind", "required", "default", "annotation"} <= set(item) for item in detail["parameters"])
    assert detail["schema"]["type"] == "object"
    assert detail["schema"]["additionalProperties"] is False
    assert "n_components" in detail["schema"]["properties"]


def test_catalog_describe_unknown_analysis_uses_argument_exit_code(capsys):
    assert main(["catalog", "describe", "--name", "missing"]) == 2
    assert_typed_error(capsys, "analysis_not_found")


def test_corrupt_project_history_uses_argument_exit_code(tmp_path, capsys):
    root = make_project(tmp_path)
    manifest_path = root / "project.json"
    manifest = read_json(manifest_path)
    manifest["history"] = {}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert main(["project", "inspect", "--root", str(root)]) == 2
    assert_typed_error(capsys, "invalid_project")


def test_agent_package_is_discoverable_for_non_editable_installs():
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    discovery = pyproject["tool"]["setuptools"]["packages"]["find"]

    packages = find_packages(
        where=str(PROJECT_ROOT),
        include=discovery["include"],
        exclude=discovery["exclude"],
    )

    assert "paleoast_agent" in packages


def test_analysis_run_timeout_uses_job_manager(tmp_path, capsys, monkeypatch):
    work = make_working_project(tmp_path)
    captured = {}

    class FakeJobManager:
        def __init__(self, root, **kwargs):
            captured["root"] = root
            captured["kwargs"] = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def submit(self, working_id, analysis, params, seed, timeout_s=None):
            captured.update(working_id=working_id, analysis=analysis, params=params, seed=seed, timeout_s=timeout_s)
            return "job-1"

        def wait(self, job_id):
            raise AgentError("job_timeout", "timed out")

    monkeypatch.setattr(cli, "JobManager", FakeJobManager)

    exit_code = main(
        [
            "analysis",
            "run",
            "--root",
            str(work.parent.parent),
            "--work",
            "agent_001",
            "--analysis",
            "pca",
            "--timeout",
            "0.1",
        ]
    )

    assert exit_code == 1
    assert_typed_error(capsys, "job_timeout")
    assert captured["timeout_s"] == 0.1


def test_job_commands_use_persisted_store(tmp_path, capsys):
    root = make_project(tmp_path)
    store = JobStore(root)
    store.create("job-1", {"status": "running", "created_at": 1.0})

    assert main(["job", "list", "--root", str(root), "--limit", "1"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["total"] == 1
    assert listed["items"][0]["job_id"] == "job-1"

    assert main(["job", "status", "--root", str(root), "--id", "job-1"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["status"] == "running"

    assert main(["job", "cancel", "--root", str(root), "--id", "job-1"]) == 0
    cancelled = json.loads(capsys.readouterr().out)
    assert cancelled["status"] == "running"
    assert (root / ".paleoast" / "jobs" / "job-1.cancel").is_file()


def test_project_create_from_matrix_file_emits_summary(tmp_path, capsys):
    root = tmp_path / "headless"
    matrix_path = tmp_path / "matrix.json"
    matrix_path.write_text(
        json.dumps(encode_matrix(DataMatrix([[1.0, 2.0], [3.0, 4.0]], col_labels=["x", "y"]))),
        encoding="utf-8",
    )

    exit_code = main(["project", "create", "--root", str(root), "--name", "headless", "--matrix", str(matrix_path)])

    assert exit_code == 0
    streams = capsys.readouterr()
    assert streams.err == ""
    payload = json.loads(streams.out)
    assert payload["name"] == "headless"
    assert payload["shape"] == [2, 2]
    assert (root / "project.json").is_file()


def test_project_import_alias_creates_project(tmp_path, capsys):
    root = tmp_path / "imported"
    matrix_path = tmp_path / "matrix.json"
    matrix_path.write_text(
        json.dumps(encode_matrix(DataMatrix([[5.0]], col_labels=["x"]))),
        encoding="utf-8",
    )

    assert main(["project", "import", "--root", str(root), "--matrix", str(matrix_path)]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["name"] == "imported"
    assert payload["shape"] == [1, 1]


def test_project_validate_reports_hash(tmp_path, capsys):
    root = make_project(tmp_path)

    assert main(["project", "validate", "--root", str(root)]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is True
    assert len(payload["hash"]) == 64


def test_cli_version_emits_json(capsys):
    assert main(["--version"]) == 0

    streams = capsys.readouterr()
    assert streams.err == ""
    payload = json.loads(streams.out)
    assert payload["name"] == "paleoast-agent"
    assert isinstance(payload["version"], str)
