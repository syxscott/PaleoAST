from __future__ import annotations

import inspect
import json
import queue
import threading
import time
import warnings
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from matplotlib.figure import Figure

from models.data_matrix import DataMatrix
from paleoast_agent import analysis as analysis_module
from paleoast_agent import jobs as jobs_module
from paleoast_agent.analysis import AnalysisService
from paleoast_agent.catalog import CatalogService
from paleoast_agent.errors import AgentError
from paleoast_agent.jobs import JobManager, _Job
from paleoast_agent.project import ProjectStore
from paleoast_agent.snapshots import SnapshotService
from plugins import get_plugin_registry
from plugins.base import AnalysisPlugin, AnalysisResult


def working_project(tmp_path: Path) -> Path:
    store = ProjectStore(tmp_path / "demo")
    store.create(name="demo", matrix=DataMatrix([[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]], col_labels=["x", "y"]))
    snapshots = SnapshotService(store)
    snapshots.create("base_001")
    return snapshots.create_working_copy("base_001", "agent_001")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def registered_plugin(plugin: AnalysisPlugin):
    registry = get_plugin_registry()
    registry.register(plugin)
    try:
        yield plugin
    finally:
        registry.unregister(plugin.name)


class ReviewFigurePlugin(AnalysisPlugin):
    @property
    def name(self) -> str:
        return "review_figure"

    @property
    def description(self) -> str:
        return "Return a real matplotlib Figure"

    def parameter_signature(self) -> inspect.Signature:
        return inspect.Signature()

    def analyze(self, data: Any, **kwargs: Any) -> Figure:
        figure = Figure(figsize=(3, 2))
        axis = figure.add_subplot(111)
        axis.plot([0.0, 1.0, 2.0], [0.0, 1.0, 0.25], linewidth=3)
        return figure


class ReviewSeedPlugin(AnalysisPlugin):
    @property
    def name(self) -> str:
        return "review_seed"

    @property
    def description(self) -> str:
        return "Use an independent RNG and normalized parameters"

    def parameter_signature(self) -> inspect.Signature:
        return inspect.Signature(
            [
                inspect.Parameter("random_seed", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=int | None),
                inspect.Parameter(
                    "scales",
                    inspect.Parameter.KEYWORD_ONLY,
                    default=(1, 2),
                    annotation=tuple[int, ...],
                ),
            ]
        )

    def analyze(self, data: Any, *, random_seed: int | None = None, scales: tuple[int, ...] = (1, 2)) -> AnalysisResult:
        rng = np.random.default_rng(random_seed)
        return AnalysisResult(
            name=self.name,
            data={
                "random_seed": random_seed,
                "random_value": float(rng.random()),
                "scales_type": type(scales).__name__,
            },
            metadata={"summary": "seeded review plugin"},
        )


class ReviewRequiredSeedPlugin(AnalysisPlugin):
    @property
    def name(self) -> str:
        return "review_required_seed"

    @property
    def description(self) -> str:
        return "Require a keyword-only random seed"

    def parameter_signature(self) -> inspect.Signature:
        return inspect.Signature([inspect.Parameter("random_seed", inspect.Parameter.KEYWORD_ONLY, annotation=int)])

    def analyze(self, data: Any, *, random_seed: int) -> AnalysisResult:
        return AnalysisResult(
            name=self.name,
            data={"random_seed": random_seed},
            metadata={"summary": "required seed review plugin"},
        )


class ReviewLegacyPlugin(AnalysisPlugin):
    @property
    def name(self) -> str:
        return "review_legacy"

    @property
    def description(self) -> str:
        return "Legacy third-party plugin without parameter_signature"

    def analyze(self, data: Any, threshold: float = 0.5) -> AnalysisResult:
        return AnalysisResult(
            name=self.name,
            data={"threshold": threshold},
            metadata={"summary": "legacy review plugin"},
        )


class ReviewLegacyValuesPlugin(ReviewLegacyPlugin):
    @property
    def name(self) -> str:
        return "review_legacy_values"

    def analyze(self, values: Any, threshold: float = 0.5) -> AnalysisResult:
        return AnalysisResult(
            name=self.name,
            data={"threshold": threshold},
            metadata={"summary": "legacy values review plugin"},
        )


class ReviewWarningPlugin(AnalysisPlugin):
    @property
    def name(self) -> str:
        return "review_warning"

    @property
    def description(self) -> str:
        return "Emit Python and metadata warnings"

    def parameter_signature(self) -> inspect.Signature:
        return inspect.Signature()

    def analyze(self, data: Any, **kwargs: Any) -> AnalysisResult:
        warnings.warn("python warning", UserWarning, stacklevel=2)
        return AnalysisResult(
            name=self.name,
            data={"value": 1},
            metadata={"summary": "warning review plugin", "warnings": ["metadata warning"]},
        )


class ReviewFailingWarningPlugin(AnalysisPlugin):
    @property
    def name(self) -> str:
        return "review_failing_warning"

    @property
    def description(self) -> str:
        return "Emit a Python warning before failing"

    def parameter_signature(self) -> inspect.Signature:
        return inspect.Signature()

    def analyze(self, data: Any, **kwargs: Any) -> AnalysisResult:
        warnings.warn("before failure", UserWarning, stacklevel=2)
        raise RuntimeError("expected review failure")


class ReviewValuePlugin(AnalysisPlugin):
    @property
    def name(self) -> str:
        return "review_value"

    @property
    def description(self) -> str:
        return "Return a small JSON-safe value"

    def parameter_signature(self) -> inspect.Signature:
        return inspect.Signature()

    def analyze(self, data: Any, **kwargs: Any) -> AnalysisResult:
        return AnalysisResult(name=self.name, data={"value": 1}, metadata={"summary": "value review plugin"})


class ReviewFailingPlugin(AnalysisPlugin):
    @property
    def name(self) -> str:
        return "review_failing"

    @property
    def description(self) -> str:
        return "Fail after a measurable delay"

    def parameter_signature(self) -> inspect.Signature:
        return inspect.Signature()

    def analyze(self, data: Any, **kwargs: Any) -> AnalysisResult:
        time.sleep(0.05)
        raise RuntimeError("expected delayed failure")


def test_figure_payload_is_json_safe_and_still_saved_as_png_and_svg(tmp_path: Path) -> None:
    work = working_project(tmp_path)

    with registered_plugin(ReviewFigurePlugin()):
        record = AnalysisService().run(work, "review_figure", {})

    assert record.status == "succeeded"
    assert isinstance(record.payload, Figure)
    assert record.data == {"artifact_type": "figure"}
    result = read_json(work / "results" / f"{record.run_id}.json")
    assert result["data"] == {"artifact_type": "figure"}
    png_path = work / "figures" / f"{record.run_id}_review_figure.png"
    svg_path = work / "figures" / f"{record.run_id}_review_figure.svg"
    assert png_path.stat().st_size > 100
    assert "stroke:" in svg_path.read_text(encoding="utf-8")


def test_top_level_seed_is_injected_and_normalized_params_reach_analyze(tmp_path: Path) -> None:
    work = working_project(tmp_path)

    with registered_plugin(ReviewSeedPlugin()):
        service = AnalysisService()
        record = service.run(work, "review_seed", {"scales": (1, 2)}, seed=123)
        explicit = service.run(work, "review_seed", {"random_seed": 999, "scales": [1, 2]}, seed=123)

    assert record.data["random_seed"] == 123
    assert record.data["scales_type"] == "list"
    assert record.params["random_seed"] == 123
    assert record.params["scales"] == [1, 2]
    manifest = read_json(work / "manifests" / f"{record.run_id}.json")
    assert manifest["params"] == record.params
    assert explicit.data["random_seed"] == 999
    assert explicit.params["random_seed"] == 999


@pytest.mark.parametrize("mode", ["cancel", "timeout"])
def test_delayed_final_result_wins_over_cancel_or_timeout(tmp_path: Path, mode: str) -> None:
    result = {"status": "succeeded", "result": {"value": 42}}

    class DelayedOutput:
        def __init__(self) -> None:
            self.ready = threading.Event()
            self.timer = threading.Timer(0.05, self.ready.set)
            self.timer.start()

        def get_nowait(self) -> dict[str, Any]:
            raise queue.Empty

        def get(self, timeout: float) -> dict[str, Any]:
            # Delay relative to the caller's deadline instead of a wall-clock
            # timer: the timer could fire after the 0.2s drain window on a
            # loaded CI runner, which made this test flaky.
            time.sleep(min(0.02, max(timeout, 0.0) / 2))
            return result

        def close(self) -> None:
            self.timer.cancel()

        def join_thread(self) -> None:
            return None

    class FakeProcess:
        pid = None

        def is_alive(self) -> bool:
            return True

        def join(self, timeout: float | None = None) -> None:
            return None

    output = DelayedOutput()
    with closing(JobManager(tmp_path)) as jobs:
        job = _Job(job_id=f"delayed-{mode}", status="running", started_at=time.monotonic(), output=output)
        if mode == "cancel":
            job.cancel_event.set()
        else:
            job.started_at = time.monotonic() - 1.0
            job.timeout_s = 0.01
        try:
            outcome = jobs._supervise(job, FakeProcess())
        finally:
            output.close()

    assert outcome == ("succeeded", None, result)


def test_cleanup_drain_adopts_delayed_final_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = {"status": "succeeded", "result": {"value": 43}}

    class DelayedOutput:
        def __init__(self) -> None:
            self.ready = threading.Event()
            self.timer = threading.Timer(0.05, self.ready.set)
            self.timer.start()
            self.closed = False

        def get_nowait(self) -> dict[str, Any]:
            raise queue.Empty

        def get(self, timeout: float) -> dict[str, Any]:
            # Delay relative to the caller's deadline instead of a wall-clock
            # timer: the timer could fire after the 0.2s drain window on a
            # loaded CI runner, which made this test flaky.
            time.sleep(min(0.02, max(timeout, 0.0) / 2))
            return result

        def close(self) -> None:
            self.closed = True
            self.timer.cancel()

        def join_thread(self) -> None:
            return None

    class FakeProcess:
        pid = None

        def start(self) -> None:
            return None

        def is_alive(self) -> bool:
            return True

        def join(self, timeout: float | None = None) -> None:
            return None

        def close(self) -> None:
            return None

    class FakeContext:
        def __init__(self, output: DelayedOutput) -> None:
            self.output = output

        def Queue(self) -> DelayedOutput:
            return self.output

        def Process(self, target: Any, args: tuple[Any, ...]) -> FakeProcess:
            return FakeProcess()

    output = DelayedOutput()
    with closing(JobManager(tmp_path)) as jobs:
        jobs._context = FakeContext(output)
        monkeypatch.setattr(jobs, "_supervise", lambda job, process: ("cancelled", None, None))
        job = _Job(job_id="cleanup-delayed")
        jobs._store.create(job.job_id, {"created_at": time.time()})
        jobs._jobs[job.job_id] = job

        jobs._run(job, lambda: None, ())

        status = jobs.status(job.job_id)

    assert status["status"] == "succeeded"
    assert status["result"] == {"value": 43}
    assert output.closed


def test_direct_analysis_acquires_and_releases_snapshot_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work = working_project(tmp_path)
    instances: list[RecordingLock] = []

    class RecordingLock:
        def __init__(self, project_root: Path, snapshot_id: str) -> None:
            self.project_root = Path(project_root)
            self.snapshot_id = snapshot_id
            self.acquired = False
            self.released = False
            instances.append(self)

        def acquire(self) -> None:
            self.acquired = True

        def release(self) -> None:
            self.released = True

        def __enter__(self):
            self.acquire()
            return self

        def __exit__(self, exception_type, exception, traceback) -> None:
            self.release()

    monkeypatch.setattr(analysis_module, "SnapshotLock", RecordingLock, raising=False)

    AnalysisService().run(work, "pca", {"n_components": 1})

    assert len(instances) == 1
    assert instances[0].snapshot_id == work.name
    assert instances[0].project_root == work.parent.parent
    assert instances[0].acquired
    assert instances[0].released


def test_workflow_acquires_snapshot_lock_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work = working_project(tmp_path)
    instances: list[RecordingLock] = []

    class RecordingLock:
        def __init__(self, project_root: Path, snapshot_id: str) -> None:
            self.snapshot_id = snapshot_id
            self.acquired = False
            self.released = False
            instances.append(self)

        def acquire(self) -> None:
            self.acquired = True

        def release(self) -> None:
            self.released = True

        def __enter__(self):
            self.acquire()
            return self

        def __exit__(self, exception_type, exception, traceback) -> None:
            self.release()

    monkeypatch.setattr(analysis_module, "SnapshotLock", RecordingLock, raising=False)

    AnalysisService().run_workflow(
        work,
        [
            {"analysis": "pca", "params": {"n_components": 1}},
            {"analysis": "pca", "params": {"n_components": 2}},
        ],
    )

    assert len(instances) == 1
    assert instances[0].acquired
    assert instances[0].released


def test_job_workers_tell_analysis_service_parent_already_holds_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = working_project(tmp_path)
    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeRecord:
        def to_dict(self) -> dict[str, Any]:
            return {"run_id": "fake"}

    class FakeAnalysisService:
        def run(self, *args: Any, **kwargs: Any) -> FakeRecord:
            calls.append(("run", kwargs))
            return FakeRecord()

        def run_workflow(self, *args: Any, **kwargs: Any) -> list[FakeRecord]:
            calls.append(("workflow", kwargs))
            return []

    class RecordingOutput:
        def __init__(self) -> None:
            self.items: list[dict[str, Any]] = []

        def put(self, item: dict[str, Any]) -> None:
            self.items.append(item)

        def close(self) -> None:
            return None

        def join_thread(self) -> None:
            return None

    monkeypatch.setattr(jobs_module, "AnalysisService", FakeAnalysisService)
    output = RecordingOutput()
    project_root = work.parent.parent

    jobs_module._analysis_worker(str(project_root), work.name, "pca", {}, None, output)
    jobs_module._workflow_worker(str(project_root), work.name, [{"analysis": "pca", "params": {}}], None, output)

    assert [kind for kind, _ in calls] == ["run", "workflow"]
    assert all(kwargs.get("lock_held") is True for _, kwargs in calls)


@pytest.mark.parametrize(
    ("analysis", "expected"),
    [
        ("acf", ["max_lag", "nlags", "confidence", "min_samples"]),
        ("redfit", ["detrend", "n_periods", "window", "fap_level", "n_simulations", "random_seed"]),
        ("multitaper", ["NW", "n_periods", "fap_level"]),
        ("cross_correlation", ["max_lag", "confidence"]),
        ("autoassociation", ["n_bins", "max_pairs"]),
        ("mann_kendall", ["times", "pre_whitened"]),
        ("runs_test", ["expected_sign", "max_exact_n"]),
    ],
)
def test_cycle_catalog_exposes_forwarded_keyword_parameters(analysis: str, expected: list[str]) -> None:
    description = CatalogService().describe(analysis)

    assert [parameter["name"] for parameter in description["parameters"]] == expected


def test_legacy_plugin_catalog_describe_falls_back_to_analyze_signature(tmp_path: Path) -> None:
    with registered_plugin(ReviewLegacyPlugin()):
        catalog = CatalogService()
        assert "review_legacy" in [entry["name"] for entry in catalog.list()]
        description = catalog.describe("review_legacy")

    assert [parameter["name"] for parameter in description["parameters"]] == ["threshold"]
    assert description["parameters"][0]["default"] == 0.5


def test_legacy_plugin_run_falls_back_to_analyze_signature(tmp_path: Path) -> None:
    work = working_project(tmp_path)

    with registered_plugin(ReviewLegacyPlugin()):
        record = AnalysisService().run(work, "review_legacy", {"threshold": 0.75})

    assert record.status == "succeeded"
    assert record.data == {"threshold": 0.75}
    assert record.params == {"threshold": 0.75}


def test_legacy_plugin_fallback_excludes_first_positional_data_parameter(tmp_path: Path) -> None:
    work = working_project(tmp_path)

    with registered_plugin(ReviewLegacyValuesPlugin()):
        description = CatalogService().describe("review_legacy_values")
        record = AnalysisService().run(work, "review_legacy_values", {"threshold": 0.25})

    assert [parameter["name"] for parameter in description["parameters"]] == ["threshold"]
    assert record.status == "succeeded"
    assert record.data == {"threshold": 0.25}


def test_success_manifest_timing_includes_artifact_save_and_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = working_project(tmp_path)
    original_save = analysis_module.ArtifactService.save
    original_publish = analysis_module.publish_files

    def slow_save(self, *args: Any, **kwargs: Any):
        time.sleep(0.05)
        return original_save(self, *args, **kwargs)

    def slow_publish(*args: Any, **kwargs: Any):
        time.sleep(0.05)
        return original_publish(*args, **kwargs)

    monkeypatch.setattr(analysis_module.ArtifactService, "save", slow_save)
    monkeypatch.setattr(analysis_module, "publish_files", slow_publish)

    with registered_plugin(ReviewValuePlugin()):
        record = AnalysisService().run(work, "review_value", {})

    manifest = read_json(work / "manifests" / f"{record.run_id}.json")
    assert record.duration_s >= 0.08
    assert manifest["finished_at"] == record.finished_at
    assert manifest["duration_s"] == record.duration_s


def test_failure_manifest_timing_includes_final_publish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work = working_project(tmp_path)
    original_publish = analysis_module.publish_files

    def slow_publish(*args: Any, **kwargs: Any):
        time.sleep(0.05)
        return original_publish(*args, **kwargs)

    monkeypatch.setattr(analysis_module, "publish_files", slow_publish)

    with registered_plugin(ReviewFailingPlugin()), pytest.raises(AgentError) as caught:
        AnalysisService().run(work, "review_failing", {})

    run_id = caught.value.details["run_id"]
    manifest = read_json(work / "manifests" / f"{run_id}.json")
    assert manifest["status"] == "failed"
    assert manifest["duration_s"] >= 0.08


def test_python_warnings_are_written_to_record_and_manifest(tmp_path: Path) -> None:
    work = working_project(tmp_path)

    with registered_plugin(ReviewWarningPlugin()):
        record = AnalysisService().run(work, "review_warning", {})

    manifest = read_json(work / "manifests" / f"{record.run_id}.json")
    assert record.warnings == ["python warning", "metadata warning"]
    assert manifest["warnings"] == record.warnings


def test_workflow_top_level_seed_satisfies_required_parameter(tmp_path: Path) -> None:
    work = working_project(tmp_path)

    with registered_plugin(ReviewRequiredSeedPlugin()):
        records = AnalysisService().run_workflow(
            work,
            [{"analysis": "review_required_seed", "params": {}}],
            seed=7,
        )

    assert records[0].status == "succeeded"
    assert records[0].params == {"random_seed": 7}
    assert records[0].seed == 7


def test_invalid_working_root_does_not_create_lock_directory(tmp_path: Path) -> None:
    invalid = tmp_path / "a" / "not_a_project"
    invalid.mkdir(parents=True)

    with pytest.raises(AgentError) as caught:
        AnalysisService().run_workflow(invalid, [])

    assert caught.value.code == "invalid_project"
    assert not (tmp_path / ".paleoast" / "locks").exists()


def test_python_warnings_survive_failure_path(tmp_path: Path) -> None:
    work = working_project(tmp_path)

    with registered_plugin(ReviewFailingWarningPlugin()), pytest.raises(AgentError) as caught:
        AnalysisService().run(work, "review_failing_warning", {})

    run_id = caught.value.details["run_id"]
    result = read_json(work / "results" / f"{run_id}.json")
    manifest = read_json(work / "manifests" / f"{run_id}.json")
    assert result["warnings"] == ["before failure"]
    assert manifest["warnings"] == ["before failure"]
