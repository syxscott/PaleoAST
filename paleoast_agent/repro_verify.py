from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path, PurePosixPath
from typing import Any

from .errors import AgentError
from .jsoncodec import loads_strict
from .paths import checked_project_path, safe_relative_path

_MANIFEST_FORMAT = "paleoast_run_manifest_v1"
_REQUIRED_MANIFEST_FIELDS = {
    "format",
    "run_id",
    "analysis",
    "params",
    "input_hash",
    "software",
    "status",
    "artifacts",
}
_VOLATILE_FIELDS = {"run_id", "started_at", "finished_at", "duration_s"}
_SAFE_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
_SHARED_RESULT_FIELDS = ("analysis", "params", "input_hash", "status", "warnings", "error", "seed")


def _validate_tolerance(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AgentError("invalid_tolerance", f"{name} must be a finite non-negative number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise AgentError("invalid_tolerance", f"{name} must be a finite non-negative number") from exc
    if not math.isfinite(number) or number < 0:
        raise AgentError("invalid_tolerance", f"{name} must be a finite non-negative number")
    return number


def _invalid_manifest(message: str, *, side: str | None = None, run_id: str | None = None) -> AgentError:
    details: dict[str, Any] = {}
    if side is not None:
        details["side"] = side
    if run_id is not None:
        details["run_id"] = run_id
    return AgentError("invalid_manifest", message, details)


def _validate_json_value(value: Any, *, side: str, path: str = "$") -> None:
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _invalid_manifest("Manifest numbers must be finite", side=side)
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(item, side=side, path=f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise _invalid_manifest("Manifest object keys must be strings", side=side)
            _validate_json_value(item, side=side, path=f"{path}.{key}")
        return
    raise _invalid_manifest(f"Manifest contains a non-JSON value at {path}", side=side)


def _normalize_artifact_path(path: str, run_id: str) -> str:
    parts = PurePosixPath(path).parts
    normalized: list[str] = []
    for index, part in enumerate(parts):
        if part == run_id:
            normalized.append("<run_id>")
        elif index == len(parts) - 1 and part.startswith(run_id):
            suffix = part[len(run_id) :]
            normalized.append(f"<run_id>{suffix}" if not suffix or suffix[0] in "_.-" else part)
        else:
            normalized.append(part)
    return "/".join(normalized)


def _artifact_map(manifest: dict[str, Any], *, side: str) -> dict[str, dict[str, Any]]:
    artifacts = manifest["artifacts"]
    if not isinstance(artifacts, list):
        raise _invalid_manifest("Manifest artifacts must be a list", side=side)
    normalized: dict[str, dict[str, Any]] = {}
    for artifact in artifacts:
        if not isinstance(artifact, dict) or not isinstance(artifact.get("path"), str):
            raise _invalid_manifest("Each artifact must be an object with a path", side=side)
        try:
            safe_relative_path(artifact["path"])
        except AgentError as exc:
            raise _invalid_manifest("Artifact path must be project-relative", side=side) from exc
        sha256 = artifact.get("sha256")
        if not isinstance(sha256, str) or not _SHA256.fullmatch(sha256):
            raise _invalid_manifest("Each artifact must have a valid sha256", side=side)
        name = _normalize_artifact_path(artifact["path"], manifest["run_id"])
        if name in normalized:
            raise _invalid_manifest("Manifest contains duplicate normalized artifact paths", side=side)
        descriptor = {key: value for key, value in artifact.items() if key != "sha256"}
        descriptor["path"] = name
        normalized[name] = descriptor
    return normalized


def _validate_manifest(value: Any, *, side: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _invalid_manifest("Manifest must be a JSON object", side=side)
    if not _REQUIRED_MANIFEST_FIELDS.issubset(value):
        raise _invalid_manifest("Manifest is missing required fields", side=side)
    if value["format"] != _MANIFEST_FORMAT:
        raise _invalid_manifest("Unsupported manifest format", side=side)
    if not isinstance(value["run_id"], str) or not _SAFE_RUN_ID.fullmatch(value["run_id"]):
        raise _invalid_manifest("Manifest run_id must be a safe identifier", side=side)
    if not isinstance(value["analysis"], str) or not value["analysis"]:
        raise _invalid_manifest("Manifest analysis must be a non-empty string", side=side)
    if not isinstance(value["params"], dict):
        raise _invalid_manifest("Manifest params must be an object", side=side)
    if not isinstance(value["input_hash"], str) or not _SHA256.fullmatch(value["input_hash"]):
        raise _invalid_manifest("Manifest input_hash must be a SHA-256 hex digest", side=side)
    if not isinstance(value["software"], dict):
        raise _invalid_manifest("Manifest software must be an object", side=side)
    if not isinstance(value["status"], str) or not value["status"].strip():
        raise _invalid_manifest("Manifest status must be a non-empty string", side=side)
    _validate_json_value(value, side=side)
    _artifact_map(value, side=side)
    return value


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_discrete_path(path: str) -> bool:
    field = re.sub(r"\[\d+\]", "", path).rsplit(".", 1)[-1].casefold()
    return (
        field in {"seed", "id", "ids", "count", "counts", "revision"}
        or field.endswith(("_id", "_ids", "_count", "_counts", "_seed"))
        or field.startswith("n_")
        or field == "max_iterations"
    )


def _numbers_equal(left: int | float, right: int | float, rtol: float, atol: float, path: str) -> bool:
    if isinstance(left, int) and isinstance(right, int):
        return left == right
    if isinstance(left, int) != isinstance(right, int):
        return left == right
    if _is_discrete_path(path):
        return left == right
    try:
        return math.isclose(left, right, rel_tol=rtol, abs_tol=atol)
    except OverflowError as exc:
        raise AgentError(
            "invalid_number", "Numeric values are outside the supported comparison range", {"path": path}
        ) from exc


def _difference(
    path: str, left: Any, right: Any, *, left_present: bool = True, right_present: bool = True
) -> dict[str, Any]:
    return {
        "path": path,
        "left": left,
        "right": right,
        "left_present": left_present,
        "right_present": right_present,
    }


def _child_path(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _compare_values(
    left: Any,
    right: Any,
    path: str,
    differences: list[dict[str, Any]],
    *,
    rtol: float,
    atol: float,
) -> None:
    if _is_number(left) and _is_number(right):
        if not _numbers_equal(left, right, rtol, atol, path):
            differences.append(_difference(path, left, right))
        return
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(left.keys() | right.keys()):
            child = _child_path(path, key)
            if key not in left:
                differences.append(_difference(child, None, right[key], left_present=False))
            elif key not in right:
                differences.append(_difference(child, left[key], None, right_present=False))
            else:
                _compare_values(left[key], right[key], child, differences, rtol=rtol, atol=atol)
        return
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            differences.append(_difference(path, len(left), len(right)))
        for index, (left_item, right_item) in enumerate(zip(left, right, strict=False)):
            _compare_values(left_item, right_item, f"{path}[{index}]", differences, rtol=rtol, atol=atol)
        return
    if type(left) is not type(right) or left != right:
        differences.append(_difference(path, left, right))


def _categorized(category: str, differences: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"category": category, **difference} for difference in differences]


def compare_manifests(
    left: dict[str, Any], right: dict[str, Any], rtol: float = 1e-7, atol: float = 1e-12
) -> dict[str, Any]:
    """Compare run manifests while ignoring run identity and byte-level volatility."""

    rtol = _validate_tolerance(rtol, "rtol")
    atol = _validate_tolerance(atol, "atol")
    left = _validate_manifest(left, side="left")
    right = _validate_manifest(right, side="right")

    environment_differences: list[dict[str, Any]] = []
    _compare_values(left["software"], right["software"], "software", environment_differences, rtol=rtol, atol=atol)

    artifact_differences: list[dict[str, Any]] = []
    left_artifacts = _artifact_map(left, side="left")
    right_artifacts = _artifact_map(right, side="right")
    for name in sorted(left_artifacts.keys() | right_artifacts.keys()):
        path = f"artifacts[{name}]"
        if name not in left_artifacts:
            artifact_differences.append(_difference(path, None, right_artifacts[name], left_present=False))
        elif name not in right_artifacts:
            artifact_differences.append(_difference(path, left_artifacts[name], None, right_present=False))
        else:
            _compare_values(
                left_artifacts[name], right_artifacts[name], path, artifact_differences, rtol=rtol, atol=atol
            )

    semantic_differences: list[dict[str, Any]] = []
    left_semantic = {
        key: value for key, value in left.items() if key not in _VOLATILE_FIELDS | {"software", "artifacts"}
    }
    right_semantic = {
        key: value for key, value in right.items() if key not in _VOLATILE_FIELDS | {"software", "artifacts"}
    }
    _compare_values(left_semantic, right_semantic, "", semantic_differences, rtol=rtol, atol=atol)

    differences = [
        *_categorized("environment", environment_differences),
        *_categorized("artifacts", artifact_differences),
        *_categorized("semantic", semantic_differences),
    ]
    return {
        "equivalent": not differences,
        "rtol": rtol,
        "atol": atol,
        "environment_equal": not environment_differences,
        "artifacts_equal": not artifact_differences,
        "semantic_equal": not semantic_differences,
        "environment_differences": environment_differences,
        "artifact_differences": artifact_differences,
        "semantic_differences": semantic_differences,
        "differences": differences,
    }


def _checked_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not _SAFE_RUN_ID.fullmatch(run_id):
        raise AgentError("invalid_run_id", "Run identifier must be a short safe path segment")
    return run_id


def _load_manifest(root: Path, run_id: str) -> dict[str, Any]:
    relative = Path("manifests") / f"{run_id}.json"
    path = checked_project_path(root, relative)
    if not path.is_file():
        raise AgentError(
            "manifest_not_found", "Run manifest was not found", {"run_id": run_id, "path": relative.as_posix()}
        )
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise _invalid_manifest("Run manifest could not be read as UTF-8", run_id=run_id) from exc
    try:
        payload = loads_strict(text)
    except AgentError as exc:
        raise _invalid_manifest("Run manifest is not valid JSON", run_id=run_id) from exc
    manifest = _validate_manifest(payload, side="manifest")
    if manifest["run_id"] != run_id:
        raise _invalid_manifest("Run manifest identity does not match its filename", run_id=run_id)
    return manifest


def _load_result(root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    result_artifacts = [item for item in manifest["artifacts"] if item.get("kind") == "result"]
    if len(result_artifacts) != 1:
        raise _invalid_manifest("Run manifest must contain exactly one result artifact", run_id=manifest["run_id"])
    relative = safe_relative_path(result_artifacts[0]["path"])
    path = checked_project_path(root, relative)
    if not path.is_file():
        raise AgentError(
            "result_not_found",
            "Run result artifact was not found",
            {"run_id": manifest["run_id"], "path": relative.as_posix()},
        )
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise AgentError("invalid_result", "Run result could not be read as UTF-8") from exc
    try:
        payload = loads_strict(text)
    except AgentError as exc:
        raise AgentError("invalid_result", "Run result is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise AgentError("invalid_result", "Run result must be a JSON object")
    if payload.get("run_id") != manifest["run_id"] or payload.get("analysis") != manifest["analysis"]:
        raise AgentError("invalid_result", "Run result identity does not match its manifest")
    return payload


def _verify_artifacts(root: Path, manifest: dict[str, Any]) -> None:
    for artifact in manifest["artifacts"]:
        relative = safe_relative_path(artifact["path"])
        path = checked_project_path(root, relative)
        if not path.is_file():
            code = "result_not_found" if artifact.get("kind") == "result" else "artifact_not_found"
            raise AgentError(
                code,
                "Run artifact was not found",
                {"run_id": manifest["run_id"], "path": relative.as_posix()},
            )
        try:
            with path.open("rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
        except OSError as exc:
            raise AgentError(
                "artifact_unreadable",
                "Run artifact could not be read",
                {"run_id": manifest["run_id"], "path": relative.as_posix()},
            ) from exc
        if actual != artifact["sha256"].lower():
            raise AgentError(
                "artifact_checksum_mismatch",
                "Run artifact checksum does not match its manifest",
                {"run_id": manifest["run_id"], "path": relative.as_posix()},
            )


def _validate_result_semantics(result: dict[str, Any], manifest: dict[str, Any]) -> None:
    differences: list[dict[str, Any]] = []
    fields: list[str] = []
    for field in _SHARED_RESULT_FIELDS:
        if field not in manifest:
            continue
        before = len(differences)
        if field not in result:
            differences.append(_difference(field, None, manifest[field], left_present=False))
        else:
            _compare_values(result[field], manifest[field], field, differences, rtol=0, atol=0)
        if len(differences) > before:
            fields.append(field)
    if differences:
        raise AgentError(
            "invalid_result",
            "Run result semantics do not match its manifest",
            {"run_id": manifest["run_id"], "fields": fields},
        )


def _result_semantics(result: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value for key, value in result.items() if key not in _VOLATILE_FIELDS and key not in {"software", "plugin"}
    }


def verify_run(
    root: str | Path,
    run_id: str,
    baseline_run_id: str,
    rtol: float = 1e-7,
    atol: float = 1e-12,
) -> dict[str, Any]:
    """Verify a run against a baseline manifest and its result artifact."""

    run_id = _checked_run_id(run_id)
    baseline_run_id = _checked_run_id(baseline_run_id)
    root = Path(root)
    manifest = _load_manifest(root, run_id)
    baseline = _load_manifest(root, baseline_run_id)
    result = _load_result(root, manifest)
    baseline_result = _load_result(root, baseline)
    _verify_artifacts(root, manifest)
    _verify_artifacts(root, baseline)
    _validate_result_semantics(result, manifest)
    _validate_result_semantics(baseline_result, baseline)
    comparison = compare_manifests(manifest, baseline, rtol=rtol, atol=atol)

    result_differences: list[dict[str, Any]] = []
    _compare_values(
        _result_semantics(result, manifest),
        _result_semantics(baseline_result, baseline),
        "result",
        result_differences,
        rtol=comparison["rtol"],
        atol=comparison["atol"],
    )

    environment_differences = list(comparison["environment_differences"])
    for field in ("software", "plugin"):
        field_differences: list[dict[str, Any]] = []
        _compare_values(
            result.get(field),
            baseline_result.get(field),
            f"result.{field}",
            field_differences,
            rtol=comparison["rtol"],
            atol=comparison["atol"],
        )
        environment_differences.extend(field_differences)

    artifact_differences = comparison["artifact_differences"]
    semantic_differences = comparison["semantic_differences"]
    differences = [
        *_categorized("environment", environment_differences),
        *_categorized("artifacts", artifact_differences),
        *_categorized("result", result_differences),
        *_categorized("semantic", semantic_differences),
    ]
    return {
        "run_id": run_id,
        "baseline_run_id": baseline_run_id,
        "equivalent": not differences,
        "rtol": comparison["rtol"],
        "atol": comparison["atol"],
        "manifest_equal": comparison["equivalent"],
        "result_equal": not result_differences,
        "environment_equal": not environment_differences,
        "artifacts_equal": not artifact_differences,
        "semantic_equal": not semantic_differences,
        "environment_differences": environment_differences,
        "artifact_differences": artifact_differences,
        "result_differences": result_differences,
        "semantic_differences": semantic_differences,
        "differences": differences,
    }
