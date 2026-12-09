from __future__ import annotations

import errno
import hashlib
import json
import multiprocessing
import os
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from threading import Barrier, Event, Thread
from types import SimpleNamespace
from typing import Any

import pytest

import paleoast_agent.paths as paths_module
import paleoast_agent.registry as registry_module
from paleoast_agent.errors import AgentError
from paleoast_agent.jsoncodec import dumps_canonical
from paleoast_agent.registry import REGISTRY_FORMAT, REGISTRY_SCHEMA_VERSION, ProjectRegistry


def make_root(tmp_path: Path, name: str = "project") -> Path:
    root = tmp_path / name
    root.mkdir()
    return root


def read_payload(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def add_in_process(path: str, project_id: str, root: str) -> dict[str, Any]:
    return ProjectRegistry(Path(path)).add(project_id, Path(root))


def test_acquire_posix_parent_opens_one_component_per_descriptor(monkeypatch: pytest.MonkeyPatch) -> None:
    components = [
        (PurePosixPath("/tmp"), SimpleNamespace(st_mode=registry_module.stat.S_IFDIR, st_dev=1, st_ino=10)),
        (PurePosixPath("/tmp/paleoast"), SimpleNamespace(st_mode=registry_module.stat.S_IFDIR, st_dev=1, st_ino=10)),
    ]
    opened: list[tuple[str, int | None]] = []

    def fake_open(path: Path, flags: int, *, dir_fd: int | None = None) -> int:
        opened.append((str(path), dir_fd))
        return len(opened)

    def fake_fstat(descriptor: int) -> Any:
        return components[0][1]

    real_os = registry_module.os
    proxy_os = SimpleNamespace(
        O_RDONLY=real_os.O_RDONLY,
        O_DIRECTORY=getattr(real_os, "O_DIRECTORY", 0),
        O_NOFOLLOW=getattr(real_os, "O_NOFOLLOW", 0),
        open=fake_open,
        fstat=fake_fstat,
    )
    monkeypatch.setattr(registry_module, "Path", PurePosixPath)
    monkeypatch.setattr(registry_module, "os", proxy_os)
    descriptors: list[int] = []

    result = registry_module._acquire_posix_parent(
        PurePosixPath("/tmp/paleoast/registry.json"), components, descriptors
    )

    assert result == 3
    assert opened == [("/", None), ("tmp", 1), ("paleoast", 2)]
    assert descriptors == [1, 2, 3]


@pytest.mark.parametrize("error_number", [errno.ELOOP, errno.ENOTDIR])
def test_acquire_posix_parent_maps_symlink_errors_to_path_escape(
    monkeypatch: pytest.MonkeyPatch, error_number: int
) -> None:
    components = [
        (PurePosixPath("/tmp"), SimpleNamespace(st_mode=registry_module.stat.S_IFDIR, st_dev=1, st_ino=10)),
    ]
    real_os = registry_module.os

    def fake_open(path: Path, flags: int, *, dir_fd: int | None = None) -> int:
        if dir_fd is None:
            return 10
        raise OSError(error_number, "symbolic link parent")

    proxy_os = SimpleNamespace(
        O_RDONLY=real_os.O_RDONLY,
        O_DIRECTORY=getattr(real_os, "O_DIRECTORY", 0),
        O_NOFOLLOW=getattr(real_os, "O_NOFOLLOW", 0),
        open=fake_open,
        fstat=lambda descriptor: components[0][1],
    )
    monkeypatch.setattr(registry_module, "Path", PurePosixPath)
    monkeypatch.setattr(registry_module, "os", proxy_os)

    with pytest.raises(AgentError) as caught:
        registry_module._acquire_posix_parent(PurePosixPath("/tmp/paleoast/registry.json"), components, [])

    assert caught.value.code == "path_escape"


def test_add_persists_canonical_record_and_resolves(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    marker = root / "project.json"
    marker.write_text('{"name":"demo"}', encoding="utf-8")
    path = tmp_path / "state" / "registry.json"
    path.parent.mkdir()
    registry = ProjectRegistry(path)

    record = registry.add("alpha", root, name="Alpha")

    expected = {"project_id": "alpha", "root": root.resolve().as_posix(), "name": "Alpha"}
    assert record == expected
    assert registry.path == path.resolve()
    assert path.read_text(encoding="utf-8") == dumps_canonical(
        {"format": REGISTRY_FORMAT, "schema_version": REGISTRY_SCHEMA_VERSION, "projects": [expected]}
    )
    assert ProjectRegistry(path).resolve("alpha") == root.resolve()
    assert registry.list() == {"projects": [expected]}
    assert marker.read_text(encoding="utf-8") == '{"name":"demo"}'
    assert sorted(item.name for item in root.iterdir()) == ["project.json"]


def test_add_defaults_name_to_project_id(tmp_path: Path) -> None:
    root = make_root(tmp_path)

    record = ProjectRegistry(tmp_path / "registry.json").add("alpha", root)

    assert record["name"] == "alpha"


def test_missing_registry_lists_empty_without_creating_files(tmp_path: Path) -> None:
    path = tmp_path / "state" / "registry.json"
    registry = ProjectRegistry(path)

    assert registry.list() == {"projects": []}
    with pytest.raises(AgentError) as caught:
        registry.resolve("missing")
    assert caught.value.code == "project_not_found"
    assert not path.exists()
    assert not path.parent.exists()


def test_reads_ignore_directory_created_after_construction(tmp_path: Path) -> None:
    injected_root = make_root(tmp_path, "injected-root")
    state = tmp_path / "state"
    registry = ProjectRegistry(state / "registry.json")
    state.mkdir()
    injected_bytes = dumps_canonical(
        {
            "format": REGISTRY_FORMAT,
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "projects": [{"project_id": "injected", "root": injected_root.resolve().as_posix(), "name": "Injected"}],
        }
    ).encode("utf-8")
    (state / "registry.json").write_bytes(injected_bytes)

    assert registry.list() == {"projects": []}
    with pytest.raises(AgentError) as caught:
        registry.resolve("injected")
    assert caught.value.code == "project_not_found"
    assert (state / "registry.json").read_bytes() == injected_bytes


def test_add_missing_parent_fails_closed_without_creating_it(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    path = tmp_path / "state" / "registry.json"
    registry = ProjectRegistry(path)

    with pytest.raises(AgentError) as caught:
        registry.add("alpha", root)

    assert caught.value.code == "registry_io_error"
    assert not path.parent.exists()


def test_add_missing_parent_rebound_after_validation_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_root(tmp_path)
    state = tmp_path / "state"
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_registry = outside / "registry.json"
    outside_bytes = dumps_canonical(
        {"format": REGISTRY_FORMAT, "schema_version": REGISTRY_SCHEMA_VERSION, "projects": []}
    ).encode("utf-8")
    outside_registry.write_bytes(outside_bytes)
    registry = ProjectRegistry(state / "registry.json")
    original_validate = registry_module._validate_registry_parent
    rebound = False

    def validate_then_rebind(candidate: Path) -> Any:
        nonlocal rebound
        result = original_validate(candidate)
        if not rebound:
            state.mkdir()
            state.rename(tmp_path / "original-state")
            outside.rename(state)
            rebound = True
        return result

    monkeypatch.setattr(registry_module, "_validate_registry_parent", validate_then_rebind)

    with pytest.raises(AgentError) as caught:
        registry.add("alpha", root)

    assert caught.value.code == "registry_io_error"
    assert rebound
    assert (state / "registry.json").read_bytes() == outside_bytes
    assert list(state.glob(".*.lock")) == []


def test_registry_path_is_canonical_absolute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    registry = ProjectRegistry(Path("state") / "registry.json")

    assert registry.path == (tmp_path / "state" / "registry.json").resolve()
    assert not registry.path.exists()


def test_relative_and_dot_segment_roots_are_canonicalized(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = make_root(tmp_path)
    monkeypatch.chdir(tmp_path)
    registry = ProjectRegistry(tmp_path / "registry.json")

    record = registry.add("alpha", Path("project") / ".." / "project")

    assert record["root"] == root.resolve().as_posix()
    assert registry.resolve("alpha") == root.resolve()


def test_symlink_root_resolves_to_registered_target(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    link = tmp_path / "alias"
    try:
        link.symlink_to(root, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is not permitted on this host")

    record = ProjectRegistry(tmp_path / "registry.json").add("alpha", link)

    assert record["root"] == root.resolve().as_posix()


def test_registry_file_symlink_is_rejected_at_construction(tmp_path: Path) -> None:
    target = tmp_path / "target.json"
    target.write_text("[]", encoding="utf-8")
    link = tmp_path / "registry.json"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlink creation is not permitted on this host")

    with pytest.raises(AgentError) as caught:
        ProjectRegistry(link)

    assert caught.value.code == "path_escape"
    assert target.read_text(encoding="utf-8") == "[]"


def test_registry_parent_symlink_is_rejected_at_construction(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    link = tmp_path / "alias"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is not permitted on this host")

    with pytest.raises(AgentError) as caught:
        ProjectRegistry(link / "registry.json")

    assert caught.value.code == "path_escape"
    assert list(outside.iterdir()) == []


def test_constructor_rejects_parent_rebound_after_lstat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = tmp_path / "state"
    state.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_registry = outside / "registry.json"
    outside_bytes = dumps_canonical(
        {"format": REGISTRY_FORMAT, "schema_version": REGISTRY_SCHEMA_VERSION, "projects": []}
    ).encode("utf-8")
    outside_registry.write_bytes(outside_bytes)
    original_lstat = Path.lstat
    rebound = False

    def lstat_then_rebind(candidate: Path) -> os.stat_result:
        nonlocal rebound
        result = original_lstat(candidate)
        if candidate == state and not rebound:
            state.rename(tmp_path / "original-state")
            try:
                state.symlink_to(outside, target_is_directory=True)
            except OSError:
                pytest.skip("symlink creation is not permitted on this host")
            rebound = True
        return result

    monkeypatch.setattr(Path, "lstat", lstat_then_rebind)

    with pytest.raises(AgentError) as caught:
        ProjectRegistry(state / "registry.json")

    assert caught.value.code == "path_escape"
    assert rebound
    assert outside_registry.read_bytes() == outside_bytes


def test_add_rejects_parent_replaced_with_real_directory_after_construction(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    state = tmp_path / "state"
    state.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_registry = outside / "registry.json"
    outside_bytes = dumps_canonical(
        {"format": REGISTRY_FORMAT, "schema_version": REGISTRY_SCHEMA_VERSION, "projects": []}
    ).encode("utf-8")
    outside_registry.write_bytes(outside_bytes)
    registry = ProjectRegistry(state / "registry.json")

    state.rename(tmp_path / "original-state")
    outside.rename(state)

    with pytest.raises(AgentError) as caught:
        registry.add("alpha", root)

    assert caught.value.code == "path_escape"
    assert (state / "registry.json").read_bytes() == outside_bytes
    assert list(state.glob(".*.lock")) == []


@pytest.mark.parametrize("project_id", ["", "../escape", "a/b", "a\\b", ".hidden", "C:escape", "a" * 65])
@pytest.mark.parametrize("operation", ["add", "remove", "resolve"])
def test_unsafe_identifiers_are_rejected(tmp_path: Path, project_id: str, operation: str) -> None:
    root = make_root(tmp_path)
    registry = ProjectRegistry(tmp_path / "registry.json")

    with pytest.raises(AgentError) as caught:
        if operation == "add":
            registry.add(project_id, root)
        else:
            getattr(registry, operation)(project_id)

    assert caught.value.code == "invalid_identifier"


@pytest.mark.parametrize("project_id", [None, 123, True])
def test_non_string_identifiers_are_rejected(tmp_path: Path, project_id: Any) -> None:
    root = make_root(tmp_path)
    registry = ProjectRegistry(tmp_path / "registry.json")

    with pytest.raises(AgentError) as caught:
        registry.add(project_id, root)  # type: ignore[arg-type]

    assert caught.value.code == "invalid_identifier"


def test_add_rejects_missing_root_without_creating_it(tmp_path: Path) -> None:
    root = tmp_path / "missing"
    registry = ProjectRegistry(tmp_path / "registry.json")

    with pytest.raises(AgentError) as caught:
        registry.add("alpha", root)

    assert caught.value.code == "invalid_project_root"
    assert not root.exists()
    assert not registry.path.exists()


def test_add_rejects_file_root(tmp_path: Path) -> None:
    root = tmp_path / "not-a-directory"
    root.write_text("file", encoding="utf-8")

    with pytest.raises(AgentError) as caught:
        ProjectRegistry(tmp_path / "registry.json").add("alpha", root)

    assert caught.value.code == "invalid_project_root"


@pytest.mark.parametrize("root", ["", None, 123])
def test_add_rejects_invalid_root_values(tmp_path: Path, root: Any) -> None:
    registry = ProjectRegistry(tmp_path / "registry.json")

    with pytest.raises(AgentError) as caught:
        registry.add("alpha", root)  # type: ignore[arg-type]

    assert caught.value.code == "invalid_project_root"


def test_add_rejects_invalid_name(tmp_path: Path) -> None:
    root = make_root(tmp_path)

    with pytest.raises(AgentError) as caught:
        ProjectRegistry(tmp_path / "registry.json").add("alpha", root, name=123)  # type: ignore[arg-type]

    assert caught.value.code == "invalid_project_name"


def test_duplicate_project_id_is_rejected_without_overwrite(tmp_path: Path) -> None:
    first_root = make_root(tmp_path, "first")
    second_root = make_root(tmp_path, "second")
    path = tmp_path / "registry.json"
    registry = ProjectRegistry(path)
    registry.add("alpha", first_root, name="First")
    before = path.read_bytes()

    with pytest.raises(AgentError) as caught:
        registry.add("alpha", second_root, name="Second")

    assert caught.value.code == "project_exists"
    assert path.read_bytes() == before
    assert registry.resolve("alpha") == first_root.resolve()


def test_duplicate_canonical_root_is_rejected(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    registry = ProjectRegistry(tmp_path / "registry.json")
    registry.add("alpha", root)

    with pytest.raises(AgentError) as caught:
        registry.add("beta", root / ".." / root.name)

    assert caught.value.code == "duplicate_project_root"
    assert [item["project_id"] for item in registry.list()["projects"]] == ["alpha"]


def test_remove_returns_record_and_allows_readding(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    path = tmp_path / "registry.json"
    registry = ProjectRegistry(path)
    record = registry.add("alpha", root)

    assert registry.remove("alpha") == record
    assert registry.list() == {"projects": []}
    with pytest.raises(AgentError) as caught:
        registry.resolve("alpha")
    assert caught.value.code == "project_not_found"
    assert read_payload(path)["projects"] == []

    assert registry.add("alpha", root) == record


@pytest.mark.parametrize("operation", ["remove", "resolve"])
def test_unknown_project_is_typed_error(tmp_path: Path, operation: str) -> None:
    registry = ProjectRegistry(tmp_path / "registry.json")

    with pytest.raises(AgentError) as caught:
        getattr(registry, operation)("missing")

    assert caught.value.code == "project_not_found"


def test_list_is_sorted_and_returns_independent_records(tmp_path: Path) -> None:
    first_root = make_root(tmp_path, "first")
    second_root = make_root(tmp_path, "second")
    registry = ProjectRegistry(tmp_path / "registry.json")
    registry.add("beta", second_root)
    registry.add("alpha", first_root)

    listed = registry.list()
    listed["projects"][0]["name"] = "changed"

    assert [item["project_id"] for item in listed["projects"]] == ["alpha", "beta"]
    assert registry.list()["projects"][0]["name"] == "alpha"


def test_resolve_revalidates_registered_root(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    registry = ProjectRegistry(tmp_path / "registry.json")
    registry.add("alpha", root)
    root.rmdir()

    assert registry.list()["projects"][0]["project_id"] == "alpha"
    with pytest.raises(AgentError) as caught:
        registry.resolve("alpha")
    assert caught.value.code == "invalid_project_root"


@pytest.mark.parametrize(
    "case",
    [
        "invalid_json",
        "invalid_utf8",
        "top_level_list",
        "wrong_format",
        "wrong_version",
        "projects_not_list",
        "unsafe_id",
        "relative_root",
        "invalid_name",
        "surrogate_name",
        "duplicate_id",
        "duplicate_root",
    ],
)
def test_corrupt_registry_is_typed_and_never_overwritten(tmp_path: Path, case: str) -> None:
    root = make_root(tmp_path)
    path = tmp_path / "registry.json"
    record = {"project_id": "alpha", "root": root.resolve().as_posix(), "name": "Alpha"}
    payload = {"format": REGISTRY_FORMAT, "schema_version": REGISTRY_SCHEMA_VERSION, "projects": [record]}
    if case == "top_level_list":
        content = dumps_canonical([]).encode("utf-8")
    elif case == "wrong_format":
        content = dumps_canonical({**payload, "format": "other"}).encode("utf-8")
    elif case == "wrong_version":
        content = dumps_canonical({**payload, "schema_version": True}).encode("utf-8")
    elif case == "projects_not_list":
        content = dumps_canonical({**payload, "projects": {}}).encode("utf-8")
    elif case == "unsafe_id":
        content = dumps_canonical({**payload, "projects": [{**record, "project_id": "../escape"}]}).encode("utf-8")
    elif case == "relative_root":
        content = dumps_canonical({**payload, "projects": [{**record, "root": "relative/project"}]}).encode("utf-8")
    elif case == "invalid_name":
        content = dumps_canonical({**payload, "projects": [{**record, "name": 123}]}).encode("utf-8")
    elif case == "surrogate_name":
        content = json.dumps({**payload, "projects": [{**record, "name": "\ud800"}]}, ensure_ascii=True).encode("ascii")
    elif case == "duplicate_id":
        content = dumps_canonical({**payload, "projects": [record, record]}).encode("utf-8")
    elif case == "duplicate_root":
        content = dumps_canonical({**payload, "projects": [record, {**record, "project_id": "beta"}]}).encode("utf-8")
    elif case == "invalid_utf8":
        content = b"\xff\xfe"
    else:
        content = b"{not json"
    path.write_bytes(content)
    registry = ProjectRegistry(path)

    with pytest.raises(AgentError) as listed:
        registry.list()
    assert listed.value.code == "invalid_registry"
    with pytest.raises(AgentError) as added:
        registry.add("beta", root)
    assert added.value.code == "invalid_registry"
    assert path.read_bytes() == content


def test_atomic_write_failure_preserves_previous_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first_root = make_root(tmp_path, "first")
    second_root = make_root(tmp_path, "second")
    path = tmp_path / "registry.json"
    registry = ProjectRegistry(path)
    registry.add("alpha", first_root)
    before = path.read_bytes()

    def fail_replace(source: Any, destination: Any, **kwargs: Any) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(paths_module.os, "replace", fail_replace)
    with pytest.raises(AgentError) as caught:
        registry.add("beta", second_root)

    assert caught.value.code == "registry_io_error"
    assert isinstance(caught.value.__cause__, OSError)
    assert path.read_bytes() == before
    assert not list(path.parent.glob(".registry.json.*.tmp"))


def test_registry_path_must_not_be_a_directory(tmp_path: Path) -> None:
    with pytest.raises(AgentError) as caught:
        ProjectRegistry(tmp_path)

    assert caught.value.code == "invalid_registry_path"


def test_threaded_adds_do_not_lose_updates(tmp_path: Path) -> None:
    roots = [make_root(tmp_path, f"project_{index}") for index in range(8)]
    path = tmp_path / "registry.json"
    barrier = Barrier(len(roots))

    def add(index: int) -> dict[str, Any]:
        barrier.wait(timeout=10)
        return ProjectRegistry(path).add(f"project_{index}", roots[index])

    with ThreadPoolExecutor(max_workers=len(roots)) as executor:
        records = list(executor.map(add, range(len(roots))))

    assert {record["project_id"] for record in records} == {f"project_{index}" for index in range(8)}
    assert len(ProjectRegistry(path).list()["projects"]) == 8


def test_threaded_duplicate_root_has_exactly_one_winner(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    path = tmp_path / "registry.json"
    barrier = Barrier(8)

    def add(index: int) -> str | None:
        barrier.wait(timeout=10)
        try:
            ProjectRegistry(path).add(f"project_{index}", root)
        except AgentError as exc:
            return exc.code
        return None

    with ThreadPoolExecutor(max_workers=8) as executor:
        outcomes = list(executor.map(add, range(8)))

    assert outcomes.count(None) == 1
    assert outcomes.count("duplicate_project_root") == 7
    assert len(ProjectRegistry(path).list()["projects"]) == 1


def test_process_adds_do_not_lose_updates(tmp_path: Path) -> None:
    roots = [make_root(tmp_path, f"project_{index}") for index in range(4)]
    path = tmp_path / "registry.json"
    context = multiprocessing.get_context("spawn")

    with ProcessPoolExecutor(max_workers=4, mp_context=context) as executor:
        futures = [
            executor.submit(add_in_process, str(path), f"project_{index}", str(roots[index])) for index in range(4)
        ]
        records = [future.result(timeout=30) for future in futures]

    assert {record["project_id"] for record in records} == {f"project_{index}" for index in range(4)}
    assert len(ProjectRegistry(path).list()["projects"]) == 4


def test_parent_directory_replaced_with_symlink_is_rejected(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    state = tmp_path / "state"
    state.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    registry = ProjectRegistry(state / "registry.json")
    try:
        state.rmdir()
        state.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is not permitted on this host")

    with pytest.raises(AgentError) as caught:
        registry.add("alpha", root)

    assert caught.value.code == "path_escape"
    assert list(outside.iterdir()) == []


def test_read_rejects_parent_rebound_after_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    outside_root = make_root(tmp_path, "outside-root")
    state = tmp_path / "state"
    state.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    payload = {
        "format": REGISTRY_FORMAT,
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "projects": [{"project_id": "outside", "root": outside_root.resolve().as_posix(), "name": "Outside"}],
    }
    outside_registry = outside / "registry.json"
    outside_bytes = dumps_canonical(payload).encode("utf-8")
    outside_registry.write_bytes(outside_bytes)
    registry = ProjectRegistry(state / "registry.json")
    original_validate = registry_module._validate_registry_parent
    rebound = False

    def validate_then_rebind(path: Path) -> Any:
        nonlocal rebound
        result = original_validate(path)
        if not rebound:
            state.rename(tmp_path / "original-state")
            state.symlink_to(outside, target_is_directory=True)
            rebound = True
        return result

    monkeypatch.setattr(registry_module, "_validate_registry_parent", validate_then_rebind)

    with pytest.raises(AgentError) as caught:
        registry.list()

    assert caught.value.code == "path_escape"
    assert rebound
    assert outside_registry.read_bytes() == outside_bytes


def test_write_rejects_parent_rebound_after_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = make_root(tmp_path)
    state = tmp_path / "state"
    state.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_registry = outside / "registry.json"
    outside_bytes = dumps_canonical(
        {"format": REGISTRY_FORMAT, "schema_version": REGISTRY_SCHEMA_VERSION, "projects": []}
    ).encode("utf-8")
    outside_registry.write_bytes(outside_bytes)
    registry = ProjectRegistry(state / "registry.json")
    original_atomic_write = registry_module._atomic_write_registry
    rebound = False

    @contextmanager
    def no_lock(self: ProjectRegistry) -> Iterator[None]:
        yield

    monkeypatch.setattr(ProjectRegistry, "_exclusive_lock", no_lock)

    def atomic_write_then_rebind(path: Path, text: str, **kwargs: Any) -> None:
        nonlocal rebound
        if not rebound:
            state.rename(tmp_path / "original-state")
            state.symlink_to(outside, target_is_directory=True)
            rebound = True
        original_atomic_write(path, text, **kwargs)

    monkeypatch.setattr(registry_module, "_atomic_write_registry", atomic_write_then_rebind)

    with pytest.raises(AgentError) as caught:
        registry.add("alpha", root)

    assert caught.value.code == "path_escape"
    assert rebound
    assert outside_registry.read_bytes() == outside_bytes


def test_write_rejects_real_directory_rebound_after_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = make_root(tmp_path)
    state = tmp_path / "state"
    state.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_registry = outside / "registry.json"
    outside_bytes = dumps_canonical(
        {"format": REGISTRY_FORMAT, "schema_version": REGISTRY_SCHEMA_VERSION, "projects": []}
    ).encode("utf-8")
    outside_registry.write_bytes(outside_bytes)
    registry = ProjectRegistry(state / "registry.json")
    payload = {
        "format": REGISTRY_FORMAT,
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "projects": [{"project_id": "alpha", "root": root.resolve().as_posix(), "name": "alpha"}],
    }
    original_validate = registry_module._validate_registry_parent
    rebound = False

    def validate_then_rebind(path: Path) -> Any:
        nonlocal rebound
        result = original_validate(path)
        if not rebound:
            state.rename(tmp_path / "original-state")
            outside.rename(state)
            rebound = True
        return result

    monkeypatch.setattr(registry_module, "_validate_registry_parent", validate_then_rebind)

    with pytest.raises(AgentError) as caught:
        registry._write(payload)

    assert caught.value.code == "path_escape"
    assert rebound
    assert (state / "registry.json").read_bytes() == outside_bytes
    assert not (tmp_path / "original-state" / "registry.json").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows reparse-point file handles only occur on Windows")
def test_windows_read_rejects_file_rebound_to_symlink_after_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside_root = make_root(tmp_path, "outside-root")
    state = tmp_path / "state"
    state.mkdir()
    path = state / "registry.json"
    path.write_text(
        dumps_canonical({"format": REGISTRY_FORMAT, "schema_version": REGISTRY_SCHEMA_VERSION, "projects": []}),
        encoding="utf-8",
    )
    outside_file = tmp_path / "outside.json"
    outside_bytes = dumps_canonical(
        {
            "format": REGISTRY_FORMAT,
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "projects": [{"project_id": "outside", "root": outside_root.resolve().as_posix(), "name": "Outside"}],
        }
    ).encode("utf-8")
    outside_file.write_bytes(outside_bytes)
    registry = ProjectRegistry(path)
    original_reject = registry_module._reject_reparse_point
    rebound = False

    def reject_then_rebind(candidate: Path, message: str, **kwargs: Any) -> None:
        nonlocal rebound
        original_reject(candidate, message, **kwargs)
        if candidate == registry.path and not rebound:
            candidate.unlink()
            candidate.symlink_to(outside_file)
            rebound = True

    monkeypatch.setattr(registry_module, "_reject_reparse_point", reject_then_rebind)

    with pytest.raises(AgentError) as caught:
        registry.list()

    assert caught.value.code == "path_escape"
    assert rebound
    assert outside_file.read_bytes() == outside_bytes


@pytest.mark.skipif(os.name != "nt", reason="Windows reparse-point file handles only occur on Windows")
def test_windows_read_retries_identity_change_between_open_and_lstat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_root(tmp_path)
    path = tmp_path / "registry.json"
    payload = {
        "format": REGISTRY_FORMAT,
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "projects": [{"project_id": "new", "root": root.resolve().as_posix(), "name": "New"}],
    }
    path.write_text(dumps_canonical(payload), encoding="utf-8")
    registry = ProjectRegistry(path)
    original_identity = registry_module._identity
    original_read = registry_module._read_windows_registry_file
    in_helper = False
    identity_changed = False

    def tracking_read(candidate: Path) -> str:
        nonlocal in_helper
        in_helper = True
        try:
            return original_read(candidate)
        finally:
            in_helper = False

    def identity_with_change(file_stat: os.stat_result) -> tuple[int, int]:
        nonlocal identity_changed
        identity = original_identity(file_stat)
        if in_helper and not identity_changed:
            identity_changed = True
            return identity[0], identity[1] + 1
        return identity

    monkeypatch.setattr(registry_module, "_read_windows_registry_file", tracking_read)
    monkeypatch.setattr(registry_module, "_identity", identity_with_change)

    assert registry.list() == {"projects": payload["projects"]}
    assert identity_changed


def _patch_windows_information_with_foreign_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    import ctypes

    class FileTime(ctypes.Structure):
        _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]

    class FileInformation(ctypes.Structure):
        _fields_ = [
            ("dwFileAttributes", ctypes.c_uint32),
            ("ftCreationTime", FileTime),
            ("ftLastAccessTime", FileTime),
            ("ftLastWriteTime", FileTime),
            ("dwVolumeSerialNumber", ctypes.c_uint32),
            ("nFileSizeHigh", ctypes.c_uint32),
            ("nFileSizeLow", ctypes.c_uint32),
            ("nNumberOfLinks", ctypes.c_uint32),
            ("nFileIndexHigh", ctypes.c_uint32),
            ("nFileIndexLow", ctypes.c_uint32),
        ]

    real_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    real_get_information = real_kernel32.GetFileInformationByHandle
    real_get_information.argtypes = [ctypes.c_void_p, ctypes.POINTER(FileInformation)]
    real_get_information.restype = ctypes.c_int

    def get_information_with_foreign_identity(handle: int, information_pointer: int) -> int:
        pointer = ctypes.cast(information_pointer, ctypes.POINTER(FileInformation))
        result = real_get_information(handle, pointer)
        if result:
            pointer.contents.dwVolumeSerialNumber ^= 0xFFFFFFFF
        return result

    proxy_kernel32 = SimpleNamespace(
        CreateFileW=real_kernel32.CreateFileW,
        GetFileInformationByHandle=get_information_with_foreign_identity,
        CloseHandle=real_kernel32.CloseHandle,
    )
    monkeypatch.setattr(ctypes, "WinDLL", lambda *args, **kwargs: proxy_kernel32)


@pytest.mark.skipif(os.name != "nt", reason="Windows byte-range locks only occur on Windows")
def test_windows_lock_waits_for_existing_byte_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import msvcrt

    root = make_root(tmp_path)
    registry = ProjectRegistry(tmp_path / "registry.json")
    holder = registry_module._open_windows_lock_file(registry._lock_path())
    lock_attempted = Event()
    allow_lock = Event()
    errors: list[BaseException] = []
    real_locking = msvcrt.locking

    def controlled_locking(descriptor: int, mode: int, size: int) -> None:
        if mode == msvcrt.LK_LOCK:
            lock_attempted.set()
            if not allow_lock.wait(timeout=5):
                raise TimeoutError("test did not release the registry lock")
        real_locking(descriptor, mode, size)

    def add_project() -> None:
        try:
            registry.add("alpha", root)
        except BaseException as exc:
            errors.append(exc)

    worker = Thread(target=add_project)
    locked = False
    try:
        msvcrt.locking(holder, msvcrt.LK_LOCK, 1)
        locked = True
        monkeypatch.setattr(msvcrt, "locking", controlled_locking)
        worker.start()
        assert lock_attempted.wait(timeout=1)
        msvcrt.locking(holder, msvcrt.LK_UNLCK, 1)
        locked = False
        allow_lock.set()
        worker.join(timeout=10)

        assert not worker.is_alive()
        assert errors == []
        assert [item["project_id"] for item in registry.list()["projects"]] == ["alpha"]
    finally:
        if locked:
            msvcrt.locking(holder, msvcrt.LK_UNLCK, 1)
        allow_lock.set()
        os.close(holder)
        if worker.ident is not None:
            worker.join(timeout=10)


@pytest.mark.skipif(os.name != "nt", reason="Windows lock handles only occur on Windows")
def test_windows_lock_uses_python_identity_for_opened_handle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock_path = tmp_path / ".registry.json.lock"
    lock_path.write_bytes(b"")
    _patch_windows_information_with_foreign_identity(monkeypatch)

    descriptor = registry_module._open_windows_lock_file(lock_path)
    try:
        assert os.fstat(descriptor).st_size == 0
    finally:
        os.close(descriptor)


@pytest.mark.skipif(os.name != "nt", reason="Windows registry reads only occur on Windows")
def test_windows_read_uses_python_identity_for_opened_handle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    registry_path = tmp_path / "registry.json"
    registry_path.write_text('{"ok": true}', encoding="utf-8")
    _patch_windows_information_with_foreign_identity(monkeypatch)

    assert registry_module._read_windows_registry_file(registry_path) == '{"ok": true}'


def test_windows_lock_symlink_is_rejected_without_touching_target(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    state = tmp_path / "state"
    state.mkdir()
    target = tmp_path / "outside-target"
    target.write_bytes(b"")
    registry = ProjectRegistry(state / "registry.json")
    digest = hashlib.sha256(paths_module.normalized_path_key(registry.path).encode("utf-8")).hexdigest()
    try:
        for lock_path in (state / ".registry.json.lock", state / f".paleoast-registry-{digest}.lock"):
            lock_path.symlink_to(target)
    except OSError:
        pytest.skip("symlink creation is not permitted on this host")

    with pytest.raises(AgentError) as caught:
        registry.add("alpha", root)

    assert caught.value.code == "path_escape"
    assert target.read_bytes() == b""
    assert not registry.path.exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows reparse-point lock handles only occur on Windows")
def test_windows_lock_symlink_race_does_not_create_external_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_root(tmp_path)
    state = tmp_path / "state"
    state.mkdir()
    outside_target = tmp_path / "outside-target"
    registry = ProjectRegistry(state / "registry.json")
    lock_path = registry._lock_path()
    original_reject = registry_module._reject_reparse_point
    rebound = False

    def reject_then_rebind(candidate: Path, message: str, **kwargs: Any) -> None:
        nonlocal rebound
        original_reject(candidate, message, **kwargs)
        if candidate == lock_path and not rebound:
            try:
                candidate.symlink_to(outside_target)
            except OSError:
                pytest.skip("symlink creation is not permitted on this host")
            rebound = True

    monkeypatch.setattr(registry_module, "_reject_reparse_point", reject_then_rebind)

    with pytest.raises(AgentError) as caught:
        registry.add("alpha", root)

    assert caught.value.code == "path_escape"
    assert rebound
    assert not outside_target.exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows sharing violations only occur on Windows")
@pytest.mark.parametrize("operation", ["list", "resolve"])
def test_add_retries_replace_while_registry_is_being_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    first_root = make_root(tmp_path, "first")
    second_root = make_root(tmp_path, "second")
    registry = ProjectRegistry(tmp_path / "registry.json")
    registry.add("alpha", first_root)
    original_read = registry_module._read_registry_text
    original_replace = paths_module.os.replace
    read_started = Event()
    release_read = Event()
    replace_attempted = Event()
    read_blocked = False

    def blocking_read(path: Path, parent_descriptor: int | None, *args: Any, **kwargs: Any) -> str:
        nonlocal read_blocked
        if path != registry.path or read_blocked:
            return original_read(path, parent_descriptor, *args, **kwargs)
        read_blocked = True
        with path.open("r", encoding="utf-8") as handle:
            text = handle.read()
            read_started.set()
            if not release_read.wait(timeout=5):
                raise TimeoutError("timed out waiting to release registry read")
            return text

    def observed_replace(source: Any, destination: Any) -> None:
        replace_attempted.set()
        if not release_read.is_set():
            raise PermissionError(13, "registry is open for reading", str(destination), 32)
        original_replace(source, destination)

    monkeypatch.setattr(registry_module, "_read_registry_text", blocking_read)
    monkeypatch.setattr(paths_module.os, "replace", observed_replace)

    with ThreadPoolExecutor(max_workers=2) as executor:
        if operation == "list":
            read_future = executor.submit(registry.list)
        else:
            read_future = executor.submit(registry.resolve, "alpha")
        assert read_started.wait(timeout=5)
        add_future = executor.submit(registry.add, "beta", second_root)
        assert replace_attempted.wait(timeout=5)
        release_read.set()
        read_future.result(timeout=5)
        assert add_future.result(timeout=5)["project_id"] == "beta"

    assert {item["project_id"] for item in registry.list()["projects"]} == {"alpha", "beta"}


def test_add_rejects_surrogate_name_as_typed_error(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    path = tmp_path / "registry.json"
    registry = ProjectRegistry(path)

    with pytest.raises(AgentError) as caught:
        registry.add("alpha", root, name="\ud800")

    assert caught.value.code == "invalid_project_name"
    assert not path.exists()


def test_long_registry_filename_uses_bounded_lock_name(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    path = tmp_path / ("a" * 245 + ".json")
    registry = ProjectRegistry(path)

    record = registry.add("alpha", root)

    assert record["project_id"] == "alpha"
    assert registry.resolve("alpha") == root.resolve()
    locks = list(tmp_path.glob(".*.lock"))
    assert len(locks) == 1
    assert len(locks[0].name) <= 255
