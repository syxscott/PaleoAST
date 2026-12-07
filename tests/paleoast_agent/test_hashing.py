import hashlib
import json

from paleoast_agent.hashing import hash_file, hash_tree, sha256_bytes


def test_sha256_bytes_hashes_binary_data():
    data = b"\x00\xffpaleoast"
    assert sha256_bytes(data) == hashlib.sha256(data).hexdigest()


def test_hash_file_hashes_binary_bytes(tmp_path):
    path = tmp_path / "matrix.bin"
    data = b"\x00\x01\xfe\xff"
    path.write_bytes(data)
    assert hash_file(path) == hashlib.sha256(data).hexdigest()


def test_hash_tree_uses_canonical_sorted_entries(tmp_path):
    (tmp_path / "nested").mkdir()
    (tmp_path / "z.txt").write_bytes(b"z")
    (tmp_path / "a.txt").write_bytes(b"a")
    (tmp_path / "nested" / "b.txt").write_bytes(b"b")
    entries = [
        ["a.txt", sha256_bytes(b"a")],
        ["nested/b.txt", sha256_bytes(b"b")],
        ["z.txt", sha256_bytes(b"z")],
    ]
    canonical = json.dumps(entries, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert hash_tree(tmp_path) == hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def test_hash_tree_exclusions_ignore_named_path_components(tmp_path):
    (tmp_path / "cache").mkdir()
    (tmp_path / "keep.txt").write_bytes(b"keep")
    (tmp_path / "cache" / "ignored.bin").write_bytes(b"ignored")
    entries = [["keep.txt", sha256_bytes(b"keep")]]
    canonical = json.dumps(entries, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    expected = sha256_bytes(canonical.encode("utf-8"))
    assert hash_tree(tmp_path, excludes=("cache",)) == expected
