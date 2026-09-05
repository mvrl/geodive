"""Test root-qualified paths across symbolic links and lexical normalization."""

from pathlib import Path

import pytest

from geodive.io import portable_path, resolve_portable_path


@pytest.mark.parametrize("name", ["data", "checkpoint", "results"])
@pytest.mark.parametrize("kind", ["file", "directory"])
def test_resolve_portable_path_accepts_linked_entries(tmp_path: Path, name: str, kind: str) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    if kind == "file":
        outside.write_text("artifact", encoding="utf-8")
    else:
        outside.mkdir()
    link = root / "linked"
    link.symlink_to(outside, target_is_directory=kind == "directory")

    assert resolve_portable_path(f"{name}:linked", {name: root}) == link


@pytest.mark.parametrize("relative", ["../escaped.json", "nested/../../escaped.json", "../results-other/file.json"])
def test_resolve_portable_path_rejects_lexical_escapes(tmp_path: Path, relative: str) -> None:
    with pytest.raises(ValueError) as exc_info:
        resolve_portable_path(f"results:{relative}", {"results": tmp_path / "results"})
    assert str(exc_info.value) == f"path: expected location under results root, got {relative!r}"


def test_resolve_portable_path_rejects_absolute_relative(tmp_path: Path) -> None:
    root = tmp_path / "results"
    absolute = str(root / "artifact.json")
    with pytest.raises(ValueError) as exc_info:
        resolve_portable_path(f"results:{absolute}", {"results": root})
    assert str(exc_info.value) == f"path: expected relative results path, got {absolute!r}"


@pytest.mark.parametrize("root", [Path("."), Path("results"), Path("unused/../results")])
def test_resolve_portable_path_normalizes_relative_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, root: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    path_roots = {"results": root}
    for relative in (".", "nested/..", "nested/../artifact.json"):
        assert resolve_portable_path(f"results:{relative}", path_roots) == root / relative
    with pytest.raises(ValueError) as exc_info:
        resolve_portable_path("results:../escaped.json", path_roots)
    assert str(exc_info.value) == "path: expected location under results root, got '../escaped.json'"


def test_portable_path_encodes_file_below_linked_directory(tmp_path: Path) -> None:
    root = tmp_path / "results"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "artifact.json").write_text("{}", encoding="utf-8")
    (root / "linked").symlink_to(outside, target_is_directory=True)
    path_roots = {"data": tmp_path, "results": root}

    encoded = portable_path(root / "linked/artifact.json", path_roots)
    assert encoded == "results:linked/artifact.json"
    assert resolve_portable_path(encoded, path_roots) == root / "linked/artifact.json"


@pytest.mark.parametrize("source_form", ["linked", "resolved", "relative"])
def test_portable_path_round_trips_linked_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source_form: str
) -> None:
    monkeypatch.chdir(tmp_path)
    storage = tmp_path / "storage"
    storage.mkdir()
    (storage / "artifact.json").write_text("{}", encoding="utf-8")
    root = tmp_path / "results"
    root.symlink_to(storage, target_is_directory=True)
    source = {
        "linked": root / "nested/../artifact.json",
        "resolved": storage / "artifact.json",
        "relative": Path("results/artifact.json"),
    }[source_form]
    path_roots = {"results": Path("results")}

    encoded = portable_path(source, path_roots)
    assert encoded == "results:artifact.json"
    assert resolve_portable_path(encoded, path_roots) == path_roots["results"] / "artifact.json"
    assert resolve_portable_path(encoded, path_roots).read_text(encoding="utf-8") == "{}"


def test_portable_path_preserves_link_below_resolved_root(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    storage.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "artifact.json").write_text("{}", encoding="utf-8")
    (storage / "linked").symlink_to(outside, target_is_directory=True)
    root = tmp_path / "results"
    root.symlink_to(storage, target_is_directory=True)

    assert portable_path(storage / "linked/artifact.json", {"results": root}) == "results:linked/artifact.json"


@pytest.mark.parametrize("linked_root", [False, True])
def test_portable_path_accepts_resolved_source(tmp_path: Path, linked_root: bool) -> None:
    storage = tmp_path / "storage"
    storage.mkdir()
    artifact = storage / "artifact.json"
    artifact.write_text("{}", encoding="utf-8")
    source = tmp_path / "source.json"
    source.symlink_to(artifact)
    root = tmp_path / "results" if linked_root else storage
    if linked_root:
        root.symlink_to(storage, target_is_directory=True)

    assert portable_path(source, {"results": root}) == "results:artifact.json"


def test_portable_path_rejects_path_outside_roots(tmp_path: Path) -> None:
    source = tmp_path / "results-other/artifact.json"
    with pytest.raises(ValueError) as exc_info:
        portable_path(source, {"results": tmp_path / "results"})
    assert str(exc_info.value) == f"path: expected location under a declared root, got {source.resolve()}"
