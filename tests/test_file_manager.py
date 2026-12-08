"""Unit tests for filename/path safety helpers."""
from __future__ import annotations

from utils.file_manager import build_storage_name, get_extension, human_readable_size, safe_join


def test_get_extension_lowercases_and_strips_dot():
    assert get_extension("Photo.PNG") == "png"
    assert get_extension("no-extension") == ""


def test_build_storage_name_is_unique_and_keeps_extension():
    name1, ext1 = build_storage_name("photo.jpg")
    name2, ext2 = build_storage_name("photo.jpg")
    assert ext1 == ext2 == "jpg"
    assert name1 != name2
    assert name1.endswith(".jpg")


def test_safe_join_blocks_path_traversal(tmp_path):
    # werkzeug's secure_filename() strips path separators/traversal sequences
    # before the containment check even runs, so this resolves to a flat,
    # safe filename inside tmp_path rather than raising — verify it never
    # escapes the base directory either way.
    result = safe_join(tmp_path, "../../etc/passwd")
    assert result.parent == tmp_path.resolve()
    assert ".." not in result.parts


def test_safe_join_allows_normal_filename(tmp_path):
    result = safe_join(tmp_path, "photo.png")
    assert result.parent == tmp_path.resolve()


def test_human_readable_size_formats_units():
    assert human_readable_size(500) == "500 B"
    assert human_readable_size(2048) == "2.0 KB"
    assert human_readable_size(5 * 1024 * 1024) == "5.0 MB"
