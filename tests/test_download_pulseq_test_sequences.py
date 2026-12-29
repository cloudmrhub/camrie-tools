import hashlib
import json
from urllib.parse import unquote, urlsplit

import pytest

from scripts import download_pulseq_test_sequences as downloader


def _sequence_content():
    return b"[VERSION]\nmajor 1\nminor 4\n[BLOCKS]\n"


def _entry(path, content):
    header = f"blob {len(content)}\0".encode("ascii")
    return {
        "type": "file",
        "path": path,
        "size": len(content),
        "sha": hashlib.sha1(header + content).hexdigest(),
        "download_url": f"{downloader.RAW_ROOT}/master/{path}",
    }


def _fake_github(monkeypatch, tamper_sha=False):
    content = _sequence_content()
    root_seq = _entry("tests/root.seq", content)
    expected_seq = _entry("tests/expected_output/seq1.seq", content)
    legacy_seq = _entry("tests/legacy/approved/fid.seq", content)
    if tamper_sha:
        expected_seq["sha"] = "0" * 40
    directories = {
        "tests": [
            {"type": "dir", "path": "tests/expected_output"},
            {"type": "dir", "path": "tests/legacy"},
            root_seq,
            {"type": "file", "path": "tests/ignore.mtrk"},
        ],
        "tests/expected_output": [expected_seq],
        "tests/legacy": [{"type": "dir", "path": "tests/legacy/approved"}],
        "tests/legacy/approved": [legacy_seq],
    }
    downloads = {
        root_seq["download_url"]: content,
        expected_seq["download_url"]: content,
        legacy_seq["download_url"]: content,
    }

    def fake_read_url(url, accept):
        parsed = urlsplit(url)
        if parsed.netloc == "api.github.com":
            directory = unquote(parsed.path.split("/contents/", 1)[1])
            return json.dumps(directories[directory]).encode("utf-8")
        return downloads[url]

    monkeypatch.setattr(downloader, "_read_url", fake_read_url)
    return expected_seq


def test_downloads_recursive_seq_files_and_flattens_source_paths(tmp_path, monkeypatch):
    _fake_github(monkeypatch)

    downloaded, skipped = downloader.download_test_sequences(tmp_path / "sequences")

    assert downloaded == [
        "expected_output__seq1.seq",
        "legacy__approved__fid.seq",
        "root.seq",
    ]
    assert skipped == []
    assert (tmp_path / "sequences" / "expected_output__seq1.seq").read_bytes() == _sequence_content()


def test_existing_files_are_kept_unless_overwrite_is_requested(tmp_path, monkeypatch):
    _fake_github(monkeypatch)
    output_dir = tmp_path / "sequences"
    output_dir.mkdir()
    existing = output_dir / "expected_output__seq1.seq"
    existing.write_text("keep my local file", encoding="utf-8")

    downloaded, skipped = downloader.download_test_sequences(output_dir)

    assert "expected_output__seq1.seq" in skipped
    assert existing.read_text(encoding="utf-8") == "keep my local file"
    assert len(downloaded) == 2


def test_overwrite_replaces_existing_files(tmp_path, monkeypatch):
    _fake_github(monkeypatch)
    output_dir = tmp_path / "sequences"
    output_dir.mkdir()
    existing = output_dir / "expected_output__seq1.seq"
    existing.write_text("stale local file", encoding="utf-8")

    downloaded, skipped = downloader.download_test_sequences(output_dir, overwrite=True)

    assert "expected_output__seq1.seq" in downloaded
    assert skipped == []
    assert existing.read_bytes() == _sequence_content()


def test_bad_blob_checksum_does_not_leave_a_partial_sequence(tmp_path, monkeypatch):
    _fake_github(monkeypatch, tamper_sha=True)
    output_dir = tmp_path / "sequences"

    with pytest.raises(ValueError, match="checksum mismatch"):
        downloader.download_test_sequences(output_dir)

    assert not (output_dir / "expected_output__seq1.seq").exists()
