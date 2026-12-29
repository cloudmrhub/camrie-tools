"""Download Pulseq's textual test sequences into the local playground library."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

API_ROOT = "https://api.github.com/repos/pulseq/pulseq/contents"
RAW_ROOT = "https://raw.githubusercontent.com/pulseq/pulseq"
DEFAULT_REF = "master"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "playground_sequences"
USER_AGENT = "camrie-tools-playground-sequence-downloader"


def _read_url(url: str, accept: str) -> bytes:
    request = Request(url, headers={"Accept": accept, "User-Agent": USER_AGENT})
    with urlopen(request, timeout=30) as response:
        return response.read()


def _test_sequence_entries(ref: str):
    queue = ["tests"]
    visited = set()
    files = []
    ref_path = quote(ref, safe="/")

    while queue:
        directory = queue.pop(0)
        if directory in visited:
            continue
        visited.add(directory)
        url = f"{API_ROOT}/{quote(directory, safe='/')}?ref={quote(ref, safe='')}"
        entries = json.loads(_read_url(url, "application/vnd.github+json"))
        if not isinstance(entries, list):
            raise ValueError(f"GitHub returned an unexpected listing for {directory}")
        for entry in entries:
            path = entry.get("path", "")
            if entry.get("type") == "dir" and (path == "tests" or path.startswith("tests/")):
                queue.append(path)
            elif (entry.get("type") == "file" and path.startswith("tests/")
                  and PurePosixPath(path).suffix.lower() == ".seq"):
                download_url = entry.get("download_url")
                if not isinstance(download_url, str) or not download_url.startswith(f"{RAW_ROOT}/{ref_path}/"):
                    raise ValueError(f"unexpected download URL for {path}")
                files.append(entry)
    return sorted(files, key=lambda entry: entry["path"].casefold())


def _destination_name(remote_path: str) -> str:
    parts = PurePosixPath(remote_path).parts
    if not parts or parts[0] != "tests" or len(parts) < 2:
        raise ValueError(f"unexpected Pulseq test path: {remote_path}")
    name = "__".join(parts[1:])
    if Path(name).name != name or PurePosixPath(name).suffix.lower() != ".seq":
        raise ValueError(f"unsafe Pulseq sequence filename: {remote_path}")
    return name


def _git_blob_sha(content: bytes) -> str:
    header = f"blob {len(content)}\0".encode("ascii")
    return hashlib.sha1(header + content).hexdigest()


def download_test_sequences(output_dir: Path, ref: str = DEFAULT_REF, overwrite: bool = False):
    """Fetch and verify all `.seq` files below Pulseq's tests directory."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    entries = _test_sequence_entries(ref)
    if not entries:
        raise ValueError(f"no .seq test files found at ref {ref!r}")

    names = [_destination_name(entry["path"]) for entry in entries]
    if len(names) != len(set(names)):
        raise ValueError("Pulseq test paths collide after flattening into the playground directory")

    downloaded = []
    skipped = []
    ref_path = quote(ref, safe="/")
    for entry, name in zip(entries, names):
        destination = output_dir / name
        if destination.exists() and not overwrite:
            skipped.append(name)
            continue
        content = _read_url(entry["download_url"], "application/octet-stream")
        if len(content) != entry.get("size"):
            raise ValueError(f"download size mismatch for {entry['path']}")
        if _git_blob_sha(content) != entry.get("sha"):
            raise ValueError(f"GitHub blob checksum mismatch for {entry['path']}")
        text = content.decode("utf-8-sig")
        if "[VERSION]" not in text or "[BLOCKS]" not in text:
            raise ValueError(f"downloaded file is not a textual Pulseq sequence: {entry['path']}")

        temporary = destination.with_name(destination.name + ".tmp")
        try:
            temporary.write_bytes(content)
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()
        downloaded.append(name)
    return downloaded, skipped


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Download Pulseq .seq test fixtures into playground_sequences/."
    )
    parser.add_argument("--ref", default=DEFAULT_REF, help="Pulseq Git ref (default: master)")
    parser.add_argument(
        "--overwrite", action="store_true",
        help="replace existing files with the same downloaded fixture names",
    )
    args = parser.parse_args(argv)
    try:
        downloaded, skipped = download_test_sequences(OUTPUT_DIR, args.ref, args.overwrite)
    except (OSError, ValueError, URLError) as error:
        parser.exit(1, f"error: {error}\n")

    for name in downloaded:
        print(f"Downloaded {name}")
    for name in skipped:
        print(f"Kept existing file {name}")
    print(f"Pulseq test sequences: {len(downloaded)} downloaded, {len(skipped)} kept.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
