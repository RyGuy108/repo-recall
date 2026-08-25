#!/usr/bin/env python3
"""Fetch and verify RepoRecall's pinned ONNX Runtime C/C++ release."""

from __future__ import annotations

import argparse
import hashlib
import platform
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path


VERSION = "1.29.0"


@dataclass(frozen=True)
class Release:
    archive: str
    sha256: str


RELEASES = {
    ("Darwin", "arm64"): Release(
        f"onnxruntime-osx-arm64-{VERSION}.tgz",
        "d0706fc34f315d8c88639d0a8c81f2e09e815f282cabed3493c06a054352cf92",
    ),
    ("Linux", "aarch64"): Release(
        f"onnxruntime-linux-aarch64-{VERSION}.tgz",
        "e1799098ebc054b370f6176a450f158720f297818c613e5dc99b92e2ec82346f",
    ),
    ("Linux", "x86_64"): Release(
        f"onnxruntime-linux-x64-{VERSION}.tgz",
        "c3fddc4f139a045b0c4902c57410f0694f1c2fdf9b6939fbe38b1aeae7cd14ba",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".deps") / f"onnxruntime-{VERSION}")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_extract(archive: Path, destination: Path) -> Path:
    with tarfile.open(archive, "r:gz") as package:
        members = package.getmembers()
        roots = {Path(member.name).parts[0] for member in members if Path(member.name).parts}
        if len(roots) != 1:
            raise RuntimeError("ONNX Runtime archive must contain one top-level directory")
        destination_root = destination.resolve()
        for member in members:
            target = (destination / member.name).resolve()
            if destination_root not in target.parents and target != destination_root:
                raise RuntimeError("ONNX Runtime archive contains an unsafe path")
        package.extractall(destination)
        return destination / next(iter(roots))


def download(url: str, destination: Path) -> None:
    curl = shutil.which("curl")
    if curl is not None:
        subprocess.run(
            [curl, "--fail", "--location", "--proto", "=https", "--tlsv1.2", "--output", str(destination), url],
            check=True,
        )
        return
    urllib.request.urlretrieve(url, destination)


def main() -> int:
    args = parse_args()
    key = (platform.system(), platform.machine())
    release = RELEASES.get(key)
    if release is None:
        supported = ", ".join(f"{system}/{machine}" for system, machine in RELEASES)
        raise SystemExit(f"unsupported platform {key[0]}/{key[1]}; supported: {supported}")
    if args.output.exists() and not args.force:
        header = args.output / "include" / "onnxruntime_cxx_api.h"
        library = args.output / "lib"
        if header.is_file() and library.is_dir():
            print(args.output.resolve())
            return 0
        raise SystemExit(f"incomplete dependency directory exists: {args.output}")

    url = (
        f"https://github.com/microsoft/onnxruntime/releases/download/v{VERSION}/"
        f"{release.archive}"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="reporecall-onnxruntime-") as temporary:
        temporary_path = Path(temporary)
        archive = temporary_path / release.archive
        download(url, archive)
        actual = sha256(archive)
        if actual != release.sha256:
            raise SystemExit(
                f"ONNX Runtime archive digest mismatch: expected {release.sha256}, got {actual}"
            )
        extracted = safe_extract(archive, temporary_path / "extract")
        staged = temporary_path / args.output.name
        shutil.move(extracted, staged)
        if args.output.exists():
            shutil.rmtree(args.output)
        shutil.move(staged, args.output)
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
