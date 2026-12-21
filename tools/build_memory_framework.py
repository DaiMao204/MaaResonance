"""Build the Windows x64 MaaFramework library and bind both runtimes to its source.

This file is also shipped next to the source archive. Rebuilding outside the
project uses the same code and never writes to an SDK or installation by default.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile

VERSION = "v5.12.1"
REVISION = "e6aa89259ff6907197becebdeb8efc0074f13dfc"
UTILS = "0c2556cfcff85eab8c2fa4529d71e37c310a3b78"
# SHA-256 of the ordered (file path, content digest) pairs from the two Git
# archives. ZIP timestamps, compression levels and checkout CRLF settings vary.
SOURCES_SHA = "05997908f6f8e60878a0c83f94fa7c0f909adbb88362d16416b4743dea6375fb"
MAADEPS_VERSION = "v2.12.2"
MAADEPS = {
    "devel": "38f0fa67e51b9528f564903055a448da6f2fac0ab843c9defd776a3b372166ee",
    "runtime": "3798dbe426054468f2dc6cfbd7513f7983d75275f7a692cdc15e71d3c10074b9",
}
ARCHIVE = "MaaFramework-source.zip"
PATCH = "5.12.1-memory.patch"
MARKER = b"MaaResonanceMemoryV1"
SDK = Path("deps/bin/MaaFramework.dll")
WHEEL = Path("install/python/Lib/site-packages/maa/bin/MaaFramework.dll")
HOST = Path("install/maafw/MaaFramework.dll")
NOTICES = Path("install/maafw-source")
BUNDLE = Path("deps/memory-framework")


def sha(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def tree_hash(files: dict[str, bytes]) -> str:
    entries = sorted((name, hashlib.sha256(data).hexdigest()) for name, data in files.items())
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def source_archive(checkout: Path, archive: Path) -> None:
    """Export pinned Git objects only. No build outputs, local edits or .git data."""
    files = {}
    for prefix, revision in (("", REVISION), ("source/MaaUtils/", UTILS)):
        repo = (checkout / prefix).resolve()
        git = ["git", "-c", "core.autocrlf=false", "-c", f"safe.directory={repo.as_posix()}", "-C", str(repo)]
        if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != revision:
            raise ValueError(f"Expected {revision} in {repo}")
        raw = subprocess.check_output([*git, "archive", "--format=tar", revision])
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as exported:
            for item in exported:
                if item.isfile():
                    files[prefix + item.name] = exported.extractfile(item).read()
    if tree_hash(files) != SOURCES_SHA:
        raise ValueError("MaaFramework or MaaUtils source tree does not match the pinned revision")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as output:
        for name, data in sorted(files.items()):
            output.writestr(name, data)


def read_source(archive: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(archive) as source:
        files = {entry.filename: source.read(entry) for entry in source.infolist()}
        if len(files) != len(source.infolist()) or tree_hash(files) != SOURCES_SHA:
            raise ValueError("MaaFramework source archive mismatch")
        return files


def prepare_source(archive: Path, patch: Path, destination: Path) -> None:
    # Verify the entire list (including every path) before extracting anything.
    sources = read_source(archive)
    destination.mkdir()
    for name, data in sources.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    # Running git apply in an untracked subdirectory of another repository can
    # silently skip every hunk. Keep Git outside the enclosing project.
    env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(destination.resolve().parent)}
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        env.pop(key, None)
    for flags in (["--check"], [], ["--reverse", "--check"]):
        subprocess.run(
            ["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "apply", *flags, str(patch.resolve())],
            cwd=destination, env=env, check=True,
        )


def prepare_deps(source: Path, downloads: Path, download: bool) -> None:
    dest = source / "source/MaaUtils/MaaDeps"
    for component, digest in MAADEPS.items():
        name = f"MaaDeps-x64-windows-{component}.tar.xz"
        path = downloads / name
        if not path.exists() and download:
            downloads.mkdir(parents=True, exist_ok=True)
            url = f"https://github.com/MaaXYZ/MaaDeps/releases/download/{MAADEPS_VERSION}/{name}"
            with urllib.request.urlopen(url, timeout=300) as response, path.open("xb") as output:
                shutil.copyfileobj(response, output)
        if sha(path) != digest:
            raise ValueError(f"SHA-256 mismatch: {path}")
        with tarfile.open(path, mode="r:xz") as archive:
            archive.extractall(dest, filter="data")


def compile_dll(source: Path, build: Path) -> Path:
    disabled = [
        "WITH_MAA_AGENT", "WITH_ADB_CONTROLLER", "WITH_WIN32_CONTROLLER",
        "WITH_GAMEPAD_CONTROLLER", "WITH_CUSTOM_CONTROLLER", "WITH_REPLAY_CONTROLLER",
        "WITH_RECORD_CONTROLLER", "BUILD_PICLI",
    ]
    subprocess.run([
        "cmake", "-G", "Ninja", "-S", source, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
        "-DMAADEPS_TRIPLET=maa-x64-windows", f"-DMAA_HASH_VERSION={VERSION}",
        *(f"-D{name}=OFF" for name in disabled),
    ], check=True)
    subprocess.run(["cmake", "--build", build, "--target", "MaaFramework", "--parallel", "4"], check=True)
    dll = build / "bin/MaaFramework.dll"
    require_marker(dll)
    return dll


def require_marker(dll: Path) -> None:
    if MARKER not in dll.read_bytes():
        raise ValueError(f"Missing {MARKER.decode()} in {dll}")


def notice_files(root: Path) -> dict[str, Path]:
    return {
        "build_memory_framework.py": root / "tools/build_memory_framework.py",
        **{name: root / "tools/maafw" / name for name in (PATCH, "README.md", "GPL-3.0.txt")},
    }


def manifest(root: Path, dll: Path, archive: Path) -> dict:
    return {
        "version": VERSION, "MaaFramework": REVISION, "MaaUtils": UTILS,
        "MaaDeps": MAADEPS_VERSION, "dll_sha256": sha(dll),
        "sources": {ARCHIVE: sha(archive), **{k: sha(v) for k, v in notice_files(root).items()}},
    }


def stage(root: Path, archive: Path, dll: Path) -> None:
    """Prepare the build SDK and the embedded wheel after pip has finished."""
    require_marker(dll)
    read_source(archive)
    receipt = manifest(root, dll, archive)
    for target in (root / SDK, root / WHEEL):
        if not target.is_file():
            raise FileNotFoundError(f"Install the v5.12.1 SDK and embedded Python first: {target}")
    bundle = root / BUNDLE
    bundle.mkdir(exist_ok=True)
    shutil.copyfile(archive, bundle / ARCHIVE)
    for target in (root / SDK, root / WHEEL):
        if target.resolve() != dll.resolve():
            shutil.copyfile(dll, target)
    (bundle / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n", "utf-8")
    verify(root)


def verify(root: Path, *, installed: bool = False) -> None:
    bundle = root / BUNDLE
    if not (bundle / "manifest.json").is_file():
        raise FileNotFoundError("Run tools/build_memory_framework.py with --deploy before installing MXU")
    receipt = json.loads((bundle / "manifest.json").read_text("utf-8"))
    require_marker(root / SDK)
    if receipt != manifest(root, root / SDK, bundle / ARCHIVE):
        raise ValueError("MaaFramework build inputs or SDK changed. Rebuild the DLL before packaging.")
    for name in (WHEEL, HOST) if installed else (WHEEL,):
        if sha(root / name) != receipt["dll_sha256"]:
            raise ValueError(f"Unexpected MaaFramework.dll in {name}")
    if installed:
        if set((root / "install").rglob("MaaFramework.dll")) != {root / WHEEL, root / HOST}:
            raise ValueError("Unexpected additional MaaFramework.dll in install")
        notices = root / NOTICES
        for name, digest in receipt["sources"].items():
            if sha(notices / name) != digest:
                raise ValueError(f"MaaFramework source or notice mismatch: {name}")
        if sha(notices / "manifest.json") != sha(bundle / "manifest.json"):
            raise ValueError("Packaged MaaFramework manifest mismatch")
        if (notices / "LGPL-3.0.md").read_bytes() != read_source(notices / ARCHIVE)["LICENSE.md"]:
            raise ValueError("MaaFramework license mismatch")


def install_notices(root: Path) -> None:
    verify(root)
    dest = root / NOTICES
    dest.mkdir(exist_ok=True)
    for name, path in notice_files(root).items():
        shutil.copyfile(path, dest / name)
    for name in (ARCHIVE, "manifest.json"):
        shutil.copyfile(root / BUNDLE / name, dest / name)
    (dest / "LGPL-3.0.md").write_bytes(read_source(dest / ARCHIVE)["LICENSE.md"])
    verify(root, installed=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="New temporary build directory")
    parser.add_argument("--source", type=Path, help="Git checkout including source/MaaUtils")
    parser.add_argument("--downloads", type=Path, help="Directory containing pinned MaaDeps tarballs")
    parser.add_argument("--download", action="store_true", help="Allow fetching missing MaaDeps tarballs")
    parser.add_argument("--deploy", action="store_true", help="Replace project SDK and wheel after compiling")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    work = args.work.resolve()
    work.mkdir(parents=True)
    if args.source:
        archive = work / ARCHIVE
        source_archive(args.source, archive)
    else:
        archive = here / ARCHIVE
    patch = (here / "maafw" if (here / "maafw").is_dir() else here) / PATCH
    source = work / "src"
    prepare_source(archive, patch, source)
    prepare_deps(source, args.downloads or work / "downloads", args.download)
    dll = compile_dll(source, work / "build")
    if args.deploy:
        if here.name != "tools":
            parser.error("--deploy is only for project builds")
        stage(here.parent, archive, dll)
    print(f"Built {dll} SHA-256 {sha(dll)}")


if __name__ == "__main__":
    main()
