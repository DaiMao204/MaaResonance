"""Bind offline verification and a staged Windows build to one local source snapshot."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


BUILD = ("agent", "maa_resonance", "assets/resource", "assets/interface.json",
         "assets/branding/project-icon.ico", "assets/branding/project-icon.png",
         "resources", "tools", "LICENSE", "README.md", "requirements.txt")
CHECKS = ("tests", "maatools.config.mts", "package.json", "package-lock.json", "pnpm-lock.yaml",
          "AGENTS.md", "docs/zh_cn/develop/device_regression.md",
          ".github/workflows/check.yml", ".github/workflows/install.yml",
          ".github/workflows/release.yml", ".github/workflows/mirrorchyan_release.yml",
          ".github/workflows/mirrorchyan_release_note.yml", "docs/zh_cn/changelog",
          "deps/tools/custom.action.schema.json", "deps/tools/custom.recognition.schema.json",
          "deps/tools/interface.schema.json", "deps/tools/interface_config.schema.json",
          "deps/tools/interface_import.schema.json", "deps/tools/pipeline.schema.json")
OCR = "assets/resource/base/model/ocr"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(root, extra=()):
    raw = subprocess.check_output(["git", "-c", f"safe.directory={root.as_posix()}", "ls-files", "-z",
                                   "--cached", "--others", "--exclude-standard", "--", *BUILD, *CHECKS], cwd=root)
    paths = {name.decode("utf8") for name in raw.split(b"\0") if name}
    for name in (OCR, *extra):
        p = (root / name).resolve()
        if not p.is_relative_to(root) or not p.exists():
            raise ValueError(f"Invalid input {name}")
        paths.update(f.relative_to(root).as_posix() for f in ([p] if p.is_file() else p.rglob("*"))
                     if f.is_file() and "__pycache__" not in f.parts and f.suffix not in (".pyc", ".pyo"))
    return {name: digest(root / name) for name in sorted(paths) if (root / name).is_file()}


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf8")


def compare(expected, actual):
    changed = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    if changed:
        raise ValueError("Candidate changed, repeat offline checks\n" + "\n".join(changed[:20]))


def freeze(root, out, extra):
    files = inputs(root, extra)
    out.mkdir(parents=True, exist_ok=False)
    for name in files:
        target = out / "snapshot" / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(root / name, target)
    write_json(out / "manifest.json", {"extra": extra, "files": files})
    return verify(root, out)


def verify(root, out):
    manifest = json.loads((out / "manifest.json").read_text("utf8"))
    files = manifest["files"]
    compare(files, inputs(root, manifest["extra"]))
    snapshot = out / "snapshot"
    compare(files, {f.relative_to(snapshot).as_posix(): digest(f) for f in snapshot.rglob("*") if f.is_file()})
    return files


def is_build_input(path):
    return any(path == base or path.startswith(base + "/") for base in BUILD)


def check_stage(files, stage):
    expected = {name: sha for name, sha in files.items() if is_build_input(name)}
    seen = {}
    for name in BUILD:
        p = stage / name
        for f in ([p] if p.is_file() else p.rglob("*")):
            if f.is_file():
                seen[f.relative_to(stage).as_posix()] = digest(f)
    compare(expected, seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "check"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--extra", nargs="*", default=[])
    parser.add_argument("--stage", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.command == "freeze":
        files = freeze(root, args.out, args.extra)
    else:
        files = verify(root, args.out)
    if args.stage:
        check_stage(files, args.stage)
    print(f"{len(files)} files {digest(args.out / 'manifest.json')}")


if __name__ == "__main__":
    main()
