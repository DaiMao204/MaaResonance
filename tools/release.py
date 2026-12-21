"""Build metadata and byte-for-byte promotion of a main Actions artifact. Requires git and gh."""
from __future__ import annotations

import hashlib
from http.client import HTTPSConnection
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from zipfile import ZipFile

STABLE = r"v(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"
PREVIEW = STABLE + r"-(?:alpha|beta|rc|dev|ci)\.[0-9]+"
MAIN = "refs/heads/main"
PREFIX = "MaaResonance-win-x86_64-"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(["git", *args]).decode("utf8")


def output(**fields):
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf8") as f:
        for key, value in fields.items():
            require("\n" not in str(value) and "\r" not in str(value), "Invalid output")
            print(f"{key}={value}", file=f)


def mode(event, ref, candidate):
    if candidate:
        require((event, ref) == ("workflow_dispatch", MAIN), "Candidates require a manual run on main")
        return "candidate"
    if ref.startswith("refs/tags/"):
        require(event == "push" and re.fullmatch(PREVIEW, ref.removeprefix("refs/tags/")),
                "Tag builds are for prereleases only")
        return "preview"
    return "ci"


def check_version(tag, tags):
    require(re.fullmatch(STABLE, tag), "Expected vX.Y.Z")

    def numbers(version):
        return tuple(map(int, version[1:].split(".")))

    for existing in tags:
        if re.fullmatch(STABLE, existing):
            require(numbers(tag) > numbers(existing), f"Already tagged or superseded by {existing}")


def notes(commit, tag):
    source = json.loads(git("show", f"{commit}:assets/interface.json"))
    require(source["version"] == tag, "Version differs from source interface")
    body = git("show", f"{commit}:docs/zh_cn/changelog/{tag}.md")
    require(body.splitlines() and body.splitlines()[0].split()[:2] == ["##", tag]
            and "\n" in body and body.split("\n", 1)[1].strip(), "Missing or mismatched changelog")
    return body


def metadata():
    event, ref, sha = (os.environ[k] for k in ("GITHUB_EVENT_NAME", "GITHUB_REF", "GITHUB_SHA"))
    kind = mode(event, ref, os.getenv("CANDIDATE") == "true")
    tag = json.loads(Path("assets/interface.json").read_text("utf8"))["version"]
    require(re.fullmatch(STABLE, tag) or re.fullmatch(PREVIEW, tag), "Invalid source version")
    artifact = PREFIX.removesuffix("-")
    if kind == "ci":
        tag = f"{tag}-ci.{os.environ['GITHUB_RUN_ID']}.{sha[:8]}"
    else:
        if kind == "preview":
            require(ref == f"refs/tags/{tag}", "Preview tag and version differ")
        else:
            check_version(tag, git("tag", "--list", "v*").splitlines())
        notes(sha, tag)
        artifact = PREFIX + tag
    output(mode=kind, tag=tag, artifact=artifact)


def origin(repo, run_id, tag, digest, run, artifacts):
    require(run["id"] == run_id and run["path"] == ".github/workflows/install.yml"
            and run["event"] == "workflow_dispatch" and run["head_branch"] == "main"
            and run["head_repository"]["full_name"] == repo
            and run["status"] == "completed" and run["conclusion"] == "success",
            "Expected a successful main candidate run in this repository")
    sha = run["head_sha"]
    require(re.fullmatch("[0-9a-f]{40}", sha), "Invalid candidate commit")
    require(len(artifacts) == 1, "Exactly one artifact required")
    item = artifacts[0]
    source = item["workflow_run"]
    require(source["id"] == run_id and source["head_sha"] == sha and source["head_branch"] == "main"
            and item["expired"] is False and item["name"] == PREFIX + tag
            and item["digest"] == "sha256:" + digest, "Artifact expired or identity mismatch")
    return sha, int(item["id"])


def verify_zip(path, digest, tag):
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == digest, "ZIP SHA-256 mismatch")
    with ZipFile(path) as z:
        seen = set()
        for entry in z.infolist():
            p = PurePosixPath(entry.filename.replace("\\", "/"))
            key = p.as_posix().casefold()
            require(p.parts and not p.is_absolute() and ".." not in p.parts and ":" not in key
                    and key not in seen and p.parts[0].casefold() not in {"config", "debug", "cache", "logs"}
                    and not any(part.endswith((" ", ".")) for part in p.parts), f"Unexpected ZIP path {p}")
            seen.add(key)
        require(z.testzip() is None, "ZIP CRC failure")
        for name in ("MaaResonance.exe", "agent/main.py", "python/python.exe", "maafw/MaaFramework.dll"):
            require(z.getinfo(name).file_size > 0, f"Empty {name}")
        interface = json.loads(z.read("interface.json"))
        require(interface["name"] == "MaaResonance" and interface["version"] == tag,
                "ZIP interface version mismatch")


def api(endpoint, method="GET", **fields):
    cmd = ["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{endpoint}", "--method", method]
    if fields:
        cmd += ["--input", "-"]
    return json.loads(subprocess.check_output(cmd, input=json.dumps(fields).encode() if fields else None))


def download(artifact_id, tag, digest):
    # The v4 artifact archive itself is the player ZIP. Never unzip/re-zip for publication.
    path = Path(os.environ["RUNNER_TEMP"]) / (PREFIX + tag + ".zip")
    url = f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/artifacts/{int(artifact_id)}/zip"
    with path.open("xb") as stream:
        subprocess.run(["gh", "api", url], check=True, stdout=stream)
    verify_zip(path, digest, tag)
    return path


def readback():
    tag = os.environ["VERSION"]
    digest = os.environ["DIGEST"].lower().removeprefix("sha256:")
    path = download(os.environ["ARTIFACT_ID"], tag, digest)
    if os.environ["KIND"] == "install":
        # Preserve the pristine ZIP and run the Windows checks against its extracted contents.
        Path("install").rename("install-before-archive")
        with ZipFile(path) as z:
            z.extractall("install")
    output(path=path, sha256=digest)


def verify_asset(asset, path, digest):
    require(asset["name"] == path.name and asset["state"] == "uploaded"
            and asset["size"] == path.stat().st_size and asset["digest"] == "sha256:" + digest,
            "Release asset differs from the accepted ZIP")


def upload(release_id, path):
    # Stream the exact ZIP to the draft ID. No --clobber or lookup by latest release.
    repo = os.environ["GITHUB_REPOSITORY"]
    conn = HTTPSConnection("uploads.github.com", timeout=180)
    try:
        with path.open("rb") as data:
            conn.request("POST", f"/repos/{repo}/releases/{release_id}/assets?name={path.name}",
                         body=data, headers={
                             "Authorization": "Bearer " + os.environ["GH_TOKEN"],
                             "User-Agent": "MaaResonance-release",
                             "Content-Type": "application/zip",
                             "Content-Length": str(path.stat().st_size),
                         })
            response = conn.getresponse()
            require(response.status == 201, f"Upload to draft {release_id} failed: HTTP {response.status}")
            return json.load(response)
    finally:
        conn.close()


def publish(path, tag, commit, body, digest):
    # Fail on a pre-existing tag, never update it or replace an existing asset.
    ref = api("git/refs", "POST", ref=f"refs/tags/{tag}", sha=commit)
    require(ref["object"]["sha"] == commit, "Tag creation failed")
    draft = api("releases", "POST", tag_name=tag, target_commitish=commit, draft=True,
                name=tag, body=body, prerelease=False)
    require(draft["draft"] and draft["tag_name"] == tag, "Unexpected draft")
    rid = int(draft["id"])
    verify_asset(upload(rid, path), path, digest)
    require(api(f"git/ref/tags/{tag}")["object"]["sha"] == commit, "Tag moved")
    ready = api(f"releases/{rid}")
    require(ready["draft"] and ready["tag_name"] == tag and not ready["prerelease"]
            and len(ready["assets"]) == 1 and ready["body"] == body, "Draft changed")
    verify_asset(ready["assets"][0], path, digest)
    api(f"releases/{rid}", "PATCH", draft=False, make_latest="true")
    live = api(f"releases/tags/{tag}")
    require(live["id"] == rid and not live["draft"] and not live["prerelease"]
            and len(live["assets"]) == 1 and live["body"] == body, "Unexpected public release")
    verify_asset(live["assets"][0], path, digest)
    print(live["html_url"])


def promote():
    env = os.environ
    require(env["GITHUB_EVENT_NAME"] == "workflow_dispatch" and env["GITHUB_REF"] == MAIN,
            "Publish from main only")
    tag, number, digest = env["VERSION"], env["CANDIDATE_RUN"], env["DIGEST"].strip().lower()
    require(re.fullmatch("[1-9][0-9]*", number) and re.fullmatch("[a-f0-9]{64}", digest),
            "Provide the accepted run ID and SHA-256")
    check_version(tag, git("tag", "--list", "v*").splitlines())
    endpoint = f"actions/runs/{number}"
    run, data = api(endpoint), api(endpoint + "/artifacts")
    require(data["total_count"] == 1, "Missing or ambiguous artifacts")
    commit, aid = origin(env["GITHUB_REPOSITORY"], int(number), tag, digest, run, data["artifacts"])
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, env["GITHUB_SHA"]], check=True)
    body = notes(commit, tag)
    path = download(aid, tag, digest)
    print(f"Verified {path.name} at {commit} from run {number}, SHA-256 {digest}", flush=True)
    if env["ACCEPTED"] == "true":
        publish(path, tag, commit, body, digest)
        output(tag=tag, sha256=digest)


if __name__ == "__main__":
    {"metadata": metadata, "readback": readback, "promote": promote}[sys.argv[1]]()
