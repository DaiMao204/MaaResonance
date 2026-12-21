"""Offline promotion rehearsal. Fake GitHub data, real ZIP bytes and GitHub event boundaries."""
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from tools import release as rel


REPO = "DaiMao204/MaaResonance"
SHA = "1" * 40
TAG = "v2.2.0"
NAME = "MaaResonance-win-x86_64-" + TAG


def package(version=TAG, extra=None):
    data = io.BytesIO()
    with ZipFile(data, "w") as out:
        out.writestr("interface.json", json.dumps({"name": "MaaResonance", "version": version}))
        for name in ["MaaResonance.exe", "agent/main.py", "python/python.exe", "maafw/MaaFramework.dll"]:
            out.writestr(name, "fixture")
        for name in extra or []:
            out.writestr(name, "extra")
    return data.getvalue()


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.zip = Path(self.tmp.name) / (NAME + ".zip")
        self.zip.write_bytes(package())
        self.sha = hashlib.sha256(self.zip.read_bytes()).hexdigest()
        self.run = dict(id=123, path=".github/workflows/install.yml", event="workflow_dispatch",
                        head_repository={"full_name": REPO}, head_branch="main", head_sha=SHA,
                        status="completed", conclusion="success")
        self.art = dict(id=321, name=NAME, digest="sha256:" + self.sha, expired=False,
                        workflow_run={"id": 123, "head_sha": SHA, "head_branch": "main"})

    def test_main_candidate_and_preview_are_disjoint(self):
        self.assertEqual(rel.mode("workflow_dispatch", "refs/heads/main", True), "candidate")
        self.assertEqual(rel.mode("push", "refs/heads/main", False), "ci")
        self.assertEqual(rel.mode("pull_request", "refs/pull/3/merge", False), "ci")
        for suffix in ("alpha.1", "beta.5", "rc.2", "dev.1", "ci.3"):
            self.assertEqual(rel.mode("push", "refs/tags/" + TAG + "-" + suffix, False), "preview")
        for args in [("workflow_dispatch", "refs/tags/main", True),
                     ("workflow_dispatch", "refs/heads/fix", True),
                     ("push", "refs/heads/main", True), ("push", "refs/tags/" + TAG, False),
                     ("push", "refs/tags/" + TAG + "-beta.1;invalid", False),
                     ("workflow_dispatch", "refs/tags/" + TAG, False)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                rel.mode(*args)

    def test_exact_run_and_one_live_artifact(self):
        def check():
            return rel.origin(REPO, 123, TAG, self.sha, self.run, [self.art])
        self.assertEqual(check(), (SHA, 321))
        for obj, key, bad in [
            (self.run, "head_repository", {"full_name": "fork/MaaResonance"}),
            (self.run, "head_branch", "release/2.0"), (self.run, "event", "pull_request"),
            (self.run, "event", "push"), (self.run, "path", ".github/workflows/check.yml"),
            (self.run, "conclusion", "failure"), (self.run, "status", "in_progress"),
            (self.run, "id", 124), (self.run, "head_sha", "1" * 7),
            (self.art, "expired", True), (self.art, "name", NAME + "-ci"),
            (self.art, "digest", "sha256:" + "b" * 64),
            (self.art["workflow_run"], "head_sha", "a" * 40),
            (self.art["workflow_run"], "id", 234),
        ]:
            with self.subTest(key=key), patch.dict(obj, {key: bad}), self.assertRaises(ValueError):
                check()
        for arts in ([], [self.art, deepcopy(self.art)]):
            with self.assertRaises(ValueError):
                rel.origin(REPO, 123, TAG, self.sha, self.run, arts)

    def test_changed_zip_or_version_and_user_data_are_blocked(self):
        rel.verify_zip(self.zip, self.sha, TAG)
        self.zip.write_bytes(self.zip.read_bytes() + b"x")
        with self.assertRaises(ValueError):
            rel.verify_zip(self.zip, self.sha, TAG)
        for data in [package(TAG + "-ci.1"), package(extra=["config/a.json"]),
                     package(extra=["../other"]), package(extra=["Config\\settings.json"]),
                     package(extra=["INTERFACE.JSON"])]:
            self.zip.write_bytes(data)
            with self.assertRaises(ValueError):
                rel.verify_zip(self.zip, hashlib.sha256(data).hexdigest(), TAG)

    def test_stable_version_cannot_reuse_or_downgrade_tag(self):
        rel.check_version(TAG, ["v2.1.0", TAG + "-beta.2"])
        for tag in ["2.2.0", "v02.2.0", TAG + "-beta.1", TAG + "\n", "v2.0.9", "v2.1.0"]:
            with self.assertRaises(ValueError):
                rel.check_version(tag, ["v2.1.0"])

    def test_dry_run_and_promotion_use_the_candidate_not_the_new_main_head(self):
        env = dict(GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_REF=rel.MAIN, GITHUB_SHA="7" * 40,
                   GITHUB_REPOSITORY=REPO, VERSION=TAG, CANDIDATE_RUN="123",
                   DIGEST=self.sha.upper(), ACCEPTED="false")
        body = f"## {TAG} 正式版\n\n候选说明\n"
        original = self.zip.read_bytes()
        self.zip.unlink()
        env["RUNNER_TEMP"] = self.tmp.name
        asset = dict(name=self.zip.name, size=len(original), digest="sha256:" + self.sha, state="uploaded")
        seen = []

        def api(endpoint, method="GET", **fields):
            seen.append((endpoint, method))
            if endpoint == "actions/runs/123":
                return self.run
            if endpoint == "actions/runs/123/artifacts":
                return {"total_count": 1, "artifacts": [self.art]}
            if endpoint == "git/refs":
                self.assertEqual(fields, dict(ref="refs/tags/" + TAG, sha=SHA))
                return {"object": {"sha": SHA}}
            if endpoint == "releases":
                self.assertTrue(fields["draft"])
                self.assertEqual(fields["target_commitish"], SHA)
                self.assertEqual(fields["body"], body)
                return dict(id=77, **fields)
            if endpoint == "git/ref/tags/" + TAG:
                return {"object": {"sha": SHA}}
            self.assertIn(endpoint, ["releases/77", "releases/tags/" + TAG])
            return dict(id=77, assets=[asset], draft=endpoint == "releases/77", tag_name=TAG,
                        prerelease=False, body=body, html_url="fixture")

        def command(args, **kwargs):
            if args[0] == "git":
                self.assertEqual(args, ["git", "merge-base", "--is-ancestor", SHA, env["GITHUB_SHA"]])
            else:
                self.assertEqual(args, ["gh", "api", f"repos/{REPO}/actions/artifacts/321/zip"])
                kwargs["stdout"].write(original)

        with (patch.dict(rel.os.environ, env), patch.object(rel, "api", side_effect=api),
              patch.object(rel, "output") as output, patch.object(rel.subprocess, "run", side_effect=command),
              patch.object(rel, "git", side_effect=lambda *a: {
                  ("tag", "--list", "v*"): "v2.1.0",
                  ("show", SHA + ":assets/interface.json"): json.dumps({"version": TAG}),
                  ("show", SHA + f":docs/zh_cn/changelog/{TAG}.md"): body,
              }[a]), patch.object(rel, "upload", return_value=asset) as upload):
            rel.promote()
            self.assertTrue(all(method == "GET" for _, method in seen))
            upload.assert_not_called()
            output.assert_not_called()
            self.zip.unlink()
            rel.os.environ["ACCEPTED"] = "true"
            rel.promote()
            self.assertEqual(self.zip.read_bytes(), original)
            upload.assert_called_once_with(77, self.zip)
            self.assertEqual([name for name, method in seen if method != "GET"],
                             ["git/refs", "releases", "releases/77"])
            output.assert_called_once_with(tag=TAG, sha256=self.sha)

    def test_mismatch_stays_draft(self):
        draft = {"id": 77, "tag_name": TAG, "draft": True}
        wrong = {"name": self.zip.name, "state": "uploaded", "size": self.zip.stat().st_size,
                 "digest": "sha256:" + "b" * 64}
        with (patch.object(rel, "api", side_effect=[{"object": {"sha": SHA}}, draft]) as api,
              patch.object(rel, "upload", return_value=wrong), self.assertRaises(ValueError)):
            rel.publish(self.zip, TAG, SHA, "notes", self.sha)
        self.assertEqual(api.call_count, 2)

    def test_failure_before_publication_on_wrong_ref_and_malformed_inputs(self):
        base = dict(GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_REF=rel.MAIN,
                    VERSION=TAG, CANDIDATE_RUN="123", DIGEST=self.sha, ACCEPTED="true")
        with patch.object(rel, "api") as api, patch.object(rel, "publish") as publish:
            for change in [{"GITHUB_REF": "refs/tags/main"}, {"GITHUB_EVENT_NAME": "push"},
                           {"CANDIDATE_RUN": "../runs"}, {"DIGEST": "ab" * 31}]:
                with patch.dict(rel.os.environ, base | change), self.assertRaises(ValueError):
                    rel.promote()
            api.assert_not_called()
            publish.assert_not_called()

    def test_mirror_cannot_choose_latest_or_default_preview_to_stable(self):
        root = Path(__file__).resolve().parents[1] / ".github/workflows"
        flow = (root / "mirrorchyan_release.yml").read_text(encoding="utf8")
        self.assertNotIn("workflow_dispatch:", flow)
        self.assertNotIn("latest-release", flow)
        self.assertIn("filetype: local", flow)
        self.assertLess(flow.index("shasum -a 256 -c -"), flow.index("MirrorChyan/uploading-action"))
        for text in [flow, (root / "mirrorchyan_release_note.yml").read_text(encoding="utf8")]:
            self.assertIn("'alpha' || 'stable'", text)
            self.assertIn("'-rc.'", text)

    def test_stable_path_has_no_build_or_repack(self):
        root = Path(__file__).resolve().parents[1] / ".github/workflows"
        flow = (root / "release.yml").read_text(encoding="utf8")
        self.assertIn("refs/heads/main", flow)
        self.assertIn("workflow_dispatch:", flow)
        self.assertIn("cancel-in-progress: false", flow)
        for forbidden in ("tools/install.py", "build_memory_framework", "zip -r", "install.yml@",
                          "softprops/action-gh-release", "tags:", "push:"):
            self.assertNotIn(forbidden, flow)
        install = (root / "install.yml").read_text(encoding="utf8")
        self.assertNotIn('- "v*"', install)
        self.assertIn("prerelease: true", install)
        self.assertNotIn("zip -r", install)
