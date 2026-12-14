"""Tests for the release train (v2). Run: python -m pytest -q .github/scripts"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import zipfile

import pytest

sys.path.insert(0, os.path.dirname(__file__))
import release_train as rt  # noqa: E402

A, B, C, GA, GB, GC, OLD = ("a" * 40, "b" * 40, "c" * 40, "1" * 40, "2" * 40, "3" * 40, "0" * 40)
H1, H2, H3 = "e" * 64, "f" * 64, "d" * 64
D0 = dt.date(2026, 12, 11)


def ist(day, hhmm):
    h, m = map(int, hhmm.split(":"))
    d = D0 + dt.timedelta(days=day)
    return dt.datetime(d.year, d.month, d.day, h, m, tzinfo=rt.IST)


def entry(version, commit, gated, day, not_before="18:45", move_tags=None):
    e = {"version": version, "commit": commit, "gated_commit": gated, "gate": "https://github.com/woqsi/ops/issues/8",
         "day": day, "not_before": not_before, "sha256": {"wheel": H1, "sdist": H2, "notes": H3}}
    if move_tags is not None:
        e["move_tags"] = move_tags
    return e


def manifest(*entries, window=40, package="judgeproof", public="woqsi/judgeproof", staging="woqsi/judgeproof-staging",
             d0_version="0.2.0"):
    return {"package": package, "version_file": "src/x/__init__.py", "public_repo": public, "staging_repo": staging,
            "window_minutes": window, "d0_version": d0_version, "releases": list(entries)}


TRAIN = manifest(entry("0.3.0", A, GA, 2, move_tags=["v0"]), entry("0.3.1", B, GB, 2, move_tags=["v0"]),
                 entry("0.4.0", C, GC, 6))


class FakeWorld:
    def __init__(self):
        self.versions = {A: "0.3.0", B: "0.3.1", C: "0.4.0", OLD: "0.2.0", GA: "0.3.0", GB: "0.3.1", GC: "0.4.0"}
        self.chain = [OLD, A, B, C]  # public main today is OLD; staged commits build on each other
        self.main = OLD
        self.staged = {"staged/v0.3.0": A, "staged/v0.3.1": B, "staged/v0.4.0": C}
        self.parent = {A: [OLD], B: [A], C: [B]}
        self.code_differs: set[str] = set()
        self.github_differs: set[str] = set()
        self.pypi = {"0.2.0"}
        self.d0_upload = D0
        self.tags: dict[str, str] = {"v0": OLD}
        self.published: set[str] = set()
        self.ci = {A: [_run("success")], B: [_run("success")], C: [_run("success")]}
        self.fetched = False
        self.private = True
        self.partial: dict[str, dict] = {}

    def fetch_staging(self):
        self.fetched = True

    def staged_tag_commit(self, e):
        return self.staged.get(e.staged_tag)

    def commit_exists(self, sha):
        return sha in self.versions

    def parents(self, sha):
        return self.parent.get(sha, [])

    def same_outside_github(self, a, b):
        return b not in self.code_differs

    def same_github(self, a, b):
        return b not in self.github_differs

    def is_ancestor(self, a, b):
        if a in self.chain and b in self.chain:
            return self.chain.index(a) <= self.chain.index(b)
        return a == b

    def public_main(self):
        return self.main

    def file_at(self, sha, path):
        return f'__version__ = "{self.versions[sha]}"\n' if sha in self.versions else None

    def public_tag_commit(self, tag):
        return self.tags.get(tag)

    def pypi_files(self, v):
        if v in self.partial:
            return self.partial[v]
        if v not in self.pypi:
            return None
        return {f"judgeproof-{v}-py3-none-any.whl": H1, f"judgeproof-{v}.tar.gz": H2}

    def pypi_versions(self):
        return sorted(self.pypi | set(self.partial))

    def staging_is_private(self):
        return self.private

    def ensure_commit(self, sha):
        pass

    def pypi_upload_date(self, v):
        return self.d0_upload if v in self.pypi else None

    def release_published(self, tag):
        return tag in self.published

    def staging_ci_runs(self, sha):
        return self.ci.get(sha, [])

    def release(self, version, sha, v0=True):
        self.main = sha
        self.tags[f"v{version}"] = sha
        self.pypi.add(version)
        self.published.add(f"v{version}")
        if v0:
            self.tags["v0"] = sha


def _run(conclusion, status="completed", created="2026-12-10T10:00:00Z", attempt=1):
    return {"status": status, "conclusion": conclusion, "created_at": created, "run_attempt": attempt,
            "html_url": "u", "path": ".github/workflows/ci.yml"}


def run(m, now, world=None, d0=D0, hold=False, pretend=False, preflight=False):
    world = world or FakeWorld()
    return rt.plan(rt.parse_manifest(json.dumps(m)), d0, now, hold, world, pretend_unpublished=pretend,
                   preflight=preflight)


# ---- arming and timing

def test_unarmed_paused_and_empty():
    assert "not armed" in run(TRAIN, ist(2, "18:50"), d0=None).reason
    assert "paused" in run(TRAIN, ist(2, "18:50"), hold=True).reason
    assert "no releases" in run(manifest(), ist(2, "18:50")).reason


def test_before_slot_nothing_and_ist_edge():
    assert run(TRAIN, ist(2, "18:44")).action == "none"
    # 18:45 IST on D+2 is 13:15 UTC.
    assert run(TRAIN, dt.datetime(2026, 12, 13, 13, 14, 59, tzinfo=dt.timezone.utc)).action == "none"
    assert run(TRAIN, dt.datetime(2026, 12, 13, 13, 15, tzinfo=dt.timezone.utc)).action == "release"


def test_due_plans_every_step():
    p = run(TRAIN, ist(2, "18:45"))
    assert p.entry.version == "0.3.0"
    assert (p.need_push, p.need_tag, p.need_pypi, p.need_release, p.move_tags) == (True, True, True, True, ("v0",))


def test_one_per_run_then_next():
    w = FakeWorld()
    w.release("0.3.0", A)
    p = run(TRAIN, ist(2, "18:55"), w)
    assert p.entry.version == "0.3.1"


def test_missed_slot_refuses():
    with pytest.raises(rt.Refuse, match="missed its slot"):
        run(TRAIN, ist(2, "19:26"))


def test_wrong_d0_refuses():
    w = FakeWorld()
    w.d0_upload = D0 + dt.timedelta(days=1)
    with pytest.raises(rt.Refuse, match="actually shipped"):
        run(TRAIN, ist(2, "18:45"), w)


def test_d0_not_out_waits():
    w = FakeWorld()
    w.pypi.clear()
    assert "not on the index yet" in run(TRAIN, ist(2, "18:45"), w).reason


# ---- staging checks

def test_staged_tag_moved_refuses():
    w = FakeWorld()
    w.staged["staged/v0.3.0"] = B
    with pytest.raises(rt.Refuse, match="staged commit moved"):
        run(TRAIN, ist(2, "18:45"), w)


def test_staged_tag_missing_refuses():
    w = FakeWorld()
    del w.staged["staged/v0.3.0"]
    with pytest.raises(rt.Refuse, match="has no tag staged/v0.3.0"):
        run(TRAIN, ist(2, "18:45"), w)


def test_recut_must_have_one_parent():
    w = FakeWorld()
    w.parent[A] = [OLD, GA]
    with pytest.raises(rt.Refuse, match="exactly one parent"):
        run(TRAIN, ist(2, "18:45"), w)


def test_code_must_equal_gated():
    w = FakeWorld()
    w.code_differs.add(A)
    with pytest.raises(rt.Refuse, match="outside .github"):
        run(TRAIN, ist(2, "18:45"), w)


def test_github_must_equal_base():
    w = FakeWorld()
    w.github_differs.add(A)
    with pytest.raises(rt.Refuse, match=".github differs"):
        run(TRAIN, ist(2, "18:45"), w)


def test_version_mismatch_refuses():
    w = FakeWorld()
    w.versions[A] = "0.3.1"
    with pytest.raises(rt.Refuse, match="says '0.3.1'"):
        run(TRAIN, ist(2, "18:45"), w)


@pytest.mark.parametrize("runs,match", [
    ([], "no CI run"),
    ([_run("failure")], "failure"),
    ([_run(None, status="in_progress")], "in_progress"),
    ([_run("success"), _run("failure", created="2026-12-10T11:00:00Z")], "failure"),
])
def test_staging_ci_must_be_green(runs, match):
    w = FakeWorld()
    w.ci[A] = runs
    with pytest.raises(rt.Refuse, match=match):
        run(TRAIN, ist(2, "18:45"), w)


def test_latest_attempt_wins():
    w = FakeWorld()
    w.ci[A] = [_run("failure"), _run("success", attempt=2)]
    assert run(TRAIN, ist(2, "18:45"), w).action == "release"


def test_not_fast_forward_refuses():
    w = FakeWorld()
    w.main = "9" * 40  # someone merged something to public main after staging
    w.versions[w.main] = "0.2.0"
    with pytest.raises(rt.Refuse, match="fast-forward|exactly one commit on top"):
        run(TRAIN, ist(2, "18:45"), w)


def test_next_must_build_on_previous():
    w = FakeWorld()
    w.release("0.3.0", A)
    orig = w.is_ancestor
    w.is_ancestor = lambda a, b: False if (a, b) == (A, B) else orig(a, b)
    with pytest.raises(rt.Refuse, match="fast-forward|exactly one commit on top"):
        run(TRAIN, ist(2, "18:55"), w)


# ---- public state

def test_public_tag_on_other_commit_refuses():
    w = FakeWorld()
    w.tags["v0.3.0"] = C
    with pytest.raises(rt.Refuse, match="public tag v0.3.0 is on"):
        run(TRAIN, ist(2, "18:45"), w)


def test_published_outside_train_refuses():
    w = FakeWorld()
    w.pypi.add("0.3.0")
    with pytest.raises(rt.Refuse, match="outside the train"):
        run(TRAIN, ist(2, "18:45"), w)


def test_resume_after_push_and_tag():
    w = FakeWorld()
    w.main = A
    w.tags["v0.3.0"] = A
    p = run(TRAIN, ist(2, "19:00"), w)
    assert (p.need_push, p.need_tag, p.need_pypi, p.need_release) == (False, False, True, True)


def test_half_published_past_window_finishes():
    # main and the tag are already public: finishing late beats leaving it half done (QA v2.1 bug 9).
    w = FakeWorld()
    w.main = A
    w.tags["v0.3.0"] = A
    p = run(TRAIN, ist(2, "19:30"), w)
    assert p.action == "release" and p.need_pypi and not p.need_push


def test_resume_after_pypi_even_late():
    w = FakeWorld()
    w.main = A
    w.tags["v0.3.0"] = A
    w.pypi.add("0.3.0")
    p = run(TRAIN, ist(2, "23:00"), w)
    assert p.action == "release" and (p.need_pypi, p.need_release) == (False, True)


def test_v0_never_backwards():
    w = FakeWorld()
    w.tags["v0"] = C
    assert run(TRAIN, ist(2, "18:45"), w).move_tags == ()


def test_all_done():
    w = FakeWorld()
    for v, s in (("0.3.0", A), ("0.3.1", B), ("0.4.0", C)):
        w.release(v, s)
    assert "every release" in run(TRAIN, ist(9, "18:45"), w).reason


def test_pretend_rehearses_released_version():
    w = FakeWorld()
    w.release("0.3.0", A)
    assert run(TRAIN, ist(2, "18:45"), w, pretend=True).entry.version == "0.3.0"


# ---- names rule (Akhil, 10 Dec)

@pytest.mark.parametrize("public,staging,package,index", [
    ("woqsi/judgeproof", "woqsi/judgeproof", "judgeproof", "pypi"),           # staging = the real name
    ("woqsi/judgeproof", "woqsi/botcage-staging", "judgeproof", "pypi"),      # another tool's staging
    ("woqsi/judgeproof", "woqsi/judgeproof-stage", "judgeproof", "pypi"),     # not the agreed name
    ("woqsi/judgeproof-staging", "woqsi/judgeproof-staging", "judgeproof", "pypi"),  # staging as public
    ("woqsi/judgeproof", "woqsi/judgeproof-staging", "botcage", "pypi"),      # package/repo mismatch
    ("woqsi/judgeproof", "woqsi/judgeproof-staging", "judgeproof", "testpypi"),  # real name on TestPyPI
    ("woqsi/release-train-sandbox", "woqsi/release-train-sandbox-staging", "judgeproof", "testpypi"),
    ("woqsi/release-train-sandbox", "woqsi/release-train-sandbox-staging", "woq-release-train-sandbox", "pypi"),
    ("woqsi/release-train-sandbox", "woqsi/release-train-sandbox", "woq-release-train-sandbox", "testpypi"),
    ("woqsi/judgeproof", "woqsi/release-train-sandbox-staging", "judgeproof", "pypi"),
    ("woqsi/release-train-sandbox", "woqsi/judgeproof-staging", "judgeproof", "pypi"),
    ("woqsi/newtool", "woqsi/newtool-staging", "newtool", "pypi"),            # not a known tool
    ("someone/judgeproof", "someone/judgeproof-staging", "judgeproof", "pypi"),
])
def test_names_rule_refuses(public, staging, package, index):
    with pytest.raises(rt.Refuse):
        rt.check_names(public, staging, package, index)


def test_names_rule_allows():
    rt.check_names("woqsi/judgeproof", "woqsi/judgeproof-staging", "judgeproof", "pypi")
    rt.check_names("woqsi/botcage", "woqsi/botcage-staging", "botcage", "pypi")
    rt.check_names(rt.SANDBOX_REPO, rt.SANDBOX_STAGING, rt.SANDBOX_PACKAGE, "testpypi")


def test_cli_refuses_manifest_for_another_repo(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY", "woqsi/botcage")
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    p = tmp_path / "m.json"
    p.write_text(json.dumps(manifest()))
    assert rt.main(["plan", "--manifest", str(p), "--d0", ""]) == 1


def test_cli_overrides_only_in_dry_run(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_REPOSITORY", raising=False)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    p = tmp_path / "m.json"
    p.write_text(json.dumps(manifest()))
    assert rt.main(["plan", "--manifest", str(p), "--now", "2026-12-13T18:45:00+05:30"]) == 1
    assert rt.main(["plan", "--manifest", str(p), "--pretend-unpublished"]) == 1
    assert rt.main(["plan", "--manifest", str(p), "--d0", ""]) == 0


# ---- manifest validation

@pytest.mark.parametrize("bad", [
    manifest(entry("0.3", A, GA, 2)),
    manifest(entry("0.3.0", A[:7], GA, 2)),
    manifest(entry("0.3.0", A, "x", 2)),
    manifest(entry("0.3.0", A, GA, -1)),
    manifest(entry("0.3.0", A, GA, 2, "24:00")),
    manifest(entry("0.3.0", A, GA, 2, move_tags=["v0.1.2"])),
    manifest(entry("0.3.0", A, GA, 2), entry("0.3.0", B, GB, 3)),
    manifest(entry("0.3.0", A, GA, 2), entry("0.3.1", A, GB, 3)),
    manifest(entry("0.4.0", C, GC, 2), entry("0.3.0", A, GA, 3)),
    manifest(entry("0.2.0", A, GA, 2)),
    manifest(window=5),
    {**manifest(), "force": True},
])
def test_bad_manifests(bad):
    with pytest.raises(rt.Refuse):
        rt.parse_manifest(json.dumps(bad))


def test_bad_hashes_and_gate():
    e = entry("0.3.0", A, GA, 2)
    e["sha256"] = {"wheel": H1, "sdist": H2}
    with pytest.raises(rt.Refuse, match="sha256"):
        rt.parse_manifest(json.dumps(manifest(e)))
    e = entry("0.3.0", A, GA, 2)
    e["gate"] = "https://example.com"
    with pytest.raises(rt.Refuse, match="gate"):
        rt.parse_manifest(json.dumps(manifest(e)))


# ---- notes

@pytest.mark.parametrize("text", [None, "", " \n", "x VERIFY-AT-GATE", "LAUNCHDATE\nx", "Draft GitHub release notes\n\nx",
                                  "## 0.3.0 (unreleased)", "TBD", "numbers tbd",
                                  "# judgeproof 0.3.0\n\n**Draft GitHub release notes**",
                                  "see https://github.com/woqsi/judgeproof/blob/01e9ca8/README.md",
                                  "see https://github.com/woqsi/judgeproof/tree/main/examples"])
def test_bad_notes(text):
    with pytest.raises(rt.Refuse):
        rt.check_notes(text, "draft v0.3.0", "0.3.0")


def test_good_notes_pass():
    rt.check_notes("New: the agreement check. See https://github.com/woqsi/judgeproof/blob/v0.3.0/README.md\n"
                   "Tools: todolist apps are fine.", "v0.3.0", "0.3.0")


def test_older_never_ships_after_newer():
    w = FakeWorld()
    w.pypi.add("0.3.1")
    w.tags["v0.3.1"] = B
    with pytest.raises(rt.Refuse, match="after a newer version"):
        run(TRAIN, ist(2, "18:45"), w)


# ---- verify-draft against real files

def _wheel(path, version):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"judgeproof-{version}.dist-info/METADATA",
                   f"Metadata-Version: 2.1\nName: judgeproof\nVersion: {version}\n")


def _setup_dist(tmp_path, version="0.3.0"):
    dist = tmp_path / "dist"
    dist.mkdir()
    _wheel(dist / f"judgeproof-{version}-py3-none-any.whl", version)
    (dist / f"judgeproof-{version}.tar.gz").write_bytes(b"sdist bytes")
    hw = hashlib.sha256((dist / f"judgeproof-{version}-py3-none-any.whl").read_bytes()).hexdigest()
    hs = hashlib.sha256(b"sdist bytes").hexdigest()
    e = entry(version, A, GA, 2)
    e["sha256"] = {"wheel": hw, "sdist": hs, "notes": hashlib.sha256(b"Fixes.").hexdigest()}
    m = rt.parse_manifest(json.dumps(manifest(e)))
    rel = {"id": 7, "tag_name": f"staged/v{version}", "draft": False, "name": f"judgeproof {version}", "body": "Fixes.",
           "assets": [{"name": f"judgeproof-{version}-py3-none-any.whl"}, {"name": f"judgeproof-{version}.tar.gz"}]}
    return m, m.releases[0], rel, str(dist)


def test_verify_draft_ok(tmp_path):
    m, e, rel, dist = _setup_dist(tmp_path)
    assert rt.verify_release_files(m, e, [rel], dist)["id"] == 7


def test_verify_draft_swapped_file(tmp_path):
    m, e, rel, dist = _setup_dist(tmp_path)
    with open(os.path.join(dist, "judgeproof-0.3.0.tar.gz"), "wb") as f:
        f.write(b"tampered")
    with pytest.raises(rt.Refuse, match="SHA-256"):
        rt.verify_release_files(m, e, [rel], dist)


def test_verify_draft_extra_asset(tmp_path):
    m, e, rel, dist = _setup_dist(tmp_path)
    rel["assets"].append({"name": "evil.whl"})
    with pytest.raises(rt.Refuse, match="exactly"):
        rt.verify_release_files(m, e, [rel], dist)


def test_verify_draft_duplicate_or_missing(tmp_path):
    m, e, rel, dist = _setup_dist(tmp_path)
    with pytest.raises(rt.Refuse, match="exactly one"):
        rt.verify_release_files(m, e, [rel, dict(rel, id=8)], dist)
    with pytest.raises(rt.Refuse, match="exactly one"):
        rt.verify_release_files(m, e, [], dist)


def test_verify_files_dirty_notes(tmp_path):
    m, e, rel, dist = _setup_dist(tmp_path)
    with pytest.raises(rt.Refuse, match="VERIFY-AT-GATE"):
        rt.verify_release_files(m, e, [dict(rel, body="x VERIFY-AT-GATE")], dist)


def test_verify_draft_wrong_wheel_metadata(tmp_path):
    m, e, rel, dist = _setup_dist(tmp_path)
    w = os.path.join(dist, "judgeproof-0.3.0-py3-none-any.whl")
    os.remove(w)
    _wheel(w, "0.3.1")
    e = rt.Entry(**{**e.__dict__, "wheel_sha256": rt.sha256_file(w)})
    with pytest.raises(rt.Refuse, match="metadata"):
        rt.verify_release_files(m, e, [rel], dist)


# ---- recut and the staged-commit checks, in a real git repo

def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    r = tmp_path / "r"
    r.mkdir()
    _git(r, "init", "-q", "-b", "main")
    _git(r, "config", "user.name", "T")
    _git(r, "config", "user.email", "t@example.com")
    (r / "src").mkdir()
    (r / "src" / "x.py").write_text('__version__ = "0.1.0"\n')
    (r / ".github").mkdir()
    (r / ".github" / "ci.yml").write_text("old\n")
    _git(r, "add", "-A")
    _git(r, "commit", "-q", "-m", "root")
    root = _git(r, "rev-parse", "HEAD")
    # public line: the workflow commit
    (r / ".github" / "publish.yml").write_text("train\n")
    _git(r, "add", "-A")
    _git(r, "commit", "-q", "-m", "W")
    base = _git(r, "rev-parse", "HEAD")
    # gated line: branches from root, never saw W
    _git(r, "checkout", "-q", "-b", "gated", root)
    (r / "src" / "x.py").write_text('__version__ = "0.2.0"\n')
    (r / "README.md").write_text("new feature\n")
    _git(r, "add", "-A")
    _git(r, "commit", "-q", "-m", "0.2.0")
    gated = _git(r, "rev-parse", "HEAD")
    monkeypatch.chdir(r)
    return r, base, gated


def test_recut_is_gated_code_plus_base_github(repo):
    r, base, gated = repo
    staged = rt.recut(base, gated, "0.2.0", "x")
    assert _git(r, "rev-list", "--parents", "-n", "1", staged).split()[1:] == [base]
    # Nothing from the gated branch's history (which touched .github) is pushed with it.
    assert _git(r, "diff", "--name-only", base, staged, "--", ".github") == ""
    assert _git(r, "show", f"{staged}:src/x.py") == '__version__ = "0.2.0"'
    assert _git(r, "show", f"{staged}:.github/publish.yml") == "train"
    assert _git(r, "log", "-1", "--format=%an <%ae>|%cn", staged) == "Woq <hello@woq.si>|Woq"
    m = rt.parse_manifest(json.dumps(manifest()))
    w = rt.World(m, None, None, rt.PYPI_BASES["pypi"])
    assert w.same_outside_github(gated, staged) and w.same_github(base, staged)
    assert w.is_ancestor(base, staged)  # publishing is a fast-forward


def test_hand_edited_recut_is_caught(repo):
    r, base, gated = repo
    staged = rt.recut(base, gated, "0.2.0", "x")
    _git(r, "checkout", "-q", staged)
    (r / "src" / "x.py").write_text('__version__ = "0.2.0"\nEVIL = 1\n')
    _git(r, "commit", "-q", "-am", "sneak")
    sneaky = _git(r, "rev-parse", "HEAD")
    m = rt.parse_manifest(json.dumps(manifest()))
    w = rt.World(m, None, None, rt.PYPI_BASES["pypi"])
    assert not w.same_outside_github(gated, sneaky)


# ---- staging before the hashes exist

def test_unpinned_entry_refuses_on_the_day():
    e = entry("0.3.0", A, GA, 2)
    del e["sha256"]
    with pytest.raises(rt.Refuse, match="no pinned sha256"):
        run(manifest(e), ist(2, "18:45"))


def test_check_for_stage_ok_and_refusals():
    e = entry("0.3.0", A, GA, 2)
    del e["sha256"]
    m = rt.parse_manifest(json.dumps(manifest(e, entry("0.3.1", B, GB, 2))))
    w = FakeWorld()
    assert rt.check_for_stage(m, "0.3.0", "Fixes.", w).commit == A and w.fetched
    with pytest.raises(rt.Refuse, match="not in the manifest"):
        rt.check_for_stage(m, "9.9.9", "Fixes.", w)
    with pytest.raises(rt.Refuse, match="LAUNCHDATE"):
        rt.check_for_stage(m, "0.3.0", "LAUNCHDATE", w)
    w.ci[A] = []  # CI is dispatched by the stage run after this check
    assert rt.check_for_stage(m, "0.3.0", "Fixes.", w).commit == A
    w.parent[A] = [OLD, GA]
    with pytest.raises(rt.Refuse, match="one parent"):
        rt.check_for_stage(m, "0.3.0", "Fixes.", w)


def test_staging_repo_env_must_match(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_REPOSITORY", raising=False)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("STAGING_REPO", "woqsi/botcage-staging")
    p = tmp_path / "m.json"
    p.write_text(json.dumps(manifest()))
    assert rt.main(["plan", "--manifest", str(p), "--d0", ""]) == 1


# ---- preflight and the approved manifest hash

def test_preflight_checks_today_as_if_slot():
    p = run(TRAIN, ist(2, "12:05"), preflight=True)
    assert p.action == "preflight-ok" and p.entry.version == "0.3.0"


def test_preflight_other_day_is_quiet():
    assert run(TRAIN, ist(1, "12:05"), preflight=True).action == "none"


def test_preflight_surfaces_problems_early():
    w = FakeWorld()
    w.main = "9" * 40
    w.versions[w.main] = "0.2.0"
    with pytest.raises(rt.Refuse, match="fast-forward|exactly one commit on top"):
        run(TRAIN, ist(2, "12:05"), w, preflight=True)


def _cli_manifest(tmp_path, monkeypatch):
    for k in ("GITHUB_REPOSITORY", "GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY", "STAGING_REPO"):
        monkeypatch.delenv(k, raising=False)
    p = tmp_path / "m.json"
    p.write_text(json.dumps(manifest()))
    return p


def test_unapproved_manifest_is_not_armed(tmp_path, monkeypatch, capsys):
    p = _cli_manifest(tmp_path, monkeypatch)
    assert rt.main(["plan", "--manifest", str(p), "--d0", "2026-12-11", "--approved-sha256", ""]) == 0
    assert "not armed" in capsys.readouterr().out


def test_manifest_changed_after_approval_refuses(tmp_path, monkeypatch):
    p = _cli_manifest(tmp_path, monkeypatch)
    assert rt.main(["plan", "--manifest", str(p), "--d0", "2026-12-11", "--approved-sha256", "0" * 64]) == 1


def test_githubx_is_not_github(repo):
    r, base, gated = repo
    staged = rt.recut(base, gated, "0.2.0", "x")
    _git(r, "checkout", "-q", staged)
    (r / ".githubx").mkdir()
    (r / ".githubx" / "evil.py").write_text("x = 1\n")
    _git(r, "add", "-A")
    _git(r, "commit", "-q", "-m", "sneak")
    sneaky = _git(r, "rev-parse", "HEAD")
    w = rt.World(rt.parse_manifest(json.dumps(manifest())), None, None, rt.PYPI_BASES["pypi"])
    assert not w.same_outside_github(gated, sneaky)


def test_file_mode_change_is_caught(repo):
    r, base, gated = repo
    staged = rt.recut(base, gated, "0.2.0", "x")
    _git(r, "checkout", "-q", staged)
    _git(r, "update-index", "--chmod=+x", "src/x.py")
    _git(r, "commit", "-q", "-m", "mode")
    sneaky = _git(r, "rev-parse", "HEAD")
    w = rt.World(rt.parse_manifest(json.dumps(manifest())), None, None, rt.PYPI_BASES["pypi"])
    assert not w.same_outside_github(gated, sneaky)


# ---- QA attack round on v2.1: regressions

def test_extra_commit_under_the_tip_refused():
    # bug 3: A sits on X, which sits on main; X could carry a changed planner or private history.
    w = FakeWorld()
    X = "4" * 40
    w.versions[X] = "0.2.0"
    w.chain = [OLD, X, A, B, C]
    w.parent[A] = [X]
    with pytest.raises(rt.Refuse, match="exactly one commit on top"):
        run(TRAIN, ist(2, "18:45"), w)


def test_notes_changed_after_approval_refused(tmp_path):
    # bug 4
    m, e, rel, dist = _setup_dist(tmp_path)
    with pytest.raises(rt.Refuse, match="not the ones Akhil approved"):
        rt.verify_release_files(m, e, [dict(rel, body="Fixes, and a sneaky line.")], dist)


@pytest.mark.parametrize("approved", ["  " + "X", "F" * 63])
def test_approved_hash_must_be_hex(tmp_path, approved):
    p = tmp_path / "m.json"
    p.write_text("{}")
    with pytest.raises(rt.Refuse):
        rt.approved_ok(str(p), approved)


def test_approved_hash_case_and_space_insensitive(tmp_path):
    # bug 5: the plan and the publish job use this one function.
    p = tmp_path / "m.json"
    p.write_text("{}")
    h = rt.sha256_file(str(p))
    assert rt.approved_ok(str(p), f"  {h.upper()}\n") is True
    assert rt.approved_ok(str(p), "") is None


def test_wheel_only_on_index_is_not_done():
    # bug 6
    w = FakeWorld()
    w.main = A
    w.tags["v0.3.0"] = A
    w.published.add("v0.3.0")
    w.tags["v0"] = A
    w.partial["0.3.0"] = {"judgeproof-0.3.0-py3-none-any.whl": H1}
    p = run(TRAIN, ist(2, "19:00"), w)
    assert p.entry.version == "0.3.0" and p.need_pypi


def test_foreign_file_on_index_refused():
    w = FakeWorld()
    w.main = A
    w.tags["v0.3.0"] = A
    w.partial["0.3.0"] = {"judgeproof-0.3.0-py3-none-any.whl": "9" * 64}
    with pytest.raises(rt.Refuse, match="doesn't pin"):
        run(TRAIN, ist(2, "19:00"), w)


def test_newer_version_outside_manifest_refused():
    # bug 8
    w = FakeWorld()
    w.pypi.add("0.9.0")
    with pytest.raises(rt.Refuse, match="0.9.0 is already on the index"):
        run(TRAIN, ist(2, "18:45"), w)


def test_preflight_red_when_yesterday_missed():
    # bug 13a
    m = manifest(entry("0.3.0", A, GA, 2), entry("0.4.0", C, GC, 3))
    w = FakeWorld()
    w.parent[C] = [A]
    with pytest.raises(rt.Refuse, match="0.3.0 missed"):
        run(m, ist(3, "12:05"), w, preflight=True)


def test_preflight_checks_second_release_of_the_day():
    # bug 13b
    w = FakeWorld()
    w.versions[B] = "9.9.9"
    with pytest.raises(rt.Refuse, match="says '9.9.9'"):
        run(TRAIN, ist(2, "12:05"), w, preflight=True)


def test_staging_must_be_private():
    w = FakeWorld()
    w.private = False
    with pytest.raises(rt.Refuse, match="not a private repo"):
        run(TRAIN, ist(2, "18:45"), w)


def test_public_output_names_no_future_version(tmp_path, monkeypatch, capsys):
    # bug 11: a scheduled (non-dry) run that isn't due says nothing about what's next.
    for k in ("GITHUB_REPOSITORY", "GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY", "STAGING_REPO"):
        monkeypatch.delenv(k, raising=False)
    p = tmp_path / "m.json"
    p.write_text(json.dumps(TRAIN))
    w = FakeWorld()
    monkeypatch.setattr(rt, "World", lambda *a, **k: w)
    # A fixed "now" before the first slot, never the real clock (woqsi/ops#128): a non-dry run
    # takes no --now, and with the real clock this case turned into a missed-slot refusal.
    monkeypatch.setattr(rt, "parse_now", lambda raw: ist(0, "12:00"))
    h = rt.sha256_file(str(p))
    assert rt.main(["plan", "--manifest", str(p), "--d0", "2026-12-11", "--approved-sha256", h]) == 0
    out = capsys.readouterr().out
    assert "0.3.0" not in out and "2026-12" not in out


# ---- QA verification round: N1, N5, hold

def test_commit_on_main_after_a_release_does_not_deadlock():
    # N1: 0.3.0 is out (main = A); then M2 lands on public main. 0.3.1 re-cut onto M2 must pass.
    w = FakeWorld()
    w.release("0.3.0", A)
    M2 = "5" * 40
    w.versions[M2] = "0.3.0"
    w.chain = [OLD, A, M2, B, C]
    w.main = M2
    w.parent[B] = [M2]
    p = run(TRAIN, ist(2, "19:00"), w)
    assert p.action == "release" and p.entry.version == "0.3.1"


def test_unreleased_pair_still_chains():
    # Before 0.3.0 is out, 0.3.1 must sit on 0.3.0's staged commit, not beside it on main.
    w = FakeWorld()
    w.parent[B] = [OLD]
    with pytest.raises(rt.Refuse, match="exactly one commit on top"):
        run(TRAIN, ist(2, "12:05"), w, preflight=True)


def test_preflight_lists_every_version_checked():
    # N3: the workflow verifies files and notes for each of these.
    p = run(TRAIN, ist(2, "12:05"), preflight=True)
    assert p.versions == ("0.3.0", "0.3.1")


def test_prerelease_on_index_counts_as_newer():
    # N5: no crash; 0.4.0rc1 is treated as 0.4.0, so 0.3.0 would ship after it: refuse.
    w = FakeWorld()
    w.pypi.add("0.4.0rc1")
    with pytest.raises(rt.Refuse, match="already on the index"):
        run(TRAIN, ist(2, "18:45"), w)


def test_unparseable_index_version_refuses_cleanly():
    w = FakeWorld()
    w.pypi.add("banana")
    with pytest.raises(rt.Refuse, match="not X.Y.Z-based"):
        run(TRAIN, ist(2, "18:45"), w)


def test_day_zero_refused():
    with pytest.raises(rt.Refuse, match="from 1"):
        rt.parse_manifest(json.dumps(manifest(entry("0.3.0", A, GA, 0))))


def test_whitespace_hold_pauses(tmp_path, monkeypatch, capsys):
    for k in ("GITHUB_REPOSITORY", "GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY", "STAGING_REPO"):
        monkeypatch.delenv(k, raising=False)
    p = tmp_path / "m.json"
    p.write_text(json.dumps(TRAIN))
    monkeypatch.setattr(rt, "World", lambda *a, **k: FakeWorld())
    h = rt.sha256_file(str(p))
    assert rt.main(["plan", "--manifest", str(p), "--d0", "2026-12-11", "--approved-sha256", h, "--hold", " ",
                    "--dry-run", "--now", "2026-12-13T18:45:00+05:30"]) == 0
    assert "paused" in capsys.readouterr().out


def test_cli_recut(repo, capsys, monkeypatch):
    monkeypatch.delenv("GITHUB_REPOSITORY", raising=False)
    r, base, gated = repo
    assert rt.main(["recut", "--base", base, "--gated", gated, "--version", "0.2.0", "--package", "x"]) == 0
    staged = capsys.readouterr().out.strip()
    assert _git(r, "rev-list", "--parents", "-n", "1", staged).split()[1:] == [base]
    assert rt.main(["recut", "--base", "abc", "--gated", gated, "--version", "0.2.0", "--package", "x"]) == 1


def test_cli_has_every_subcommand():
    for cmd in ("plan", "check-approved", "check-staged", "fetch-files", "recut", "hashes"):
        with pytest.raises(SystemExit) as e:
            rt.main([cmd, "--help"])
        assert e.value.code == 0


def test_versions_go_to_a_file_not_step_env(tmp_path, monkeypatch, capsys):
    # N6: the workflow reads today's versions from this file, so no step env names them.
    for k in ("GITHUB_REPOSITORY", "GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY", "STAGING_REPO"):
        monkeypatch.delenv(k, raising=False)
    p = tmp_path / "m.json"
    p.write_text(json.dumps(TRAIN))
    monkeypatch.setattr(rt, "World", lambda *a, **k: FakeWorld())
    out = tmp_path / "versions"
    h = rt.sha256_file(str(p))
    assert rt.main(["plan", "--manifest", str(p), "--d0", "2026-12-11", "--approved-sha256", h, "--preflight",
                    "--dry-run", "--now", "2026-12-13T12:05:00+05:30", "--versions-out", str(out)]) == 0
    assert out.read_text() == "0.3.0 0.3.1"


def test_quiet_refusal_names_no_version(tmp_path, monkeypatch, capsys):
    # N8: a red scheduled preflight in a public repo doesn't name the version.
    for k in ("GITHUB_REPOSITORY", "GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY", "STAGING_REPO"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("RELEASE_TRAIN_QUIET", "1")
    p = tmp_path / "m.json"
    p.write_text(json.dumps(TRAIN))
    w = FakeWorld()
    del w.staged["staged/v0.3.0"]
    d0 = D0
    # 12:05 on D+2, 0.3.0's day, never the real clock (woqsi/ops#128): after 19:25 IST the real
    # clock made this a missed-slot refusal instead of the missing staged tag it tests.
    monkeypatch.setattr(rt, "parse_now", lambda raw: ist(2, "12:05"))
    monkeypatch.setattr(rt, "World", lambda *a, **k: w)
    h = rt.sha256_file(str(p))
    assert rt.main(["plan", "--manifest", str(p), "--d0", d0.isoformat(), "--approved-sha256", h, "--preflight"]) == 1
    err = capsys.readouterr().err
    assert "REFUSED" in err and "0.3.0" not in err and "staged" not in err
    monkeypatch.delenv("RELEASE_TRAIN_QUIET")
    assert rt.main(["plan", "--manifest", str(p), "--d0", d0.isoformat(), "--approved-sha256", h, "--preflight"]) == 1
    err = capsys.readouterr().err
    assert "0.3.0" in err and "has no tag staged/v0.3.0" in err  # without the switch, the reason is shown
