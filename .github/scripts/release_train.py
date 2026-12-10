#!/usr/bin/env python3
"""Release train, v2.1 (woqsi/ops#113): stage privately ahead, publish on schedule.

Ahead of the day, in the private staging repo: the release commit (tag staged/vX.Y.Z; one commit
on top of public main or the previous release, carrying the gated commit's code and its parent's
.github), CI green on that exact commit, and a private release on that tag with the final notes
and the built wheel and sdist. The manifest (branch "train") pins all of it, and Akhil approves
the manifest's SHA-256. On the day, the scheduled step only checks and publishes: no build, no tests.

Subcommands:
  plan            decide whether one release is due (or, --preflight, check today's); refuse on any mismatch
  check-approved  is the manifest exactly the approved one
  check-staged    (staging side) check a staged commit before Stage builds it
  fetch-files     download the staging release's files and notes, and verify them against the manifest
  recut           make a staged commit: the gated code tree plus the base's .github, one parent (base)
  hashes          print SHA-256 of files, for the manifest

Stdlib only.
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile

IST = dt.timezone(dt.timedelta(hours=5, minutes=30), "IST")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
HASH_RE = re.compile(r"^[0-9a-f]{64}$")
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
TIME_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
GATE_RE = re.compile(r"^https://github\.com/woqsi/ops/issues/\d+(#issuecomment-\d+)?$")
REPO_RE = re.compile(r"^woqsi/[a-z0-9][a-z0-9-]*$")
PYPI_BASES = {"pypi": "https://pypi.org", "testpypi": "https://test.pypi.org"}
# Akhil's rule (10 Dec): real names are never used early. Staging never uses them; the
# sandbox never uploads under them.
REAL_TOOLS = ("judgeproof", "botcage", "trumanflow", "columbug")
SANDBOX_REPO = "woqsi/release-train-sandbox"
SANDBOX_STAGING = "woqsi/release-train-sandbox-staging"
SANDBOX_PACKAGE = "woq-release-train-sandbox"
ALLOWED_MOVE_TAGS = {"v0"}
FORBIDDEN_NOTE_MARKERS = ("VERIFY-AT-GATE", "MCPTOOL", "LAUNCHDATE", "pending gate", "unreleased")
FORBIDDEN_NOTE_WORDS = re.compile(r"\b(TODO|TBD|XXX|FIXME)\b", re.I)
# Links into a repo must pin a release tag, never a raw commit or a branch that moves.
REPO_LINK = re.compile(r"github\.com/woqsi/[\w.-]+/(?:blob|tree|commit|raw)/([^/\s)\]]+)")
MAX_DAY = 60


class Refuse(Exception):
    """A check failed: nothing may become public. The run goes red."""


def _vkey(v: str) -> tuple[int, ...]:
    """X.Y.Z as numbers. A pre-release or post-release on the index (0.4.0rc1) counts as its X.Y.Z,
    which is the cautious reading for the "newer version is already out" check."""
    m = re.match(r"^(\d+)\.(\d+)\.(\d+)", v)
    if not m:
        raise Refuse(f"version {v!r} is not X.Y.Z-based; a human must look")
    return tuple(int(x) for x in m.groups())


# ---------------------------------------------------------------- manifest

@dataclasses.dataclass(frozen=True)
class Entry:
    version: str
    commit: str
    gated_commit: str
    gate: str
    day: int
    not_before: str
    wheel_sha256: str
    sdist_sha256: str
    notes_sha256: str
    move_tags: tuple[str, ...]

    @property
    def tag(self) -> str:
        return f"v{self.version}"

    @property
    def staged_tag(self) -> str:
        return f"staged/v{self.version}"

    def slot(self, d0: dt.date) -> dt.datetime:
        h, m = (int(x) for x in self.not_before.split(":"))
        day = d0 + dt.timedelta(days=self.day)
        return dt.datetime(day.year, day.month, day.day, h, m, tzinfo=IST)


@dataclasses.dataclass(frozen=True)
class Manifest:
    package: str
    version_file: str
    public_repo: str
    staging_repo: str
    window_minutes: int
    d0_version: str
    releases: tuple[Entry, ...]

    def files(self, e: Entry) -> dict[str, str]:
        name = self.package.replace("-", "_")
        return {f"{name}-{e.version}-py3-none-any.whl": e.wheel_sha256, f"{name}-{e.version}.tar.gz": e.sdist_sha256}


def check_names(public_repo: str, staging_repo: str, package: str, index: str = "pypi") -> None:
    """Akhil's hard rule: staging never uses a real name; the sandbox never touches a real package."""
    for r in (public_repo, staging_repo):
        if not REPO_RE.fullmatch(r):
            raise Refuse(f"repo {r!r} must look like woqsi/<name>")
    if SANDBOX_REPO in (public_repo, staging_repo) or SANDBOX_STAGING in (public_repo, staging_repo):
        if (public_repo, staging_repo) != (SANDBOX_REPO, SANDBOX_STAGING):
            raise Refuse(f"the sandbox pair is exactly {SANDBOX_REPO} staged from {SANDBOX_STAGING}")
        if package != SANDBOX_PACKAGE:
            raise Refuse(f"the sandbox may only release the dummy package {SANDBOX_PACKAGE!r}")
        if index != "testpypi":
            raise Refuse("the sandbox may only upload to TestPyPI")
        return
    tool = public_repo.split("/")[1]
    if tool not in REAL_TOOLS:
        raise Refuse(f"public repo {public_repo!r} is not one of the tools {REAL_TOOLS}")
    if package != tool:
        raise Refuse(f"package {package!r} must match the public repo {public_repo!r}")
    if staging_repo != f"{public_repo}-staging":
        raise Refuse(f"staging repo must be {public_repo}-staging, got {staging_repo!r}")
    if index != "pypi":
        raise Refuse(f"real packages go to PyPI only, never {index!r} (no name reservations elsewhere)")


def parse_manifest(raw: str) -> Manifest:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise Refuse(f"manifest is not valid JSON: {e}") from None
    if not isinstance(data, dict):
        raise Refuse("manifest must be a JSON object")
    top = {"package", "version_file", "public_repo", "staging_repo", "window_minutes", "d0_version", "releases",
           "$comment"}
    if set(data) - top:
        raise Refuse(f"manifest has unknown keys: {sorted(set(data) - top)}")
    pkg = data.get("package")
    if not isinstance(pkg, str) or not re.fullmatch(r"[a-z][a-z0-9-]*", pkg):
        raise Refuse("manifest 'package' must be a lowercase PyPI name")
    vfile = data.get("version_file")
    if not isinstance(vfile, str) or ".." in vfile or vfile.startswith("/") or not vfile:
        raise Refuse("manifest 'version_file' must be a relative path inside the repo")
    pub, stg = data.get("public_repo"), data.get("staging_repo")
    if not isinstance(pub, str) or not isinstance(stg, str):
        raise Refuse("manifest needs 'public_repo' and 'staging_repo'")
    window = data.get("window_minutes")
    if not isinstance(window, int) or isinstance(window, bool) or not 10 <= window <= 360:
        raise Refuse("manifest 'window_minutes' must be an integer from 10 to 360")
    d0v = data.get("d0_version")
    if not isinstance(d0v, str) or not VERSION_RE.fullmatch(d0v):
        raise Refuse("manifest 'd0_version' must be the version released on D0, like 0.2.0")
    rels = data.get("releases")
    if not isinstance(rels, list):
        raise Refuse("manifest 'releases' must be a list")
    keys = {"version", "commit", "gated_commit", "gate", "day", "not_before", "sha256", "move_tags"}
    entries: list[Entry] = []
    for i, r in enumerate(rels):
        w = f"releases[{i}]"
        if not isinstance(r, dict):
            raise Refuse(f"{w} must be an object")
        if set(r) - keys:
            raise Refuse(f"{w} has unknown keys: {sorted(set(r) - keys)}")
        v, c, g, gate = r.get("version"), r.get("commit"), r.get("gated_commit"), r.get("gate")
        d, nb, sha, mt = r.get("day"), r.get("not_before"), r.get("sha256"), r.get("move_tags", [])
        if not isinstance(v, str) or not VERSION_RE.fullmatch(v):
            raise Refuse(f"{w}.version must look like 1.2.3, got {v!r}")
        if _vkey(v) <= _vkey(d0v):
            raise Refuse(f"{w}.version {v} must be newer than d0_version {d0v}")
        for name, val in (("commit", c), ("gated_commit", g)):
            if not isinstance(val, str) or not SHA_RE.fullmatch(val):
                raise Refuse(f"{w}.{name} must be a full 40-character lowercase SHA, got {val!r}")
        if not isinstance(gate, str) or not GATE_RE.fullmatch(gate):
            raise Refuse(f"{w}.gate must link the QA gate record (https://github.com/woqsi/ops/issues/N), got {gate!r}")
        if not isinstance(d, int) or isinstance(d, bool) or not 1 <= d <= MAX_DAY:
            raise Refuse(f"{w}.day must be an integer from 1 to {MAX_DAY} (D0 itself is released by hand), got {d!r}")
        if not isinstance(nb, str) or not TIME_RE.fullmatch(nb):
            raise Refuse(f"{w}.not_before must be HH:MM (IST), got {nb!r}")
        if sha is None:
            sha = {"wheel": "", "sdist": "", "notes": ""}  # allowed only until Stage has built the files
        elif not isinstance(sha, dict) or set(sha) != {"wheel", "sdist", "notes"} or not all(
                isinstance(x, str) and HASH_RE.fullmatch(x) for x in sha.values()):
            raise Refuse(f"{w}.sha256 must be {{'wheel', 'sdist', 'notes'}}, each 64 lowercase hex")
        if not isinstance(mt, list) or not all(isinstance(t, str) for t in mt) or set(mt) - ALLOWED_MOVE_TAGS:
            raise Refuse(f"{w}.move_tags may only contain {sorted(ALLOWED_MOVE_TAGS)}")
        entries.append(Entry(v, c, g, gate, d, nb, sha["wheel"], sha["sdist"], sha["notes"], tuple(mt)))
    versions = [e.version for e in entries]
    if len(set(versions)) != len(versions):
        raise Refuse("manifest lists a version twice")
    if versions != sorted(versions, key=_vkey):
        raise Refuse("manifest releases must be in ascending version order")
    if [(e.day, e.not_before) for e in entries] != sorted((e.day, e.not_before) for e in entries):
        raise Refuse("manifest releases must be in time order (day, then not_before)")
    if len({e.commit for e in entries}) != len(entries):
        raise Refuse("two releases share one staged commit")
    return Manifest(pkg, vfile, pub, stg, window, d0v, tuple(entries))


def parse_d0(raw: str | None) -> dt.date | None:
    if raw is None or not raw.strip():
        return None
    raw = raw.strip()
    if not DATE_RE.fullmatch(raw):
        raise Refuse(f"LAUNCH_D0 must be YYYY-MM-DD, got {raw!r}")
    try:
        return dt.date.fromisoformat(raw)
    except ValueError:
        raise Refuse(f"LAUNCH_D0 is not a real date: {raw!r}") from None


def parse_now(raw: str | None) -> dt.datetime:
    if not raw:
        return dt.datetime.now(dt.timezone.utc)
    try:
        t = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        raise Refuse(f"'now' must be an ISO time with an offset, got {raw!r}") from None
    if t.tzinfo is None:
        raise Refuse(f"'now' must carry a UTC offset, got {raw!r}")
    return t


def check_notes(text: str | None, where: str, version: str | None = None) -> None:
    if text is None or not text.strip():
        raise Refuse(f"{where}: release notes are missing or empty")
    for marker in FORBIDDEN_NOTE_MARKERS:
        if marker.lower() in text.lower():
            raise Refuse(f"{where}: release notes still contain {marker!r}")
    m = FORBIDDEN_NOTE_WORDS.search(text)
    if m:
        raise Refuse(f"{where}: release notes still contain {m.group(0)!r}")
    for line in text.splitlines():
        if re.match(r"(?i)\W*draft\b", line):
            raise Refuse(f"{where}: release notes still have a draft line: {line.strip()[:60]!r}")
    for ref in REPO_LINK.findall(text):
        if version is None or ref != f"v{version}":
            raise Refuse(f"{where}: a repo link points at {ref!r}; links must pin the release tag v{version}")


def read_version(text: str) -> str | None:
    m = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', text, re.M)
    return m.group(1) if m else None


# ---------------------------------------------------------------- world access

def _git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=check)


class World:
    """Everything the planner reads from outside. Tests replace it with a fake.

    The public repo is the 'origin' remote of the checkout. The staging repo is read with
    STAGING_TOKEN (read-only), fetched into refs/staging/*.
    """

    def __init__(self, m: Manifest, public_token: str | None, staging_token: str | None, pypi_base: str):
        self.m, self.public_token, self.staging_token, self.pypi_base = m, public_token, staging_token, pypi_base

    # -- git
    def _staging_args(self) -> list[str]:
        if not self.staging_token:
            return []
        basic = base64.b64encode(f"x-access-token:{self.staging_token}".encode()).decode()
        # An empty value first resets any header actions/checkout persisted, so only ours is sent.
        return ["-c", "http.https://github.com/.extraheader=", "-c", "http.extraheader=",
                "-c", f"http.https://github.com/.extraheader=AUTHORIZATION: basic {basic}"]

    def fetch_staging(self) -> None:
        """The staged tags. Gated commits come one at a time, by SHA, through ensure_commit."""
        url = f"https://github.com/{self.m.staging_repo}.git"
        r = _git(*self._staging_args(), "fetch", "--quiet", "--no-tags", url,
                 "+refs/tags/staged/*:refs/staging/staged/*", check=False)
        if r.returncode != 0:
            raise Refuse(f"could not fetch {self.m.staging_repo}: {r.stderr.strip()[:300]}")

    def ensure_commit(self, sha: str) -> None:
        """Fetch one gated commit by SHA, only when a check needs it (never for released entries)."""
        if self.commit_exists(sha):
            return
        url = f"https://github.com/{self.m.staging_repo}.git"
        r = _git(*self._staging_args(), "fetch", "--quiet", "--no-tags", url, sha, check=False)
        if r.returncode != 0:
            raise Refuse(f"could not fetch {sha[:7]} from {self.m.staging_repo}: {r.stderr.strip()[:300]}")

    def staged_tag_commit(self, e: Entry) -> str | None:
        r = _git("rev-parse", "--verify", "--quiet", f"refs/staging/{e.staged_tag}^{{commit}}", check=False)
        return r.stdout.strip() or None

    def commit_exists(self, sha: str) -> bool:
        return _git("cat-file", "-e", f"{sha}^{{commit}}", check=False).returncode == 0

    def parents(self, sha: str) -> list[str]:
        return _git("rev-list", "--parents", "-n", "1", sha).stdout.split()[1:]

    def same_outside_github(self, a: str, b: str) -> bool:
        return _git("diff", "--quiet", a, b, "--", ".", ":(exclude).github", check=False).returncode == 0

    def same_github(self, a: str, b: str) -> bool:
        return _git("diff", "--quiet", a, b, "--", ".github", check=False).returncode == 0

    def is_ancestor(self, a: str, b: str) -> bool:
        return _git("merge-base", "--is-ancestor", a, b, check=False).returncode == 0

    def public_main(self) -> str:
        return _git("rev-parse", "origin/main").stdout.strip()

    def file_at(self, sha: str, path: str) -> str | None:
        r = _git("show", f"{sha}:{path}", check=False)
        return r.stdout if r.returncode == 0 else None

    def public_tag_commit(self, tag: str) -> str | None:
        out = _git("ls-remote", "--tags", "origin", f"refs/tags/{tag}", f"refs/tags/{tag}^{{}}").stdout
        plain = peeled = None
        for line in out.splitlines():
            sha, ref = line.split("\t")
            if ref.endswith("^{}"):
                peeled = sha
            else:
                plain = sha
        return peeled or plain

    # -- http
    def _get(self, url: str, token: str | None) -> tuple[int, dict | None]:
        req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "release-train"})
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return 404, None
            raise Refuse(f"GET {url} failed: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            raise Refuse(f"GET {url} failed: {e}") from None

    def pypi_files(self, version: str) -> dict[str, str] | None:
        """None if the version isn't on the index; else {filename: sha256} of what is there."""
        code, data = self._get(f"{self.pypi_base}/pypi/{self.m.package}/{version}/json", None)
        if code != 200 or not data:
            return None
        return {u["filename"]: u.get("digests", {}).get("sha256", "") for u in data.get("urls", [])}

    def pypi_versions(self) -> list[str]:
        code, data = self._get(f"{self.pypi_base}/pypi/{self.m.package}/json", None)
        if code != 200 or not data:
            return []
        return [v for v, files in data.get("releases", {}).items() if files]

    def pypi_upload_date(self, version: str) -> dt.date | None:
        code, data = self._get(f"{self.pypi_base}/pypi/{self.m.package}/{version}/json", None)
        if code != 200 or not data:
            return None
        times = [u.get("upload_time_iso_8601") for u in data.get("urls", []) if u.get("upload_time_iso_8601")]
        if not times:
            return None
        return min(dt.datetime.fromisoformat(t.replace("Z", "+00:00")) for t in times).astimezone(IST).date()

    def release_published(self, tag: str) -> bool:
        # The tags endpoint returns published releases only, never drafts.
        return self._get(f"https://api.github.com/repos/{self.m.public_repo}/releases/tags/{tag}",
                         self.public_token)[0] == 200

    def staging_is_private(self) -> bool:
        code, data = self._get(f"https://api.github.com/repos/{self.m.staging_repo}", self.staging_token)
        return code == 200 and bool((data or {}).get("private"))

    def staging_ci_runs(self, sha: str) -> list[dict]:
        code, data = self._get(f"https://api.github.com/repos/{self.m.staging_repo}/actions/runs"
                               f"?head_sha={sha}&per_page=100", self.staging_token)
        runs = (data or {}).get("workflow_runs", [])
        return [r for r in runs if r.get("path", "").split("@")[0] == ".github/workflows/ci.yml"
                and r.get("event") in ("push", "workflow_dispatch")]


# ---------------------------------------------------------------- the planner

@dataclasses.dataclass
class Plan:
    action: str  # "none" | "release" | "preflight-ok"
    reason: str
    entry: Entry | None = None
    need_push: bool = False
    need_tag: bool = False
    need_pypi: bool = False
    need_release: bool = False
    move_tags: tuple[str, ...] = ()
    public_reason: str = ""  # what a non-dry run prints in public logs: no future versions or dates
    versions: tuple[str, ...] = ()  # preflight: every release checked today


def _tag_at_or_after(world: World, tag: str, commit: str) -> bool:
    cur = world.public_tag_commit(tag)
    return cur is not None and (cur == commit or world.is_ancestor(commit, cur))


def check_staged(m: Manifest, e: Entry, expected_parent: str | None, world: World, require_ci: bool = True) -> None:
    """The staged commit is exactly one commit on top of expected_parent (public main, or the previous
    staged release), carrying the gated commit's code and the parent's .github, byte for byte."""
    if not (e.wheel_sha256 and e.sdist_sha256 and e.notes_sha256):
        raise Refuse(f"{e.version} has no pinned sha256 for wheel, sdist and notes: run Stage, then pin them")
    staged = world.staged_tag_commit(e)
    if staged is None:
        raise Refuse(f"{m.staging_repo} has no tag {e.staged_tag}")
    if staged != e.commit:
        raise Refuse(f"{m.staging_repo} tag {e.staged_tag} is on {staged[:7]}, not the manifest's {e.commit[:7]}: "
                     "the staged commit moved")
    world.ensure_commit(e.gated_commit)  # only to compare trees; it is never pushed
    for sha in (e.commit, e.gated_commit):
        if not world.commit_exists(sha):
            raise Refuse(f"commit {sha} is not in the staging repo")
    ps = world.parents(e.commit)
    if len(ps) != 1:
        raise Refuse(f"{e.commit[:7]} must be a re-cut with exactly one parent, got {len(ps)}")
    if expected_parent is not None and ps[0] != expected_parent:
        raise Refuse(f"{e.commit[:7]}'s parent is {ps[0][:7]}, not {expected_parent[:7]}: a release is exactly one "
                     "commit on top of public main or the previous staged release")
    if not world.same_outside_github(e.gated_commit, e.commit):
        raise Refuse(f"{e.commit[:7]} differs from the gated {e.gated_commit[:7]} outside .github")
    if not world.same_github(ps[0], e.commit):
        raise Refuse(f"{e.commit[:7]}'s .github differs from its parent {ps[0][:7]}")
    src = world.file_at(e.commit, m.version_file)
    found = read_version(src) if src is not None else None
    if found != e.version:
        raise Refuse(f"{m.version_file} at {e.commit[:7]} says {found!r}, the manifest says {e.version!r}")
    if not require_ci:
        return
    runs = world.staging_ci_runs(e.commit)
    if not runs:
        raise Refuse(f"no CI run on {e.commit[:7]} in {m.staging_repo}: run Stage")
    latest = max(runs, key=lambda r: (r.get("created_at", ""), r.get("run_attempt", 0)))
    if latest.get("status") != "completed" or latest.get("conclusion") != "success":
        raise Refuse(f"latest staging CI on {e.commit[:7]} is {latest.get('status')}/{latest.get('conclusion')}: "
                     f"{latest.get('html_url')}")


@dataclasses.dataclass
class _State:
    on_main: bool
    tag_commit: str | None
    pypi: dict[str, str] | None
    published: bool
    move: tuple[str, ...]

    @property
    def started(self) -> bool:
        return self.on_main or self.tag_commit is not None or self.pypi is not None or self.published


def _state(m: Manifest, e: Entry, main: str, world: World, pretend: bool) -> _State:
    on_main = world.is_ancestor(e.commit, main) if world.commit_exists(e.commit) else False
    if pretend:  # rehearse as if nothing were on the index, tagged or released; main is what it is
        return _State(on_main, None, None, False, e.move_tags)
    st = _State(on_main, world.public_tag_commit(e.tag), world.pypi_files(e.version), world.release_published(e.tag),
                tuple(t for t in e.move_tags if not _tag_at_or_after(world, t, e.commit)))
    if st.tag_commit is not None and st.tag_commit != e.commit:
        raise Refuse(f"public tag {e.tag} is on {st.tag_commit[:7]}, not the staged {e.commit[:7]}")
    if st.pypi is not None:
        want = m.files(e)
        odd = {n: h for n, h in st.pypi.items() if want.get(n) != h}
        if odd:
            raise Refuse(f"{m.package} {e.version} on the index has files the manifest doesn't pin: {sorted(odd)}; "
                         "published outside the train, a human must look")
        if st.tag_commit is None:
            raise Refuse(f"{m.package} {e.version} is on the index but tag {e.tag} doesn't exist: "
                         "published outside the train; a human must look")
    return st


def _pypi_complete(m: Manifest, e: Entry, st: _State) -> bool:
    return st.pypi is not None and set(m.files(e)) <= set(st.pypi)


def _checks(m: Manifest, e: Entry, st: _State, expected_parent: str | None, main: str, newer_out: list[str],
            world: World) -> None:
    check_staged(m, e, None if st.on_main else expected_parent, world)
    newer = [v for v in newer_out if _vkey(v) > _vkey(e.version)]
    if newer:
        raise Refuse(f"{m.package} {max(newer, key=_vkey)} is already on the index; {e.version} would ship after a "
                     "newer version")
    if not st.on_main and not world.is_ancestor(main, e.commit):
        raise Refuse(f"public main {main[:7]} is not an ancestor of {e.commit[:7]}: publishing would not be a "
                     "fast-forward (something landed on main after staging; re-cut and re-stage)")
    for t in st.move:
        cur = world.public_tag_commit(t)
        if cur is not None and not world.is_ancestor(cur, e.commit):
            raise Refuse(f"moving {t} from {cur[:7]} to {e.commit[:7]} would move it sideways or backwards")


def plan(m: Manifest, d0: dt.date | None, now: dt.datetime, hold: bool, world: World,
         pretend_unpublished: bool = False, preflight: bool = False) -> Plan:
    """preflight: check all of today's releases now, as if their slots had come; publish nothing."""
    if hold:
        return Plan("none", "RELEASE_TRAIN_HOLD is set: the train is paused", public_reason="paused")
    if d0 is None:
        return Plan("none", "LAUNCH_D0 is not set: the train is not armed", public_reason="not armed")
    if not m.releases:
        return Plan("none", "the manifest lists no releases", public_reason="nothing to publish now")
    if not world.staging_is_private():
        raise Refuse(f"{m.staging_repo} is not a private repo this token can read")
    if not pretend_unpublished:
        shipped = world.pypi_upload_date(m.d0_version)
        if shipped is None:
            return Plan("none", f"waiting: D0's {m.package} {m.d0_version} is not on the index yet",
                        public_reason="waiting for D0's release")
        if shipped != d0:
            raise Refuse(f"LAUNCH_D0 is {d0.isoformat()} but {m.package} {m.d0_version} reached the index on "
                         f"{shipped.isoformat()} (IST): LAUNCH_D0 must be the day D0 actually shipped")
    window = dt.timedelta(minutes=m.window_minutes)
    world.fetch_staging()
    main = world.public_main()
    newer_out = [] if pretend_unpublished else world.pypi_versions()
    today = now.astimezone(IST).date()
    prev: Entry | None = None
    prev_out = True  # no previous release, or it is fully out: the next one sits on public main
    checked_today: list[Entry] = []
    for e in m.releases:
        slot = e.slot(d0)
        st = _state(m, e, main, world, pretend_unpublished)
        if st.on_main and st.tag_commit and _pypi_complete(m, e, st) and st.published and not st.move:
            prev, prev_out = e, True
            continue
        if not st.started and now > slot + window:
            raise Refuse(f"{m.package} {e.version} missed its slot {slot.isoformat()} (window {m.window_minutes} min); "
                         "it is never published late without a human")
        expected_parent = main if prev_out else prev.commit
        if preflight:
            if slot.date() > today:
                break
            _checks(m, e, st, expected_parent, main, newer_out, world)
            checked_today.append(e)
            prev, prev_out = e, False  # the next of today's releases builds on this one
            continue
        if now < slot:
            return Plan("none", f"next: {m.package} {e.version} at {slot.isoformat()}",
                        public_reason="nothing to publish now")
        _checks(m, e, st, expected_parent, main, newer_out, world)
        return Plan("release", f"{m.package} {e.version} is due (slot {slot.isoformat()})", e,
                    need_push=not st.on_main, need_tag=st.tag_commit is None, need_pypi=not _pypi_complete(m, e, st),
                    need_release=not st.published, move_tags=st.move, public_reason="a release is due")
    if preflight:
        if not checked_today:
            return Plan("none", "preflight: no release today", public_reason="preflight passed")
        vs = ", ".join(x.version for x in checked_today)
        return Plan("preflight-ok", f"preflight: {m.package} {vs} pass", checked_today[0],
                    public_reason="preflight passed", versions=tuple(x.version for x in checked_today))
    return Plan("none", "every release in the manifest is out", public_reason="nothing to publish now")


# ---------------------------------------------------------------- draft check

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wheel_version(path: str) -> str | None:
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if n.endswith(".dist-info/METADATA"):
                m = re.search(r"^Version: (\S+)$", z.read(n).decode("utf-8", "replace"), re.M)
                return m.group(1) if m else None
    return None


def check_for_stage(m: Manifest, version: str, notes: str | None, world: World) -> Entry:
    """Before building a draft: the same staged-commit checks as on the day, minus time and hashes."""
    e = next((x for x in m.releases if x.version == version), None)
    if e is None:
        raise Refuse(f"{version} is not in the manifest")
    check_notes(notes, f"release-notes/v{version}.md", version)
    world.fetch_staging()
    pinned = dataclasses.replace(e, wheel_sha256="x", sdist_sha256="x", notes_sha256="x")  # this run makes them
    # Staging never reads the public repo, so the parent rule (public main, or the previous unreleased
    # release) and the fast-forward are enforced by the public preflight and plan.
    check_staged(m, pinned, None, world, require_ci=False)
    return e


def verify_release_files(m: Manifest, e: Entry, releases: list[dict], dist: str) -> dict:
    """The staging release on staged/vX.Y.Z (the private "draft"): exactly one, with clean notes and
    exactly the pinned files, which match their SHA-256 and say the right version."""
    if not (e.wheel_sha256 and e.sdist_sha256 and e.notes_sha256):
        raise Refuse(f"{e.version} has no pinned sha256 in the manifest")
    mine = [r for r in releases if r.get("tag_name") == e.staged_tag]
    if len(mine) != 1:
        raise Refuse(f"expected exactly one staging release on {e.staged_tag}, found {len(mine)}")
    rel = mine[0]
    body = rel.get("body") or ""
    check_notes(body, f"staging release {e.staged_tag}", e.version)
    if not e.notes_sha256 or hashlib.sha256(body.encode("utf-8")).hexdigest() != e.notes_sha256:
        raise Refuse(f"the notes on {e.staged_tag} are not the ones Akhil approved (SHA-256 differs)")
    want = m.files(e)
    names = sorted(a.get("name", "") for a in rel.get("assets", []))
    if names != sorted(want):
        raise Refuse(f"staging release {e.staged_tag} must carry exactly {sorted(want)}, has {names}")
    on_disk = sorted(os.listdir(dist))
    if on_disk != sorted(want):
        raise Refuse(f"downloaded files {on_disk} are not exactly {sorted(want)}")
    for name, expected in want.items():
        got = sha256_file(os.path.join(dist, name))
        if got != expected:
            raise Refuse(f"{name}: SHA-256 {got} does not match the manifest's {expected}")
    wheel = next(n for n in want if n.endswith(".whl"))
    if wheel_version(os.path.join(dist, wheel)) != e.version:
        raise Refuse(f"{wheel} metadata does not say version {e.version}")
    return {"id": rel.get("id"), "body": rel.get("body")}


# ---------------------------------------------------------------- recut

def recut(base: str, gated: str, version: str, package: str) -> str:
    """Commit = gated's tree with base's .github, one parent (base). Author and committer Woq."""
    entries = []
    for line in _git("ls-tree", gated).stdout.splitlines():
        meta, name = line.split("\t", 1)
        if name != ".github":
            entries.append(line)
    gh = _git("ls-tree", base, ".github").stdout.strip()
    if gh:
        entries.append(gh)
    tree = subprocess.run(["git", "mktree"], input="\n".join(entries) + "\n", capture_output=True, text=True,
                          check=True).stdout.strip()
    env = dict(os.environ, GIT_AUTHOR_NAME="Woq", GIT_AUTHOR_EMAIL="hello@woq.si",
               GIT_COMMITTER_NAME="Woq", GIT_COMMITTER_EMAIL="hello@woq.si")
    msg = f"{package} {version}\n\nRelease {version}. Source matches {gated}.\n"
    return subprocess.run(["git", "commit-tree", tree, "-p", base, "-m", msg], capture_output=True,
                          text=True, check=True, env=env).stdout.strip()


# ---------------------------------------------------------------- CLI

def approved_ok(manifest_path: str, approved: str) -> bool | None:
    """None if no hash is approved; else whether the manifest file is exactly the approved one."""
    approved = approved.strip().lower()
    if not approved:
        return None
    if not HASH_RE.fullmatch(approved):
        raise Refuse("RELEASE_TRAIN_MANIFEST_SHA256 must be 64 hex characters")
    return sha256_file(manifest_path) == approved


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _download_asset(api_url: str, token: str | None) -> bytes:
    """A release asset: ask the API with the token, then follow the signed redirect WITHOUT it."""
    req = urllib.request.Request(api_url, headers={"Accept": "application/octet-stream",
                                                   "Authorization": f"Bearer {token}", "User-Agent": "release-train"})
    try:
        with urllib.request.build_opener(_NoRedirect).open(req, timeout=120) as resp:
            return resp.read()  # served directly, no redirect
    except urllib.error.HTTPError as e:
        if e.code not in (301, 302, 303, 307, 308) or not e.headers.get("Location"):
            raise Refuse(f"asset download failed: HTTP {e.code}") from None
        loc = e.headers["Location"]
    if not loc.startswith("https://"):
        raise Refuse("asset redirect is not https")
    with urllib.request.urlopen(urllib.request.Request(loc, headers={"User-Agent": "release-train"}), timeout=120) as r:
        return r.read()


def _out(pairs: dict, show: bool = True) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            for k, v in pairs.items():
                f.write(f"{k}={v}\n")
    if show:
        print(json.dumps(pairs, indent=2))


def _summary(text: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


def _index() -> str:
    index = (os.environ.get("PYPI_INDEX") or "pypi").strip()
    if index not in PYPI_BASES:
        raise Refuse(f"PYPI_INDEX must be one of {sorted(PYPI_BASES)}, got {index!r}")
    return index


def _load(path: str, repo_env: str | None, side: str = "public") -> Manifest:
    with open(path, encoding="utf-8") as f:
        m = parse_manifest(f.read())
    check_names(m.public_repo, m.staging_repo, m.package, _index())
    expected = m.public_repo if side == "public" else m.staging_repo
    if repo_env is not None and repo_env != expected:
        raise Refuse(f"this workflow runs in {repo_env!r} but the manifest's {side} repo is {expected!r}")
    staging_env = os.environ.get("STAGING_REPO")
    if staging_env and staging_env != m.staging_repo:
        raise Refuse(f"the manifest was read from {staging_env!r} but names {m.staging_repo!r}")
    return m


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--manifest", required=True)
    p.add_argument("--d0", default=os.environ.get("LAUNCH_D0", ""))
    p.add_argument("--now", default="")
    p.add_argument("--hold", default=os.environ.get("RELEASE_TRAIN_HOLD", ""))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--pretend-unpublished", action="store_true")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--versions-out", default="", help="write the versions to check here (kept out of step env)")
    p.add_argument("--approved-sha256", default=os.environ.get("RELEASE_TRAIN_MANIFEST_SHA256", ""))
    r = sub.add_parser("recut")
    r.add_argument("--base", required=True)
    r.add_argument("--gated", required=True)
    r.add_argument("--version", required=True)
    r.add_argument("--package", required=True)
    ca = sub.add_parser("check-approved")
    ca.add_argument("--manifest", required=True)
    ca.add_argument("--approved-sha256", default=os.environ.get("RELEASE_TRAIN_MANIFEST_SHA256", ""))
    c = sub.add_parser("check-staged")
    c.add_argument("--manifest", required=True)
    c.add_argument("--version", required=True)
    c.add_argument("--notes", required=True)
    f = sub.add_parser("fetch-files", help="download the staging release's files and notes, and verify them")
    f.add_argument("--manifest", required=True)
    f.add_argument("--version", required=True)
    f.add_argument("--dist", required=True)
    f.add_argument("--notes-out", required=True)
    h = sub.add_parser("hashes")
    h.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    repo_env = os.environ.get("GITHUB_REPOSITORY")
    try:
        if a.cmd == "plan":
            if not a.dry_run and (a.now or a.pretend_unpublished):
                raise Refuse("--now and --pretend-unpublished are for dry runs only")
            m = _load(a.manifest, repo_env)
            ok = approved_ok(a.manifest, a.approved_sha256)
            if ok is None:
                pl = Plan("none", "RELEASE_TRAIN_MANIFEST_SHA256 is not set: no manifest has been approved",
                          public_reason="not armed")
            elif not ok:
                raise Refuse("the staging manifest is not the approved one (its SHA-256 differs): it changed after "
                             "approval")
            else:
                world = World(m, os.environ.get("GH_TOKEN"), os.environ.get("STAGING_TOKEN"), PYPI_BASES[_index()])
                pl = plan(m, parse_d0(a.d0), parse_now(a.now), a.hold != "", world, a.pretend_unpublished,
                          preflight=a.preflight)
            e = pl.entry
            files = m.files(e) if e else {}
            # Public logs: a dry run may say everything; a scheduled run never names a future version or date.
            said = pl.reason if a.dry_run or pl.action == "release" else (pl.public_reason or pl.action)
            print(f"{'DRY RUN: ' if a.dry_run else ''}{said}")
            _summary(f"### Release train\n\n{'DRY RUN: ' if a.dry_run else ''}{said}")
            if a.versions_out:
                with open(a.versions_out, "w", encoding="utf-8") as fh:
                    fh.write(" ".join(pl.versions) or (e.version if e else ""))
            _out({"action": pl.action, "reason": said, "package": m.package,
                  "version": e.version if e else "", "commit": e.commit if e else "", "tag": e.tag if e else "",
                  "need_push": str(pl.need_push).lower(), "need_tag": str(pl.need_tag).lower(),
                  "need_pypi": str(pl.need_pypi).lower(), "need_release": str(pl.need_release).lower(),
                  "move_tags": " ".join(pl.move_tags), "files": " ".join(sorted(files)),
                  "versions": " ".join(pl.versions) or (e.version if e else "")},
                 show=a.dry_run)
        elif a.cmd == "recut":
            for x in (a.base, a.gated):
                if not SHA_RE.fullmatch(x):
                    raise Refuse(f"{x!r} is not a full SHA")
            if not VERSION_RE.fullmatch(a.version):
                raise Refuse(f"version {a.version!r} is not X.Y.Z")
            print(recut(a.base, a.gated, a.version, a.package))
        elif a.cmd == "check-approved":
            if not approved_ok(a.manifest, a.approved_sha256):
                raise Refuse("the staging manifest is not the approved one")
            print("the manifest is the approved one")
        elif a.cmd == "check-staged":
            m = _load(a.manifest, repo_env, side="staging")
            world = World(m, os.environ.get("GH_TOKEN"), os.environ.get("STAGING_TOKEN"), PYPI_BASES[_index()])
            try:
                with open(a.notes, encoding="utf-8") as f:
                    notes = f.read()
            except FileNotFoundError:
                notes = None
            e = check_for_stage(m, a.version, notes, world)
            _out({"commit": e.commit, "package": m.package, "tag": e.tag})
        elif a.cmd == "fetch-files":
            m = _load(a.manifest, repo_env)
            e = next((x for x in m.releases if x.version == a.version), None)
            if e is None:
                raise Refuse(f"{a.version} is not in the manifest")
            token = os.environ.get("STAGING_TOKEN")
            world = World(m, None, token, PYPI_BASES[_index()])
            code, rels = world._get(f"https://api.github.com/repos/{m.staging_repo}/releases?per_page=100", token)
            if code != 200 or not isinstance(rels, list):
                raise Refuse(f"could not list releases in {m.staging_repo} (HTTP {code})")
            os.makedirs(a.dist, exist_ok=True)
            if os.listdir(a.dist):
                raise Refuse(f"{a.dist} is not empty")
            want = m.files(e)
            for rel in rels:
                if rel.get("tag_name") != e.staged_tag:
                    continue
                for asset in rel.get("assets", []):
                    name = asset.get("name", "")
                    if name not in want:
                        continue  # verify_release_files refuses extras by name
                    data = _download_asset(asset["url"], token)
                    with open(os.path.join(a.dist, name), "wb") as out:
                        out.write(data)
            info = verify_release_files(m, e, rels, a.dist)
            with open(a.notes_out, "w", encoding="utf-8") as fh:
                fh.write(info["body"])
            print("the staged files and notes match the approved manifest")
        elif a.cmd == "hashes":
            for path in a.files:
                print(f"{sha256_file(path)}  {os.path.basename(path)}")
    except Refuse as e:
        # Scheduled runs in a public repo set RELEASE_TRAIN_QUIET=1: a refusal there says only that it
        # refused, never which version (N8). Details: run the same command locally.
        quiet = os.environ.get("RELEASE_TRAIN_QUIET") == "1" and not getattr(a, "dry_run", False)
        msg = "REFUSED (details withheld from this public log; run the planner locally)" if quiet else f"REFUSED: {e}"
        print(msg, file=sys.stderr)
        _summary(f"### Release train: refused\n\n{msg}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
