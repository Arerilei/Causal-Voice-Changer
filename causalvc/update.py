"""Checking GitHub for a newer release, downloading it, and handing it to scripts/apply_update.py.

Shared by the realtime engine and the trainer: each owns one ``Updater`` and reports its
progress through ``emit("update", snapshot)``. Nothing here imports torch, so it works even
when the rest of the project fails to start (an update may be what fixes that).

A release is the whole project folder (see .github/workflows/app-builds.yml), so an update
copies the new files over this folder, keeping everything the user made or installed.
The only things sent to GitHub are anonymous requests for the published releases.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
REPO = os.environ.get("CAUSALVC_UPDATE_REPO", "mojowozo/Causal-Voice-Changer")
API = os.environ.get("CAUSALVC_UPDATE_API", "https://api.github.com")
SETTINGS = ROOT / "update-settings.json"
WORK = ROOT / ".update"  # downloads, the unpacked release, the installer's log
FAILED = WORK / "failed.json"  # written by apply_update.py when it could not install
TIMEOUT = 10
NOTES_CHARS = 2000
HISTORY = 10  # earlier releases whose notes the update window offers under the new one's
DEFAULTS = {"check_at_launch": True, "skipped": ""}


def asset_suffix(platform: str = sys.platform) -> str | None:
    """The release download for this system, by the end of its name."""
    if platform.startswith("win"):
        return "-windows-x64.zip"
    if platform.startswith("linux"):
        return "-linux-x86_64.tar.gz"
    return None


def parse_version(text: str) -> tuple[int, int, int, int] | None:
    m = re.match(r"^v?(\d+)\.(\d+)(?:\.(\d+))?(?:\.(\d+))?", (text or "").strip())
    return (int(m[1]), int(m[2]), int(m[3] or 0), int(m[4] or 0)) if m else None


def is_newer(candidate: str, current: str) -> bool:
    new, old = parse_version(candidate), parse_version(current)
    return new is not None and (old is None or new > old)


def is_git_checkout(root: Path = ROOT) -> bool:
    return (root / ".git").exists()


def current_version(root: Path = ROOT) -> str:
    """The release this folder is: the VERSION file a release download carries, or in a git
    checkout the newest tag reachable from what is checked out (VERSION may lag behind there)."""
    if is_git_checkout(root):
        try:
            tag = subprocess.run(["git", "describe", "--tags", "--abbrev=0"], cwd=root, capture_output=True,
                                 text=True, timeout=5).stdout.strip()
            if parse_version(tag):
                return tag
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        return (root / "VERSION").read_text(encoding="utf-8").strip() or "unknown"
    except OSError:
        return "unknown"


def load_settings(path: Path = SETTINGS) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    out = dict(DEFAULTS)
    if isinstance(data.get("check_at_launch"), bool):
        out["check_at_launch"] = data["check_at_launch"]
    if isinstance(data.get("skipped"), str):
        out["skipped"] = data["skipped"]
    return out


def save_settings(settings: dict, path: Path = SETTINGS) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _get(url: str, accept: str = "application/vnd.github+json"):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "causalvc", "Accept": accept}),
                                  timeout=TIMEOUT)


def notes_text(markdown: str) -> str:
    """Release notes (GitHub Markdown) as the plain lines the windows lay out (`note_line` in update.rs,
    `NoteLine` in Updates.cs): "# " starts a heading of any size, "• " or a number a list item, and two
    spaces of indent are one level of nesting. Links keep their text, and **bold**, *italics*, _italics_
    and `code` lose their marks."""
    lines, nesting = [], []  # nesting: the indents of the list items this line is inside
    for line in markdown.replace("\r\n", "\n").split("\n"):
        line = line.expandtabs(4).rstrip()
        body = line.lstrip()
        indent = len(line) - len(body)
        if not body or re.fullmatch(r"(?:[-*_]\s*){3,}", body):  # blank, or a horizontal rule
            lines.append("")
            continue
        heading = re.match(r"#{1,6}\s+(.*?)\s*#*$", body)
        item = re.match(r"([-*+•]|\d{1,3}[.)])\s+(.*)", body)
        if heading:
            nesting.clear()
            start, body = "# ", heading.group(1)
        elif item:
            while nesting and nesting[-1] >= indent:
                nesting.pop()
            start = "  " * len(nesting) + ("• " if item.group(1) in "-*+•" else item.group(1) + " ")
            nesting.append(indent)
            body = item.group(2)
        else:
            if not indent:
                nesting.clear()
            start = "  " * len(nesting)  # more of the item above
        body = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", body)  # [text](url) and images
        body = re.sub(r"(\*\*|__)(.+?)\1", r"\2", body)
        body = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\1", body)
        body = re.sub(r"(?<![\w`])_(?!\s)([^`]+?)(?<!\s)_(?![\w`])", r"\1", body)  # not inside snake_case
        body = re.sub(r"`([^`]*)`", r"\1", body)
        lines.append(start + body)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip("\n")


def release_info(data: dict, suffix: str | None = None) -> dict:
    """What we need from GitHub's release JSON; ``asset`` is None when there is no download for this system."""
    suffix = asset_suffix() if suffix is None else suffix
    asset = None
    for a in data.get("assets") or []:
        if suffix and isinstance(a.get("name"), str) and a["name"].endswith(suffix):
            digest = a.get("digest") or ""
            asset = {"name": a["name"], "url": a.get("browser_download_url"), "size": int(a.get("size") or 0),
                     "sha256": digest[7:] if digest.startswith("sha256:") else ""}
            break
    return {"version": data.get("tag_name") or "", "name": data.get("name") or "", "notes": release_notes(data),
            "url": data.get("html_url") or f"https://github.com/{REPO}/releases", "asset": asset}


def release_notes(data: dict, limit: int | None = NOTES_CHARS) -> str:
    """One release's notes as notes_text has them, cut to ``limit`` characters at a line break (None: whole)."""
    notes = notes_text(data.get("body") or "")
    if limit is not None and len(notes) > limit:
        notes = notes[:limit].rsplit("\n", 1)[0] + "\n…"
    return notes


def published(releases: list) -> list[dict]:
    """GitHub's releases that have a version, newest first, without drafts and pre-releases."""
    found = [r for r in releases if isinstance(r, dict) and not r.get("draft") and not r.get("prerelease")
             and isinstance(r.get("tag_name"), str) and parse_version(r["tag_name"])]
    return sorted(found, key=lambda r: parse_version(r["tag_name"]), reverse=True)


def past_release(data: dict, limit: int | None = NOTES_CHARS) -> dict:
    """A release as the windows list it: version, date (YYYY-MM-DD) and notes."""
    return {"version": data["tag_name"], "date": str(data.get("published_at") or "")[:10], "notes": release_notes(data, limit)}


def history_info(releases: list, newest: str, count: int = HISTORY) -> list[dict]:
    """The published releases older than ``newest``, newest first."""
    return [past_release(r) for r in published(releases) if is_newer(newest, r["tag_name"])][:count]


def patch_notes_info(releases: list, current: str) -> list[dict]:
    """The installed release and every one before it, newest first, with their whole notes (all the
    published releases when the installed version isn't known)."""
    return [past_release(r, None) for r in published(releases)
            if parse_version(current) is None or not is_newer(r["tag_name"], current)]


def latest() -> dict:
    """The newest published release (drafts and pre-releases are never offered)."""
    with _get(f"{API}/repos/{REPO}/releases/latest") as r:
        return release_info(json.loads(r.read().decode("utf-8")))


def history(newest: str) -> list[dict]:
    """The notes of the releases before ``newest``, for the update window."""
    with _get(f"{API}/repos/{REPO}/releases?per_page={HISTORY + 5}") as r:  # a few spare for pre-releases
        return history_info(json.loads(r.read().decode("utf-8")), newest)


def patch_notes(current: str) -> list[dict]:
    """The notes of the installed release and the ones before it, for View patch notes on the About page."""
    with _get(f"{API}/repos/{REPO}/releases?per_page=100") as r:  # the most GitHub sends at once
        return patch_notes_info(json.loads(r.read().decode("utf-8")), current)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(asset: dict, dest_dir: Path, progress=lambda done, total: None) -> Path:
    """Fetch a release download through a .part file and check its size and checksum."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / asset["name"]
    part = dest.with_name(dest.name + ".part")
    with _get(asset["url"], accept="application/octet-stream") as r, open(part, "wb") as f:
        total, got = int(r.headers.get("Content-Length") or asset.get("size") or 0), 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            got += len(chunk)
            progress(got, total)
    if asset.get("size") and part.stat().st_size != asset["size"]:
        part.unlink()
        raise RuntimeError("The download was incomplete. Try again.")
    if asset.get("sha256") and sha256(part) != asset["sha256"]:
        part.unlink()
        raise RuntimeError("The download does not match the release's checksum. Try again.")
    part.replace(dest)
    return dest


def _safe_member(name: str) -> bool:
    p = PurePosixPath(name.replace("\\", "/"))
    return bool(name) and not p.is_absolute() and ".." not in p.parts and not re.match(r"^[A-Za-z]:", name)


def unpack(archive: Path, dest: Path) -> Path:
    """Extract a release archive into ``dest`` and return the project folder inside it.
    Refuses archives with paths that would land outside ``dest``."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            bad = [n for n in z.namelist() if not _safe_member(n)]
            if bad:
                raise RuntimeError(f"The download holds an unsafe path ({bad[0]}); nothing was installed.")
            z.extractall(dest)
    else:
        with tarfile.open(archive) as t:
            bad = [m.name for m in t.getmembers() if not _safe_member(m.name) or m.issym() or m.islnk() or m.isdev()]
            if bad:
                raise RuntimeError(f"The download holds an unsafe path ({bad[0]}); nothing was installed.")
            t.extractall(dest, filter="data")
    entries = [p for p in dest.iterdir()]
    top = entries[0] if len(entries) == 1 and entries[0].is_dir() else dest
    if not (top / "run-realtime.sh").is_file():
        raise RuntimeError("The download is not a Causal Voice Changer release; nothing was installed.")
    return top


def launcher(app: str, root: Path = ROOT, platform: str = sys.platform) -> Path:
    name = {"realtime": "run-realtime", "training": "run-training"}[app]
    return root / (name + (".bat" if platform.startswith("win") else ".sh"))


def start_installer(staged: Path, app: str, wait_pids: list[int], root: Path = ROOT) -> None:
    work = root / WORK.name
    """Start scripts/apply_update.py on its own, from a copy outside the files it replaces;
    it waits for ``wait_pids`` to exit, installs ``staged`` over ``root`` and starts ``app`` again."""
    work.mkdir(exist_ok=True)
    script = work / "apply_update.py"
    shutil.copy2(staged / "scripts" / "apply_update.py", script)  # the new release's installer
    args = [sys.executable, "-I", str(script), "--root", str(root), "--staged", str(staged), "--app", app,
            "--wait", ",".join(str(p) for p in wait_pids)]
    log = open(work / "last-update.log", "w", encoding="utf-8")
    kw = dict(cwd=str(work), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, close_fds=True)
    if sys.platform.startswith("win"):
        kw["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:
        kw["start_new_session"] = True
    subprocess.Popen(args, **kw)
    log.close()


class Updater:
    """One app's update state. ``emit("update", snapshot)`` after every change.

    States: idle, checking, none (up to date), available, downloading, ready (downloaded and
    unpacked), installing (the app should now close), error, failed (the last install did not finish).
    A check at launch reports only a newer version that was not skipped; a manual check reports
    every outcome. In a git checkout an update is never installed: the window says to use git pull.
    ``patch_notes`` has a state of its own (idle, loading, ready, error): reading them changes no update.
    """

    def __init__(self, app: str, emit, root: Path = ROOT):
        self.app, self.emit, self.root = app, emit, root
        self.lock = threading.Lock()
        self.work, self.settings_path = root / WORK.name, root / SETTINGS.name
        self.settings = load_settings(self.settings_path)
        self.release: dict | None = None
        self.staged: Path | None = None
        self.manual = False
        self.state = {"state": "idle", "current": current_version(root), "git": is_git_checkout(root),
                      "check_at_launch": self.settings["check_at_launch"], "version": "", "name": "", "notes": "",
                      "history": [], "url": "", "progress": 0.0, "error": "", "manual": False,
                      "patch_notes": {"state": "idle", "releases": [], "error": ""}}
        failed = self.work / FAILED.name
        if failed.is_file():
            try:
                why = json.loads(failed.read_text(encoding="utf-8")).get("message", "")
            except (OSError, ValueError):
                why = ""
            failed.unlink(missing_ok=True)
            self.state.update(state="failed", error=why or "The last update did not finish.")

    def snapshot(self) -> dict:
        with self.lock:
            return dict(self.state)

    def _set(self, **changes) -> None:
        with self.lock:
            self.state.update(changes)
            snap = dict(self.state)
        self.emit("update", snap)

    def launch(self) -> None:
        """At start: check in the background when the user wants that."""
        if self.settings["check_at_launch"] and self.state["state"] == "idle":
            self.check(manual=False)

    def check(self, manual: bool = True) -> None:
        if self.state["state"] in ("checking", "downloading", "installing"):
            return
        self._set(state="checking", manual=manual, error="")
        threading.Thread(target=self._check, args=(manual,), daemon=True).start()

    def _check(self, manual: bool) -> None:
        try:
            rel = latest()
        except Exception as error:  # offline, rate-limited, GitHub down: only a manual check says so
            self._set(state="error" if manual else "idle", error=f"Could not check for updates: {error}")
            return
        self.release = rel
        newer = is_newer(rel["version"], self.state["current"])
        if not newer or (not manual and rel["version"] == self.settings["skipped"]):
            self._set(state="none" if manual else "idle", version=rel["version"], url=rel["url"])
            return
        if rel["asset"] is None and not self.state["git"]:
            self._set(state="error" if manual else "idle", version=rel["version"], url=rel["url"],
                      error="This release has no download for this system.")
            return
        try:
            past = history(rel["version"])
        except Exception:  # the window then shows only the new release's notes
            past = []
        self._set(state="available", version=rel["version"], name=rel["name"], notes=rel["notes"], history=past,
                  url=rel["url"])

    def load_patch_notes(self) -> None:
        """Fetch the patch notes in the background; once loaded they are kept until the app closes."""
        if self.state["patch_notes"]["state"] in ("loading", "ready"):
            return
        self._set(patch_notes={"state": "loading", "releases": [], "error": ""})
        threading.Thread(target=self._load_patch_notes, daemon=True).start()

    def _load_patch_notes(self) -> None:
        try:
            notes = {"state": "ready", "releases": patch_notes(self.state["current"]), "error": ""}
        except Exception as error:
            notes = {"state": "error", "releases": [], "error": f"Could not load the patch notes: {error}"}
        self._set(patch_notes=notes)

    def skip(self, version: str) -> None:
        self.settings["skipped"] = version
        save_settings(self.settings, self.settings_path)
        self._set(state="idle")

    def later(self) -> None:
        """Ask me next time: nothing is remembered."""
        self._set(state="idle")

    def set_check_at_launch(self, on: bool) -> None:
        self.settings["check_at_launch"] = bool(on)
        save_settings(self.settings, self.settings_path)
        self._set(check_at_launch=bool(on))

    def download(self) -> None:
        if self.state["git"]:
            raise UpdateError("git_checkout", "This folder is a git checkout: update it with git pull.")
        if self.release is None or self.release["asset"] is None or self.state["state"] not in ("available", "error"):
            raise UpdateError("no_update", "There is no update to download.")
        self._set(state="downloading", progress=0.0, error="")
        threading.Thread(target=self._download, daemon=True).start()

    def _download(self) -> None:
        rel = self.release
        last = [-1]

        def progress(done, total):
            pct = int(100 * done / total) if total else 0
            if pct != last[0]:
                last[0] = pct
                self._set(progress=pct / 100)

        try:
            archive = download(rel["asset"], self.work, progress)
            self.staged = unpack(archive, self.work / f"release-{rel['version']}")
            archive.unlink(missing_ok=True)
        except Exception as error:
            self._set(state="error", error=f"The update could not be downloaded: {error}")
            return
        self._set(state="ready", progress=1.0)

    def install(self, window_pid: int | None) -> None:
        """Start the installer; the app must close right after (the installer waits for it)."""
        if self.state["state"] != "ready" or self.staged is None:
            raise UpdateError("not_ready", "The update has not been downloaded yet.")
        pids = [os.getpid()] + ([window_pid] if window_pid else [])
        start_installer(self.staged, self.app, pids, self.root)
        self._set(state="installing")


class UpdateError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
