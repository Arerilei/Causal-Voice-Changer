"""Pretrained files the code needs, fetched on first use into weights/.

Each entry has a download address and, where known, the file's SHA-256. A file
already in weights/ is used as it is. CAUSALVC_WEIGHTS points somewhere else.
"""

from __future__ import annotations

import hashlib
import http.client
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDER = Path(os.environ.get("CAUSALVC_WEIGHTS", ROOT / "weights"))

FILES = {
    # The pitch model used to label training audio, from the same place Applio fetches it.
    "rmvpe.pt": (
        "https://huggingface.co/IAHispano/Applio/resolve/main/Resources/predictors/rmvpe.pt",
        "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193",
    ),
}


# The base a voice is built from: one zip holding these four files (checksums are of the files, not the zip).
# v4.5: v4 fine-tuned, the 24 kHz upsampler keeps up to 5.3 kHz and blocks its mirror images, with steady breath noise
# above 4 kHz, so the highs are neither hissy nor buzzy; needs the steady-breath and keep-hz decoder options.
BASE_URL = os.environ.get("CAUSALVC_BASE_URL", "https://huggingface.co/buckets/Mojobigbones/cvc/resolve/causalvc-base-v4.5.zip?download=true")
BASE_NAME = "causalvc-base"
BASE_FILES = {
    "last.pt": "8c3253b311e724454eebd11e64b8470c734a6bd12aaba70e7e1e24cc2ee470d3",
    "encoder.pt": "4b7d7fe78fe01a94648eaf3216e2a14004da8bd09caf7ae0c6661a3251c26693",
    "pitch.pt": "a4c3f1098cd8592233203129059c93857d8575407edc05faee5b47af0b999636",
    "args.json": "db2ffca0a09e5e83517c6155e987abdf6c4f80ae210fe7942a0835a7bc2e4756",
}
#: The pitch tracker every voice runs on: newer than the pitch.pt inside the base zips (those stay as published, and
#: BASE_FILES / PRETRAINED_BASES keep its checksum, so earlier versions still verify them). This one was also trained
#: through poor mics, room echo and hum, so it calls hum and echo voice far less, and on real vocal fry, where it keeps
#: the pitch instead of calling it unvoiced. It replaces a base's pitch.pt only while that is one of
#: OLD_TRACKERS; any other tracker is left alone. An empty CAUSALVC_TRACKER_URL turns the update off.
TRACKER_URL = os.environ.get("CAUSALVC_TRACKER_URL", "https://huggingface.co/buckets/Mojobigbones/cvc/resolve/causalvc-pitch-v3.pt?download=true")
TRACKER_SHA = "59ab7313511929905ca3d662d9f779eb1aeed399e7cc14ef0aa9f25a6b6c4193"
OLD_TRACKERS = (
    "a4c3f1098cd8592233203129059c93857d8575407edc05faee5b47af0b999636",
    "ac6ee223f724068f9e271e55f9b9e07a748a9bad38fc9b41d406e8abbfa5a13f",
)
#: The content encoder every voice runs on, the same way: the shipped one fine-tuned to hear words through other
#: people talking, mic noise and room echo, and the first word after a silent pause (a mic gate, noise suppression,
#: a fresh start), and at the app's 0.5 s look-back what it hears with its whole window (high and held notes), while
#: what it says about clean speech stays the same (so voices built on the earlier ones keep working). It replaces a
#: base's encoder.pt only while that is one of OLD_ENCODERS (the shipped one, then each update). An empty
#: CAUSALVC_ENCODER_URL turns the update off.
ENCODER_URL = os.environ.get("CAUSALVC_ENCODER_URL", "https://huggingface.co/buckets/Mojobigbones/cvc/resolve/causalvc-encoder-v4.pt?download=true")
ENCODER_SHA = "5a47c6902ed24f445edb0b2d7d9567dd7b59021fe3ad7f591a4cd3c1f0b688fa"
OLD_ENCODERS = (
    "4b7d7fe78fe01a94648eaf3216e2a14004da8bd09caf7ae0c6661a3251c26693",
    "3491fb83cf543ee0c581d9dc2106bd655c11fec84d7aeb3ba15ec757bdf0a3ee",
    "a985a08bb862d1b50426de4bb2e23dafd95a8c383e1e580695e3cedc3337e94a",
)

#: Where an earlier version downloaded today's default as an opt-in base: taken over instead of downloading it again.
EARLIER_DEFAULT_FOLDERS = ("causalvc-base-v4.5",)

# Additional official pretrained bases selectable alongside Default, each downloaded on demand into weights/.
PRETRAINED_BASES: dict[str, tuple[str, str, dict[str, str]]] = {
    "v4-aa": (
        "causalvc-base-v4-aa",
        "https://huggingface.co/buckets/Mojobigbones/cvc/resolve/causalvc-base-v5-100hz.zip?download=true",
        {
            "last.pt": "beff4858e9020506e95a8a65770f37e527c2e5988be874671ac279d81310ad77",
            "encoder.pt": "4b7d7fe78fe01a94648eaf3216e2a14004da8bd09caf7ae0c6661a3251c26693",
            "pitch.pt": "a4c3f1098cd8592233203129059c93857d8575407edc05faee5b47af0b999636",
            "args.json": "5d4c6c958193497f29abf436d6900f699a4fae1b0845ebe0d6d1f7ce1932937b",
        },
    ),
    # The default base before v4.5.
    "v4": (
        "causalvc-base-v4",
        "https://huggingface.co/buckets/Mojobigbones/cvc/resolve/causalvc-base-v4-100hz.zip?download=true",
        {
            "last.pt": "e8f2fd8cf7fb61b68a454f73d1faea479d8a923aef7dd5242119a216d9ff6f61",
            "encoder.pt": "4b7d7fe78fe01a94648eaf3216e2a14004da8bd09caf7ae0c6661a3251c26693",
            "pitch.pt": "a4c3f1098cd8592233203129059c93857d8575407edc05faee5b47af0b999636",
            "args.json": "e39434d48669e6d63a659214df69be7a3f2378c17163e8e3b85dadc6d5f655b2",
        },
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, label: str) -> None:
    """Fetch url to dest, through a .part file so an interrupted download is never mistaken for a whole one."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {label} from {url}", flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "causalvc"})) as r, open(part, "wb") as f:
        total, got, shown = int(r.headers.get("Content-Length") or 0), 0, -1
        while chunk := r.read(1 << 20):
            f.write(chunk)
            got += len(chunk)
            pct = 100 * got // total if total else 0
            if pct // 10 != shown and total:
                shown = pct // 10
                print(f"  {pct}% of {total / 1e6:.0f} MB", flush=True)
    part.replace(dest)


def ensure(name: str) -> Path:
    """Path of a pretrained file, downloading it first if it is not there yet."""
    path = FOLDER / name
    if path.is_file():
        return path
    url, digest = FILES[name]
    download(url, path, name)
    if digest and sha256(path) != digest:
        path.unlink()
        sys.exit(f"{name}: the downloaded file does not match its expected checksum; nothing was kept")
    return path


def base_folder(name: str = "default") -> Path:
    if name == "default":
        return FOLDER / BASE_NAME
    if name in PRETRAINED_BASES:
        return FOLDER / PRETRAINED_BASES[name][0]
    raise KeyError(f"unknown pretrained base: {name}")


def _preserve_previous_base(folder: Path) -> None:
    """Before replacing weights/causalvc-base with a newer default, move an existing prior official base
    (e.g. v4) into its own subfolder so users keep it available without re-downloading."""
    args_path = folder / "args.json"
    if not args_path.is_file():
        return
    try:
        args_sha = sha256(args_path)
    except OSError:
        return
    for name, (sub, _url, files) in PRETRAINED_BASES.items():
        if args_sha == files["args.json"] and all((folder / f).is_file() for f in files):
            dest = FOLDER / sub
            if not dest.exists():
                print(f"preserving existing {name} base in {dest}", flush=True)
                shutil.move(str(folder), str(dest))
            return


def _take_earlier_download(folder: Path) -> bool:
    """Move a copy of today's default that an earlier version downloaded as an opt-in base (e.g. v4.5) into
    weights/causalvc-base, so it is not downloaded again. False when there is none."""
    for sub in EARLIER_DEFAULT_FOLDERS:
        src = FOLDER / sub
        try:
            ok = all((src / f).is_file() for f in BASE_FILES) and sha256(src / "args.json") == BASE_FILES["args.json"]
        except OSError:
            ok = False
        if ok:
            print(f"using the base already downloaded in {src}", flush=True)
            folder.mkdir(parents=True, exist_ok=True)
            for fname in BASE_FILES:  # the files a download would have written over
                os.replace(src / fname, folder / fname)
            try:
                src.rmdir()
            except OSError:  # something else is in there: left as it is
                pass
            return True
    return False


def refresh_tracker() -> None:
    """Put the current pitch tracker (TRACKER_URL) into every official base folder here that still holds an old one."""
    _refresh_shared("pitch.pt", TRACKER_URL, TRACKER_SHA, OLD_TRACKERS, "pitch tracker")


def refresh_encoder() -> None:
    """Put the current content encoder (ENCODER_URL) into every official base folder here that still holds an old one."""
    _refresh_shared("encoder.pt", ENCODER_URL, ENCODER_SHA, OLD_ENCODERS, "content encoder")


def _refresh_shared(member: str, url: str, digest: str, old: tuple[str, ...], what: str) -> None:
    """Replace `member` in every official base folder here where it is one of `old` with the file at `url` (checked
    against `digest`). Downloaded once and copied; offline, or with a folder's file in use, the old one is kept there and
    this is tried again next time. Never stops setup."""
    if not url:
        return
    stale = []
    for folder in [base_folder(), *(base_folder(name) for name in PRETRAINED_BASES)]:
        try:
            if sha256(folder / member) in old:
                stale.append(folder)
        except OSError:  # no such base here
            pass
    if not stale:
        return
    tag = f"{os.getpid()}"  # both apps' setups may run at once: each its own temporary files
    new = FOLDER / f"{Path(member).stem}-update-{tag}.pt"
    try:
        try:
            download(url, new, f"the updated {what}")
            ok = sha256(new) == digest
        except (OSError, http.client.HTTPException) as error:  # no connection, cut off, disk full
            print(f"could not download the updated {what} ({error}); the current one is kept", flush=True)
            return
        if not ok:
            print(f"the updated {what} does not match its expected checksum; the current one is kept", flush=True)
            return
        for folder in stale:
            part = folder / f"{member}.update-{tag}"
            try:
                shutil.copyfile(new, part)
                os.replace(part, folder / member)
                print(f"updated the {what} in {folder}", flush=True)
            except OSError as error:  # the file in use (Windows): this folder keeps the old one for now
                print(f"could not update the {what} in {folder} ({error}); it is tried again next time", flush=True)
            finally:
                _remove(part)
    finally:
        _remove(new)
        _remove(new.with_suffix(new.suffix + ".part"))


def _remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:  # briefly held by a scanner (Windows): a stray temporary file, nothing worse
        pass


def ensure_base(name: str = "default") -> Path:
    """Folder holding a pretrained base (last.pt, args.json, encoder.pt, pitch.pt), downloaded on first use, with the
    current pitch tracker and content encoder."""
    folder = _ensure_base(name)
    refresh_tracker()
    refresh_encoder()
    return folder


def _ensure_base(name: str = "default") -> Path:
    if name == "default":
        folder, url, files, archive_name = base_folder(), BASE_URL, BASE_FILES, f"{BASE_NAME}.zip"
    elif name in PRETRAINED_BASES:
        sub, url, files = PRETRAINED_BASES[name]
        folder, archive_name = FOLDER / sub, f"{sub}.zip"
    else:
        sys.exit(f"unknown pretrained base '{name}'")

    if all((folder / f).is_file() for f in files) and (
        not url or sha256(folder / "args.json") == files["args.json"]
    ):
        return folder
    if not url:
        sys.exit(f"the base is not in {folder} and no download address is set (CAUSALVC_BASE_URL)")
    if name == "default":
        _preserve_previous_base(folder)
        if _take_earlier_download(folder):
            return folder
    archive = FOLDER / archive_name
    download(url, archive, archive_name)
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        # Take only the expected files, by name, wherever they sit in the archive; nothing else is written.
        members = {Path(m.filename).name: m for m in z.infolist() if not m.is_dir()}
        missing = [f for f in files if f not in members]
        if missing:
            sys.exit(f"{archive.name} does not contain {', '.join(missing)}")
        for fname, digest in files.items():
            print(f"unpacking {fname}", flush=True)
            with z.open(members[fname]) as src, open(folder / fname, "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
            if sha256(folder / fname) != digest:
                (folder / fname).unlink()
                sys.exit(f"{fname} in {archive.name} does not match its expected checksum; it was not kept")
    archive.unlink()
    return folder


#: What each app needs (scripts/setup.sh and setup.bat pass the app's name). Every voice runs on the
#: base's encoder and pitch tracker; RMVPE only labels training audio.
NEEDS = {"realtime": (), "training": tuple(FILES)}


if __name__ == "__main__":  # python -m causalvc.weights [realtime|training] : fetch them now (setup)
    app = sys.argv[1] if len(sys.argv) > 1 else "training"
    if app not in NEEDS:
        sys.exit(f"usage: python -m causalvc.weights [{'|'.join(NEEDS)}]")
    for name in NEEDS[app]:
        print(ensure(name))
    print(ensure_base())
