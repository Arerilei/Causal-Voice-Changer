"""Building voices from a window: the build process, its queue and its progress.

    python -m causalvc.trainer

The training windows (training/ui on Linux, training/winui on Windows) start
this as a child process and talk to it in newline-delimited JSON: commands on
stdin, events on stdout. Closing stdin (the window closing) stops a build in
progress the way Stop does: it saves a checkpoint first, so starting the same
voice again resumes it. The small Tk window (causalvc.gui) uses ``Job`` from here directly.

Commands ({"cmd": ..., "args": {...}}):
    start  {config}   start a build now (refused while one runs)
    queue  {config}   add a build to the queue; it starts at once when idle
    remove {"index"}  drop a queued build
    move   {"from", "to"}  move a queued build to another position (indices into the queue)
    build_now {"index"}  start a queued build now: a running one saves a checkpoint, stops and
                      goes back to the front of the queue, so it resumes after this one
    stop              first: save a checkpoint and stop; second: end at once
    resume_queue      move the builds saved when the window last closed into the queue (those whose
                      dataset is missing stay saved, with a missing_saved error naming them)
    discard_queue     forget the saved builds
    list_runs         send the current list of resumable trainings
    delete_run {"name"}  remove a training folder under runs/models (refused while running or queued)
    delete_runs {"names": [...]}  remove multiple training folders at once (skips any that are busy)

A config is {"name", "audio", "batch", "steps", "save_every", "base", "device",
"restart", "fixes", "noise", "colour", "app_models"}; it is checked, and the form is remembered
for next time (runs/gui.json, shared with the Tk window). Each started build also saves its
config in runs/models/voice-NAME/build.json so it can be selected and continued later.

The queue is kept in runs/queue.json whenever it changes: the build in progress (to resume
from its checkpoint) and the builds waiting after it. A new trainer offers those as "saved"
and starts none of them until resume_queue.

Events ({"event": ..., "data": {...}}):
    hello  {"form", "bases", "gpus", "runs"}  once, at start
    gpus   {"gpus": [{"id", "label"}]}        when the GPU list is known (PyTorch loads slowly)
    runs   {"runs": [{"name", "step", "has_checkpoint", "audio_exists", "config"}]}
                                              existing trainings that can be continued or deleted
    state  {"phase", "current", "queue", "progress", "exit_code", "next", "saved"}
                                              next: the build that starts once the current one has saved
                                              and stopped (build_now), else null; saved: builds kept from
                                              the last time the window closed, waiting for resume_queue
    log    {"text"}                           a line from the build worth showing
    error  {"code", "message", "field"}       a refused command (missing_saved also has "names": the saved
                                              builds resume_queue left saved because their dataset is missing)
    queued {"name", "position"}               a queued build is waiting (position 1 is next)

phase: idle, starting, training, stopping, finished, stopped or failed.
Error codes: invalid_name, missing_audio, invalid_numbers, busy, bad_request, missing_saved,
run_busy, missing_run, delete_failed.
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = ROOT / "runs" / "gui.json"
QUEUE = ROOT / "runs" / "queue.json"
MODELS_DIR = ROOT / "runs" / "models"
RUN_CONFIG = "build.json"
RUNNING = ("starting", "training", "stopping")
PROGRESS = re.compile(r"^step (\d+)/(\d+) \((\d+)%\)\s+elapsed (\S+)\s+remaining (\S+)\s+([\d.]+) it/s")
VOICE_STEP = re.compile(r"-(\d+)s\.cvc$")
#: Library warnings that say nothing about the build.
NOISE = ("Warning", "warnings.warn", "WeightNorm.apply", "_canonical_mask")
NAME = re.compile(r"[\w.-]+")
DEFAULT_FORM = {
    "audio": "",
    "name": "",
    "batch": 8,
    "steps": 10000,
    "save_every": 10000,
    "base": "default",
    "device": "cuda:0",
    "fixes": True,
    "noise": False,
    "colour": True,
    "app_models": str(ROOT / "realtime" / "models"),
}


def custom_bases() -> list[str]:
    from causalvc.build import bases

    return [name for name in bases() if name != "default"]


def gpus() -> list[str]:
    """Device choices for the Tk window, named when nvidia-smi is there to ask."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"], capture_output=True, text=True, timeout=5, check=False).stdout
        found = [f"cuda:{a.strip()}  ({b.strip()})" for a, b in (line.split(",", 1) for line in out.splitlines() if "," in line)]
    except (OSError, subprocess.SubprocessError):
        found = []
    return found or ["cuda:0"]


def torch_gpus() -> list[dict]:
    """Every GPU PyTorch can train on, NVIDIA (CUDA) or AMD (ROCm, which uses the same device names)."""
    # Query in a child process: on Windows, importing torch/numpy on a background thread
    # deadlocks while another thread is blocked reading sys.stdin.
    probe = (
        "import json, torch; "
        "print(json.dumps("
        "[{'id': f'cuda:{i}', 'label': torch.cuda.get_device_name(i)} for i in range(torch.cuda.device_count())] "
        "if torch.cuda.is_available() else [{'id': 'cpu', 'label': None}]"
        "))"
    )
    try:
        res = subprocess.run(
            [sys.executable, "-c", probe],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
        if lines:
            gpus = json.loads(lines[-1])
            if isinstance(gpus, list) and gpus:
                return gpus
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return [{"id": "cpu", "label": None}]


class Job:
    """One build process: start it, read its lines, ask it to stop."""

    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.run_dir: Path | None = None
        self.stopping = False

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, name: str, audio: str, batch: int, steps: int, save_every: int, base: str, device: str,
              restart: bool = False, app_models: str = "", fixes: bool = True, noise: bool = False,
              colour: bool = True) -> None:
        self.run_dir, self.stopping = MODELS_DIR / f"voice-{name}", False
        cmd = [sys.executable, "-u", "-m", "causalvc.build", "--name", name, "--audio", audio, "--batch", str(batch),
               "--steps", str(steps), "--save-every", str(save_every), "--base", base, "--device", device]
        cmd += ["--restart"] if restart else []
        cmd += ["--bf16"]  # about 1.5x faster at the same quality; GPUs without native bfloat16 train in full precision
        # Natural breath noise, steadier tone, and less of the source voice leaking through; about a quarter slower.
        cmd += ["--perturb", "0.75", "--energy-loss", "20", "--decorr", "10"] if fixes else []
        # Random microphone colour on half of the inputs: the voice depends less on the microphone, keeps bright or
        # breathy voices clearer and sounds a little more natural for everyone (a test voice: MOS +0.08 over 40 sentences).
        cmd += ["--colour-aug", "0.5"] if colour else []
        # Save an average of the recent weights rather than the last step's, which varies from run to run
        # (a test voice: MOS +0.08 over the same run's last weights, clearer on a bright voice); costs no time.
        cmd += ["--ema", "0.999"]
        # Trained to stay quiet through clicks, snaps, claps and background noise; costs a little on whispers and laughs.
        cmd += ["--noise-aug", "0.6"] if noise else []
        cmd += ["--app-models", app_models] if app_models else []
        env = dict(os.environ, PYTHONPATH=str(ROOT), CAUSALVC_PROGRESS_SECONDS="1", PYTHONIOENCODING="utf-8")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                     creationflags=flags)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            self.lines.put(line.rstrip("\n"))
        self.proc.wait()
        self.lines.put(None)  # finished

    def stop(self) -> None:
        """First call: ask for a checkpoint and a clean exit. Second call: end the process now."""
        if not self.running():
            return
        if self.stopping:
            self.proc.kill()
            return
        self.stopping = True
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "stop").touch()


class ConfigError(ValueError):
    def __init__(self, code: str, message: str, field: str | None = None):
        super().__init__(message)
        self.code, self.field = code, field


def _overlay_form(form: dict, saved: object) -> None:
    if isinstance(saved, dict):
        for key, default in DEFAULT_FORM.items():
            value = saved.get(key)
            if isinstance(default, bool):
                usable = isinstance(value, bool)
            elif isinstance(default, int):
                usable = isinstance(value, int) and not isinstance(value, bool)
            else:
                usable = isinstance(value, str)
            if usable:
                form[key] = value


def load_form() -> dict:
    """The form as last used, with defaults for anything missing or unreadable."""
    form = dict(DEFAULT_FORM)
    try:
        saved = json.loads(SETTINGS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    _overlay_form(form, saved)
    from causalvc.build import BASE_ALIASES

    form["base"] = BASE_ALIASES.get(form["base"], form["base"])  # a base saved under its old name (v4.5 is the default now)
    return form


def save_form(config: dict) -> None:
    keep = {key: config[key] for key in DEFAULT_FORM if key in config}
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text(json.dumps(keep, indent=1), encoding="utf-8")


def save_run_config(config: dict) -> None:
    """Remember a build's form config inside its run folder so it can be selected and continued later."""
    name = config.get("name")
    if not isinstance(name, str) or not NAME.fullmatch(name):
        return
    run_dir = MODELS_DIR / f"voice-{name}"
    keep = {key: config[key] for key in DEFAULT_FORM if key in config}
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        if config.get("restart"):
            (run_dir / "step.txt").unlink(missing_ok=True)
        target = run_dir / RUN_CONFIG
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(keep, indent=1), encoding="utf-8")
        temp.replace(target)
    except OSError as error:
        print(f"could not save build config for {name}: {error}", file=sys.stderr)


def _read_run_step(run_dir: Path, name: str) -> int:
    """The step of last.pt, read without importing PyTorch."""
    step_file = run_dir / "step.txt"
    try:
        text = step_file.read_text(encoding="utf-8").strip()
        if text.isdigit():
            return int(text)
    except OSError:
        pass
    voices = run_dir / "voices"
    best = 0
    if voices.is_dir():
        prefix = f"{name}-"
        for entry in voices.iterdir():
            if entry.is_file() and entry.name.startswith(prefix):
                match = VOICE_STEP.search(entry.name)
                if match:
                    best = max(best, int(match.group(1)))
    return best


def _read_run_config(run_dir: Path, name: str) -> dict:
    """Recover a training's form config from build.json and/or decoder args.json."""
    form = dict(DEFAULT_FORM, name=name)
    try:
        args = json.loads((run_dir / "args.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        args = {}
    if isinstance(args, dict):
        voices = args.get("voice")
        if isinstance(voices, list):
            chosen = next((v for v in voices if isinstance(v, str) and v.startswith(f"{name}=")), None)
            if chosen is None:
                chosen = next((v for v in voices if isinstance(v, str) and "=" in v), None)
            if chosen is not None:
                form["audio"] = chosen.split("=", 1)[1]
        for key in ("batch", "steps", "save_every"):
            value = args.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
                form[key] = value
        device = args.get("device")
        if isinstance(device, str) and device:
            form["device"] = device
        if "noise_aug" in args:
            form["noise"] = bool(args["noise_aug"])
        if "colour_aug" in args:
            form["colour"] = bool(args["colour_aug"])
        if "perturb" in args:
            form["fixes"] = bool(args["perturb"])
    try:
        saved = json.loads((run_dir / RUN_CONFIG).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    _overlay_form(form, saved)
    from causalvc.build import BASE_ALIASES

    form["base"] = BASE_ALIASES.get(form["base"], form["base"])
    form["name"] = name
    return form


def list_runs() -> list[dict]:
    """Existing voice trainings under runs/models, newest first."""
    if not MODELS_DIR.is_dir():
        return []
    found: list[tuple[float, dict]] = []
    for entry in MODELS_DIR.iterdir():
        if not entry.is_dir() or not entry.name.startswith("voice-"):
            continue
        name = entry.name[len("voice-"):]
        if not NAME.fullmatch(name):
            continue
        has_checkpoint = (entry / "last.pt").is_file()
        if not (has_checkpoint or (entry / RUN_CONFIG).is_file() or (entry / "args.json").is_file()):
            continue
        config = _read_run_config(entry, name)
        step = _read_run_step(entry, name) if has_checkpoint else 0
        audio = config.get("audio", "")
        audio_exists = bool(audio) and Path(audio).exists()
        updated = 0.0
        for probe in (entry / "last.pt", entry / "step.txt", entry / RUN_CONFIG, entry / "args.json", entry):
            try:
                updated = max(updated, probe.stat().st_mtime)
            except OSError:
                pass
        found.append((updated, {
            "name": name,
            "step": step,
            "has_checkpoint": has_checkpoint,
            "audio_exists": audio_exists,
            "config": config,
        }))
    found.sort(key=lambda item: (-item[0], item[1]["name"].lower()))
    return [item for _, item in found]


def delete_run_dir(name: str) -> None:
    """Delete runs/models/voice-NAME. Caller verifies the name is valid and not busy."""
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ConfigError("invalid_name", "Give the voice a name using letters, digits, '-', '_' or '.'", "name")
    run_dir = MODELS_DIR / f"voice-{name}"
    if not run_dir.is_dir():
        raise ConfigError("missing_run", f"No training found for {name}")
    try:
        if run_dir.resolve().parent != MODELS_DIR.resolve():
            raise ConfigError("bad_request", "invalid training path")
        shutil.rmtree(run_dir)
    except ConfigError:
        raise
    except OSError as error:
        raise ConfigError("delete_failed", f"Could not delete {name}: {error}") from error


def load_queue(path: Path) -> list[dict]:
    """The builds kept in the queue file; entries that are not build configs are dropped. Datasets are
    checked on resume, not here: a network folder may not be mounted yet when the window opens."""
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [item for item in (saved if isinstance(saved, list) else [])
            if isinstance(item, dict) and isinstance(item.get("name"), str)
            and isinstance(item.get("steps"), int) and not isinstance(item.get("steps"), bool)]


def check_config(args: dict, bases: list[str]) -> dict:
    """A build config from a window's form, checked; raises ConfigError naming the field."""
    if not isinstance(args, dict):
        raise ConfigError("bad_request", "config must be an object")
    name = str(args.get("name") or "").strip()
    # A pasted path may carry the quotes of Windows' "Copy as path".
    audio = str(args.get("audio") or "").strip().strip('"').strip()
    if not NAME.fullmatch(name):
        raise ConfigError("invalid_name", "Give the voice a name using letters, digits, '-', '_' or '.'", "name")
    if not audio or not Path(audio).exists():
        raise ConfigError("missing_audio", "The dataset path does not exist", "audio")
    numbers = {}
    for key in ("batch", "steps", "save_every"):
        value = args.get(key)
        if isinstance(value, str) and value.strip().isdigit():
            value = int(value.strip())
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ConfigError("invalid_numbers", "Batch size, steps and save interval must be whole numbers of at least 1", key)
        numbers[key] = value
    base = str(args.get("base") or "default")
    if base != "default" and base not in bases:
        base = "default"
    return {
        "name": name,
        "audio": audio,
        **numbers,
        "base": base,
        "device": str(args.get("device") or "cuda:0"),
        "restart": bool(args.get("restart")),
        "app_models": str(args.get("app_models") or "").strip(),
        "fixes": bool(args.get("fixes", True)),
        "noise": bool(args.get("noise", False)),
        "colour": bool(args.get("colour", True)),
    }


class Service:
    """The queue and the current build, driven by commands; reports through ``emit``."""

    def __init__(self, emit, bases: list[str] | None = None, job: Job | None = None, updater=None):
        self.emit = emit
        self.updater = updater  # causalvc.update.Updater; None in tests
        self.bases = custom_bases() if bases is None else bases
        self.job = job or Job()
        self.pending: list[dict] = []
        self.current: dict | None = None
        self.phase = "idle"
        self.progress: dict | None = None
        self.exit_code: int | None = None
        self.next: dict | None = None  # build_now: starts once the current build has stopped
        self.queue_file = QUEUE
        self.saved = load_queue(self.queue_file)  # from the last time the window closed
        self.written = json.dumps(self.saved, indent=1) if self.saved else None

    def hello(self) -> None:
        self.emit("hello", {"form": load_form(), "bases": ["default", *self.bases], "gpus": [],
                            "runs": list_runs(),
                            "update": self.updater.snapshot() if self.updater else None})
        self.emit_state()

    def emit_runs(self) -> None:
        self.emit("runs", {"runs": list_runs()})

    def emit_state(self) -> None:
        brief = lambda config: {"name": config["name"], "steps": config["steps"]}
        self.emit("state", {
            "phase": self.phase,
            "current": brief(self.current) if self.current else None,
            "queue": [brief(config) for config in self.pending],
            "progress": self.progress,
            "exit_code": self.exit_code,
            "next": brief(self.next) if self.next else None,
            "saved": [brief(config) for config in self.saved],
        })
        self.save_queue()

    def outstanding(self) -> list[dict]:
        """Every build still to do, in order: the one in progress (resuming), the queue, the saved builds."""
        live = []
        if self.next is not None:  # build_now: the running build is already back at the front of the queue
            live = [self.next]
        elif self.current is not None and self.phase in RUNNING \
                and not any(config["name"] == self.current["name"] for config in self.pending):
            live = [{**self.current, "restart": False}]
        return live + self.pending + self.saved

    def save_queue(self) -> None:
        builds = self.outstanding()
        text = json.dumps(builds, indent=1) if builds else None
        if text == self.written:
            return
        try:
            if text is None:
                self.queue_file.unlink(missing_ok=True)
            else:
                self.queue_file.parent.mkdir(parents=True, exist_ok=True)
                temp = self.queue_file.with_suffix(".tmp")
                temp.write_text(text, encoding="utf-8")
                temp.replace(self.queue_file)
            self.written = text
        except OSError as error:
            print(f"could not save the queue: {error}", file=sys.stderr)

    UPDATE_COMMANDS = ("check_update", "download_update", "install_update", "skip_update", "later_update",
                       "set_update_check", "get_patch_notes")

    def update_command(self, cmd: str, args: dict) -> None:
        from causalvc.update import UpdateError

        u = self.updater
        if u is None:
            raise ConfigError("unavailable", "Updates are not available here")
        try:
            if cmd == "check_update":
                u.check(bool(args.get("manual", True)))
            elif cmd == "download_update":
                u.download()
            elif cmd == "install_update":
                if self.job.running() or self.pending:
                    raise ConfigError("busy", "Stop the running build (and clear the queue) before updating")
                pid = args.get("pid")
                u.install(pid if isinstance(pid, int) and not isinstance(pid, bool) else None)
            elif cmd == "skip_update":
                if not isinstance(args.get("version"), str):
                    raise ConfigError("bad_request", "'version' is required")
                u.skip(args["version"])
            elif cmd == "get_patch_notes":
                u.load_patch_notes()
            elif cmd == "later_update":
                u.later()
            elif cmd == "set_update_check":
                if not isinstance(args.get("on"), bool):
                    raise ConfigError("bad_request", "'on' is required")
                u.set_check_at_launch(args["on"])
        except UpdateError as error:
            raise ConfigError(error.code, str(error)) from error

    def command(self, cmd: str, args: dict) -> None:
        try:
            if cmd in self.UPDATE_COMMANDS:
                self.update_command(cmd, args if isinstance(args, dict) else {})
                return
            if cmd in ("start", "queue"):
                config = check_config(args, self.bases)
                if cmd == "start" and self.job.running():
                    raise ConfigError("busy", "A build is already running; queue this one instead")
                save_form(config)
                if cmd == "start":
                    self.launch(config)
                else:
                    self.pending.append(config)
                    self.start_next()
                    if self.pending and self.pending[-1] is config:  # not started at once: it waits
                        self.emit("queued", {"name": config["name"], "position": len(self.pending)})
            elif cmd == "remove":
                index = args.get("index") if isinstance(args, dict) else None
                if not isinstance(index, int) or not 0 <= index < len(self.pending):
                    raise ConfigError("bad_request", "no queued build at that position")
                self.pending.pop(index)
            elif cmd == "move":
                moves = args if isinstance(args, dict) else {}
                source, target = moves.get("from"), moves.get("to")
                if not all(isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(self.pending)
                           for i in (source, target)):
                    raise ConfigError("bad_request", "no queued build at that position")
                self.pending.insert(target, self.pending.pop(source))
            elif cmd == "build_now":
                index = args.get("index") if isinstance(args, dict) else None
                if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(self.pending):
                    raise ConfigError("bad_request", "no queued build at that position")
                chosen = self.pending.pop(index)
                if not self.job.running():
                    self.launch(chosen)
                else:
                    if self.next is not None:  # chosen again before the last switch finished
                        self.pending.insert(0, self.next)
                    elif self.current is not None:
                        # Back to the front of the queue; it resumes from the checkpoint it saves now.
                        self.pending.insert(0, {**self.current, "restart": False})
                    self.next = chosen
                    if not self.job.stopping:
                        self.phase = "stopping"
                        self.job.stop()
            elif cmd == "resume_queue":
                kept, missing = [], []
                for config in self.saved:
                    try:
                        self.pending.append(check_config(config, self.bases))
                    except ConfigError:
                        kept.append(config)
                        missing.append(config["name"])
                self.saved = kept
                self.start_next()
                if missing:
                    self.emit("error", {"code": "missing_saved", "field": None, "names": missing,
                                        "message": f"Not resumed, the dataset is missing: {', '.join(missing)}"})
            elif cmd == "discard_queue":
                self.saved = []
            elif cmd == "list_runs":
                self.emit_runs()
                return
            elif cmd == "delete_run":
                name = args.get("name") if isinstance(args, dict) else None
                if not isinstance(name, str) or not NAME.fullmatch(name):
                    raise ConfigError("invalid_name", "Give the voice a name using letters, digits, '-', '_' or '.'", "name")
                if self._is_run_busy(name):
                    raise ConfigError("run_busy", f"{name} is currently training or in the queue")
                delete_run_dir(name)
                self.emit_runs()
                return
            elif cmd == "delete_runs":
                raw = args.get("names") if isinstance(args, dict) else None
                if not isinstance(raw, list) or not raw:
                    raise ConfigError("bad_request", "'names' must be a non-empty list")
                names: list[str] = []
                for item in raw:
                    if not isinstance(item, str) or not NAME.fullmatch(item):
                        raise ConfigError("invalid_name", "Give the voice a name using letters, digits, '-', '_' or '.'", "name")
                    if item not in names:
                        names.append(item)
                deleted = 0
                busy_names: list[str] = []
                failed_error: ConfigError | None = None
                for name in names:
                    if self._is_run_busy(name):
                        busy_names.append(name)
                        continue
                    try:
                        delete_run_dir(name)
                        deleted += 1
                    except ConfigError as error:
                        if error.code == "missing_run":
                            continue
                        failed_error = error
                self.emit_runs()
                if busy_names:
                    raise ConfigError("run_busy", f"Still training or in the queue: {', '.join(busy_names)}")
                if deleted == 0 and failed_error is not None:
                    raise failed_error
                return
            elif cmd == "stop":
                if self.next is not None:
                    # Stop during a switch cancels the switch (the build is already saving and stopping;
                    # a second Stop ends it at once): the chosen build waits at the front of the queue.
                    self.pending.insert(0, self.next)
                    self.next = None
                elif self.job.running():
                    self.phase = "stopping"
                    self.job.stop()
            else:
                raise ConfigError("bad_request", f"unknown command: {cmd}")
        except ConfigError as error:
            self.emit("error", {"code": error.code, "message": str(error), "field": error.field})
            return
        self.emit_state()

    def _is_run_busy(self, name: str) -> bool:
        return (
            (self.job.running() and self.current is not None and self.current["name"] == name)
            or (self.next is not None and self.next["name"] == name)
            or any(config["name"] == name for config in self.pending)
        )

    def launch(self, config: dict) -> None:
        save_run_config(config)
        self.job.start(**config)
        self.current, self.phase, self.progress, self.exit_code = config, "starting", None, None
        self.emit_runs()

    def start_next(self) -> None:
        if self.pending and not self.job.running() and not self.job.stopping:
            self.launch(self.pending.pop(0))

    def pump(self) -> bool:
        """Handle the build's waiting output; returns whether anything changed."""
        changed = False
        while True:
            try:
                line = self.job.lines.get_nowait()
            except queue.Empty:
                return changed
            changed = True
            if line is None:
                code = self.job.proc.returncode
                self.exit_code = code
                self.phase = "stopped" if self.job.stopping else "finished" if code == 0 else "failed"
                if self.next is not None:
                    chosen, self.next = self.next, None
                    self.launch(chosen)
                elif self.phase == "finished" and self.pending:
                    self.start_next()
                self.emit_runs()
                self.emit_state()
                continue
            match = PROGRESS.match(line)
            if match:
                step, total, percent, elapsed, remaining, rate = match.groups()
                self.progress = {"step": int(step), "total": int(total), "percent": int(percent),
                                 "elapsed": elapsed, "remaining": remaining, "rate": float(rate)}
                if self.phase == "starting":
                    self.phase = "training"
                self.emit_state()
            elif line.strip() and not any(noise in line for noise in NOISE):
                self.emit("log", {"text": line})

    def close(self, timeout: float = 600) -> None:
        """The window closed: a running build saves a checkpoint and stops (resumable), as with Stop."""
        if not self.job.running():
            return
        if not self.job.stopping:
            self.job.stop()
        try:
            self.job.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.job.proc.kill()


def main() -> None:
    out = sys.stdout
    lock = threading.Lock()

    def emit(event: str, data) -> None:
        with lock:
            out.write(json.dumps({"event": event, "data": data}, ensure_ascii=False) + "\n")
            out.flush()

    commands: queue.Queue = queue.Queue()

    def read_commands() -> None:
        for line in sys.stdin:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if isinstance(message, dict) and isinstance(message.get("cmd"), str):
                commands.put((message["cmd"], message.get("args") or {}))
        commands.put(None)  # the window closed

    try:
        from causalvc.update import Updater

        updater = Updater("training", emit)
    except Exception as error:  # never let the updater keep the trainer from starting
        print(f"updates unavailable: {error}", file=sys.stderr)
        updater = None
    service = Service(emit, updater=updater)
    service.hello()
    if updater is not None:
        updater.launch()
    threading.Thread(target=lambda: emit("gpus", {"gpus": torch_gpus()}), daemon=True).start()
    threading.Thread(target=read_commands, daemon=True).start()
    while True:
        try:
            item = commands.get(timeout=0.1)
        except queue.Empty:
            item = ()
        if item is None:
            break
        if item:
            service.command(*item)
        service.pump()
    service.close()


if __name__ == "__main__":
    # UTF-8 both ways whatever the system code page (paths can be in any language).
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    main()
