"""Local-socket server that hosts the real-time engine for a front end.

Run with ``python -m engine.server``.  It listens on a Unix socket, or on
Windows on a loopback TCP port guarded by a token (see ``engine.protocol``).
The socket is bound before the heavy
Torch/engine imports so a front end can connect immediately and show startup
progress; commands sent before the ``ready`` event fail with ``not_ready``.
"""

import argparse
import asyncio
import collections
import concurrent.futures
import datetime
import hmac
import json
import os
import secrets
import signal
import sys
import threading
import traceback

from engine import protocol
from engine.protocol import PROTOCOL_VERSION, decode, default_address, encode

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")
MAX_LOG_CHARS = 40000
TICK_SECONDS = 0.05
MAX_CLIENT_BUFFER_BYTES = 4 * 1024 * 1024
# sockaddr_un.sun_path is 108 bytes including the terminating NUL.
MAX_SOCKET_PATH_BYTES = 107
#: Longest wait for the engine to stop its streams on exit.  Closing an audio
#: device can hang inside PortAudio/JACK; the settings are saved before that,
#: so past this the process exits anyway instead of lingering.
SHUTDOWN_TIMEOUT_SECONDS = 5.0
#: How long a TCP client has to send its token before it is dropped.
AUTH_TIMEOUT_SECONDS = 5.0
#: With --exit-when-idle, how long the engine waits for its first client before giving up. The
#: window connects as soon as the engine listens, so this only runs out when it can't (blocked
#: loopback connections, a window that closed): longer than the idle limit, so a slow first
#: start never ends before the window is in.
FIRST_CLIENT_GRACE_SECONDS = 60.0


def runtime_description() -> str:
    """Which Python and PyTorch build the engine ran with: shown with a start-up error, since
    the wrong environment (an older PyTorch build) is a common cause."""
    from importlib import metadata

    try:
        torch_version = metadata.version("torch")
    except metadata.PackageNotFoundError:
        torch_version = "not installed"
    return f"Python: {sys.executable}\nPyTorch: {torch_version}"


class CommandError(Exception):
    def __init__(self, code, message, **details):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details


class Tee:
    """Writes to a stream (None: a process without a console) and a file."""

    def __init__(self, stream, file):
        self.stream = stream
        self.file = file

    def write(self, text):
        for out in (self.stream, self.file):
            if out is not None:
                try:
                    out.write(text)
                    out.flush()
                except (OSError, ValueError):
                    pass
        return len(text)

    def flush(self):
        pass


def open_startup_log(argv=None):
    """Mirror stdout and stderr into this engine's log file (protocol.log_path), replacing the last
    run's, and send native crashes there too. Runs before PyTorch loads, so its errors land in it."""
    import faulthandler

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--socket", default=default_address())
    address = parser.parse_known_args(argv)[0].socket
    path = protocol.log_path(address)
    if address_in_use(address):  # that engine's log stays; this one stops with "already listening"
        try:
            with open(path, "a", encoding="utf-8") as log:
                log.write(f"Another engine is already listening; a second one (pid {os.getpid()}) stopped. "
                          "A window that can't connect to the first one (127.0.0.1) starts a second.\n")
        except OSError:
            pass
        return None
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        log = open(path, "w", encoding="utf-8", errors="replace", buffering=1)
    except OSError:
        return None
    log.write(f"CausalVC engine log, started {datetime.datetime.now():%Y-%m-%d %H:%M:%S} (pid {os.getpid()})\n")
    sys.stdout = Tee(sys.stdout, log)
    sys.stderr = Tee(sys.stderr, log)
    faulthandler.enable(file=log)
    return log


class LogWriter:
    """Mirror stdout/stderr to the terminal and to connected clients."""

    def __init__(self, server, mirror):
        self.server = server
        self.mirror = mirror

    def write(self, text):
        if not text:
            return 0
        if self.mirror is not None:
            self.mirror.write(text)
        self.server.append_log(str(text))
        return len(text)

    def flush(self):
        if self.mirror is not None:
            self.mirror.flush()

    def isatty(self):
        return False


def address_in_use(address):
    """Whether an engine already answers at ``address``."""
    try:
        probe = protocol.connect(address, timeout=1)
    except OSError:
        return False
    probe.close()
    return True


def write_private_file(path, text):
    """Write ``text`` atomically, readable only by this user on POSIX (Windows: the
    per-user %LOCALAPPDATA% folder already is)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.{os.getpid()}.tmp"
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(temporary, path)


class EngineServer:
    def __init__(self, address, engine_factory=None, exit_when_idle=None, updater_factory=None, clean_on_start=False):
        #: A Unix socket path, or ``tcp:<endpoint file>``.
        self.address = address
        #: The token TCP clients must send first; ``None`` on a Unix socket.
        self.token = None
        self.engine_factory = engine_factory or self.default_engine_factory
        self.exit_when_idle = exit_when_idle
        #: Clean the per-user data folder once listening (clean_data_folder); off in tests, which must not touch it.
        self.clean_on_start = clean_on_start
        self.engine = None
        self.init_error = None
        #: Builds the causalvc.update.Updater (given emit) at start; None in tests: no update commands.
        self.updater_factory = updater_factory
        self.updater = None
        self.clients = set()
        self.log_chunks = collections.deque()
        self.log_size = 0
        self.log_lock = threading.Lock()
        self.executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="causalvc-engine"
        )
        self.loop = None
        self.stopping = None
        self.tick_pending = False
        self.idle_since = None
        #: Whether any client has connected yet (the idle limit is longer until one has).
        self.had_client = False

    @staticmethod
    def default_engine_factory(emit):
        # PyTorch first, on its own: if another thread is still importing it, this waits for it
        # (instead of scipy, imported first by engine.core, finding it half loaded: "module 'torch'
        # has no attribute 'Tensor'"), and if it can't load, its own error is the one reported.
        import torch  # noqa: F401
        from engine.core import RealtimeEngine

        return RealtimeEngine(emit)

    # -- events -----------------------------------------------------------
    def emit(self, event, data=None):
        """Thread-safe: broadcast one event to every connected client."""
        message = encode({"event": event, "data": data})
        if self.loop is None or self.loop.is_closed():
            return
        try:
            self.loop.call_soon_threadsafe(self.broadcast, message)
        except RuntimeError:
            pass

    def broadcast(self, message):
        for writer in list(self.clients):
            self.send(writer, message)

    def send(self, writer, message):
        transport = writer.transport
        if transport.is_closing():
            self.clients.discard(writer)
            return
        if transport.get_write_buffer_size() > MAX_CLIENT_BUFFER_BYTES:
            # A client that stopped reading must not grow memory without bound.
            self.clients.discard(writer)
            writer.close()
            return
        writer.write(message)

    def append_log(self, text):
        with self.log_lock:
            self.log_chunks.append(text)
            self.log_size += len(text)
            while self.log_size > MAX_LOG_CHARS and len(self.log_chunks) > 1:
                self.log_size -= len(self.log_chunks.popleft())
        self.emit("log", {"text": text})

    def log_text(self):
        with self.log_lock:
            return "".join(self.log_chunks)[-MAX_LOG_CHARS:]

    def clear_log(self):
        with self.log_lock:
            self.log_chunks.clear()
            self.log_size = 0

    def save_log(self):
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(LOGS_DIR, f"RuntimeLog_{timestamp}.txt")
        try:
            os.makedirs(LOGS_DIR, exist_ok=True)
            with open(path, "w", encoding="utf-8") as log_file:
                log_file.write(self.log_text())
        except OSError as error:
            raise CommandError("log_save_failed", str(error)) from error
        return {"path": path}

    # -- engine thread ----------------------------------------------------
    async def on_engine_thread(self, function, *args):
        return await self.loop.run_in_executor(self.executor, function, *args)

    def init_engine(self):
        try:
            self.engine = self.engine_factory(self.emit)
        except BaseException as error:
            message = f"{error}\n{traceback.format_exc()}\n{runtime_description()}"
            print(traceback.format_exc())
            try:  # a failure to load AMD's GPU runtime: say what to do above the details
                from causalvc.torch_check import is_rocm_failure, rocm_advice

                if is_rocm_failure(message):
                    message = f"{rocm_advice()}\n\n{message}"
            except ImportError:
                pass
            # set once, complete: clients may read it from another thread at any moment
            self.init_error = message
            self.emit("fatal", {"code": "init_failed", "message": message})
            return
        self.emit("ready", self.engine.state())

    def run_tick(self):
        try:
            self.engine.tick()
        except Exception:
            print(traceback.format_exc())
        finally:
            self.tick_pending = False

    async def tick_loop(self):
        while not self.stopping.is_set():
            await asyncio.sleep(TICK_SECONDS)
            if self.engine is not None and not self.tick_pending:
                self.tick_pending = True
                self.loop.run_in_executor(self.executor, self.run_tick)
            if self.exit_when_idle is not None:
                self.check_idle()

    def check_idle(self):
        if self.clients:
            self.idle_since = None
            self.had_client = True
            return
        now = self.loop.time()
        limit = self.exit_when_idle if self.had_client else max(self.exit_when_idle, FIRST_CLIENT_GRACE_SECONDS)
        if self.idle_since is None:
            self.idle_since = now
        elif now - self.idle_since >= limit:
            if self.had_client:
                print("No clients connected; shutting down.")
            else:
                print(
                    "No window connected within %.0f s of the engine starting; shutting down. The window "
                    "could not reach the engine: security software, a firewall or a VPN may be blocking "
                    "connections to this computer's own address (127.0.0.1)." % limit
                )
            self.stopping.set()

    # -- commands ---------------------------------------------------------
    def command_table(self):
        engine = self.engine

        def require(args, key, kind):
            value = args.get(key)
            if not isinstance(value, kind) or isinstance(value, bool) and kind is not bool:
                raise CommandError("bad_request", f"'{key}' is required")
            return value

        return {
            "get_state": lambda args: engine.state(),
            "update_settings": lambda args: engine.update_settings(
                require(args, "settings", dict)
            ),
            "reset_settings": lambda args: engine.reset_settings(require(args, "group", str)),
            "reload_models": lambda args: engine.reload_models(),
            "delete_model": lambda args: engine.delete_model(require(args, "name", str)),
            "delete_voice": lambda args: engine.delete_voice(require(args, "voice", str)),
            # Runs in the background: "voice_updating", then "voice_updated" (status) or an error event.
            "update_voice": lambda args: engine.update_voice(require(args, "voice", str), args.get("audio")),
            "dismiss_upgrade": lambda args: engine.dismiss_upgrade(require(args, "voice", str)),
        "acknowledge_upgrades": lambda args: engine.acknowledge_upgrades(),
            "rename_model": lambda args: engine.rename_model(
                require(args, "name", str), require(args, "new_name", str)
            ),
            "import_model": lambda args: {"models": engine.import_model(require(args, "paths", list))},
            "merge_models": lambda args: {
                "name": engine.merge_models(require(args, "voices", list), require(args, "name", str))
            },
            "merge_preview": lambda args: engine.preview_merge(require(args, "voices", list)),
            "stop_merge_preview": lambda args: engine.stop_merge_preview(),
            "export_model": lambda args: {
                "path": engine.export_model(require(args, "name", str), require(args, "path", str))
            },
            # The client shows hushwire.DOWNLOAD_NOTICE first; sending this means the user accepted it.
            "download_hushwire": lambda args: engine.download_hushwire(),
            "reload_devices": lambda args: engine.reload_devices(),
            "asio_control_panel": lambda args: engine.open_asio_control_panel(),
            "start": lambda args: engine.start(args.get("function", "vc")),
            "stop": lambda args: engine.stop(),
            "file_select": lambda args: engine.file_select(require(args, "path", str)),
            "file_play": lambda args: engine.file_play(),
            "file_pause": lambda args: engine.file_pause(),
            "file_stop": lambda args: engine.file_stop(),
            "file_seek": lambda args: engine.file_seek(args.get("seconds")),
            "record_start": lambda args: engine.start_recording(),
            "record_stop": lambda args: {"paths": engine.stop_recording()},
            "save_pitch_curve": lambda args: {
                "name": engine.save_pitch_curve(require(args, "name", str), args.get("points"))
            },
            "delete_pitch_curve": lambda args: engine.delete_pitch_curve(require(args, "name", str)),
        }

    LOG_COMMANDS = ("get_log", "clear_log", "save_log", "shutdown", "ping")

    def update_command(self, name, args):
        """Update commands work before the engine is ready (or when it failed to start: an update may fix that)."""
        from causalvc.update import UpdateError

        updater = self.updater
        if updater is None:
            raise CommandError("unavailable", "Updates are not available here.")
        try:
            if name == "check_update":
                updater.check(bool(args.get("manual", True)))
            elif name == "download_update":
                updater.download()
            elif name == "install_update":
                pid = args.get("pid")
                updater.install(pid if isinstance(pid, int) and not isinstance(pid, bool) else None)
                # The installer waits for this process and the window to exit; the window closes
                # itself once this answer arrives, and the engine stops right after.
                self.loop.call_later(0.5, self.stopping.set)
            elif name == "get_patch_notes":
                updater.load_patch_notes()
            elif name == "skip_update":
                version = args.get("version")
                if not isinstance(version, str):
                    raise CommandError("bad_request", "'version' is required")
                updater.skip(version)
            elif name == "later_update":
                updater.later()
            elif name == "set_update_check":
                on = args.get("on")
                if not isinstance(on, bool):
                    raise CommandError("bad_request", "'on' is required")
                updater.set_check_at_launch(on)
        except UpdateError as error:
            raise CommandError(error.code, str(error)) from error
        return updater.snapshot()

    UPDATE_COMMANDS = ("get_update", "check_update", "download_update", "install_update", "skip_update",
                       "later_update", "set_update_check", "get_patch_notes")

    async def run_command(self, name, args):
        if name == "ping":
            return {"protocol": PROTOCOL_VERSION, "ready": self.engine is not None}
        if name == "get_log":
            return {"text": self.log_text()}
        if name == "clear_log":
            self.clear_log()
            return None
        if name == "save_log":
            return self.save_log()
        if name == "shutdown":
            self.stopping.set()
            return None
        if name in self.UPDATE_COMMANDS:
            return self.update_command(name, args)
        if self.engine is None:
            if self.init_error:
                raise CommandError("init_failed", self.init_error)
            raise CommandError("not_ready", "The engine is still starting.")
        handler = self.command_table().get(name)
        if handler is None:
            raise CommandError("unknown_command", f"Unknown command: {name}")
        return await self.on_engine_thread(handler, args)

    async def handle_message(self, writer, line):
        request_id = None
        try:
            message = decode(line)
            request_id = message.get("id")
            name = message.get("cmd")
            args = message.get("args") or {}
            if not isinstance(name, str) or not isinstance(args, dict):
                raise CommandError("bad_request", "'cmd' must be a string and 'args' an object")
            result = await self.run_command(name, args)
            response = {"id": request_id, "ok": True, "result": result}
        except (CommandError, Exception) as error:
            code = getattr(error, "code", None)
            if code is None:
                if isinstance(error, ValueError):
                    code, message_text, details = "bad_request", str(error), {}
                else:
                    print(traceback.format_exc())
                    code, message_text, details = "internal_error", str(error), {}
            else:
                message_text = getattr(error, "message", str(error))
                details = getattr(error, "details", {})
            response = {
                "id": request_id,
                "ok": False,
                "error": {"code": code, "message": message_text, "details": details},
            }
        self.send(writer, encode(response))

    async def authenticate(self, reader):
        """A TCP client's first line must carry the token from the endpoint file."""
        try:
            line = await asyncio.wait_for(reader.readline(), AUTH_TIMEOUT_SECONDS)
            token = decode(line).get("auth")
        except (asyncio.TimeoutError, ConnectionError, asyncio.LimitOverrunError, ValueError):
            return False
        return isinstance(token, str) and hmac.compare_digest(token, self.token)

    async def handle_client(self, reader, writer):
        if self.token is not None and not await self.authenticate(reader):
            print("A connection was refused: it did not send this engine's token.")
            writer.close()
            return
        if not self.had_client:
            print("Window connected.")
        self.clients.add(writer)
        self.had_client = True
        state = None
        if self.engine is not None:
            state = await self.on_engine_thread(self.engine.state)
        self.send(
            writer,
            encode(
                {
                    "event": "hello",
                    "data": {
                        "protocol": PROTOCOL_VERSION,
                        "ready": self.engine is not None,
                        "init_error": self.init_error,
                        "state": state,
                        "update": self.updater.snapshot() if self.updater else None,
                    },
                }
            ),
        )
        try:
            while not self.stopping.is_set():
                try:
                    line = await reader.readline()
                except (ConnectionError, asyncio.LimitOverrunError, ValueError):
                    break
                if not line:
                    break
                if line.strip():
                    # Commands from one client are answered in order.
                    await self.handle_message(writer, line)
        finally:
            self.clients.discard(writer)
            writer.close()

    # -- lifetime ---------------------------------------------------------
    async def listen_unix(self):
        path = self.address
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if len(os.fsencode(path)) > MAX_SOCKET_PATH_BYTES:
            raise SystemExit(f"Socket path is too long for AF_UNIX: {path}")
        if os.path.exists(path):
            if address_in_use(path):
                raise SystemExit(f"Another engine is already listening on {path}")
            os.unlink(path)
        server = await asyncio.start_unix_server(self.handle_client, path=path, limit=1024 * 1024)
        os.chmod(path, 0o600)
        print(f"Engine listening on {path}")
        return server

    async def listen_tcp(self):
        """Loopback only, on a free port; the port and token go to the endpoint file."""
        path = protocol.endpoint_path(self.address)
        if address_in_use(self.address):
            raise SystemExit(f"Another engine is already listening (see {path})")
        self.token = secrets.token_hex(32)
        server = await asyncio.start_server(
            self.handle_client, host="127.0.0.1", port=0, limit=1024 * 1024
        )
        port = server.sockets[0].getsockname()[1]
        write_private_file(
            path, json.dumps({"port": port, "token": self.token, "pid": os.getpid()})
        )
        print(f"Engine listening on 127.0.0.1:{port} ({path})")
        return server

    def remove_address(self):
        """Remove the socket, or the endpoint file if it is still this engine's."""
        if not protocol.is_tcp(self.address):
            path = self.address
        else:
            path = protocol.endpoint_path(self.address)
            endpoint = protocol.read_endpoint(path)
            if endpoint is None or endpoint[1] != self.token:
                return
        try:
            os.unlink(path)
        except OSError:
            pass

    def install_signal_handlers(self):
        if threading.current_thread() is not threading.main_thread():
            return
        for signum in (signal.SIGINT, signal.SIGTERM):
            try:
                self.loop.add_signal_handler(signum, self.stopping.set)
            except NotImplementedError:  # Windows' event loop has no signal handlers
                signal.signal(
                    signum, lambda *_: self.loop.call_soon_threadsafe(self.stopping.set)
                )

    async def serve(self):
        self.loop = asyncio.get_running_loop()
        self.stopping = asyncio.Event()
        if protocol.is_tcp(self.address):
            server = await self.listen_tcp()
        else:
            server = await self.listen_unix()
        self.install_signal_handlers()
        # Only once listening: a second engine started while one runs exits above and must not touch its files.
        if self.clean_on_start:
            threading.Thread(target=clean_data_folder, name="clean-data-folder", daemon=True).start()
        if self.updater_factory is not None:
            try:
                self.updater = self.updater_factory(self.emit)
                self.updater.launch()
            except Exception:
                print(traceback.format_exc())
        self.loop.run_in_executor(self.executor, self.init_engine)
        ticker = asyncio.create_task(self.tick_loop())
        try:
            await self.stopping.wait()
        finally:
            ticker.cancel()
            server.close()
            if self.engine is not None:
                try:
                    await asyncio.wait_for(
                        self.on_engine_thread(self.engine.shutdown), SHUTDOWN_TIMEOUT_SECONDS
                    )
                except asyncio.TimeoutError:
                    print(
                        "Engine shutdown did not finish within %.0f s "
                        "(an audio device did not close); exiting anyway."
                        % SHUTDOWN_TIMEOUT_SECONDS
                    )
                except Exception:
                    print(traceback.format_exc())
            for writer in list(self.clients):
                writer.close()
            self.remove_address()
            self.executor.shutdown(wait=False, cancel_futures=True)


def make_updater(emit):
    repo_root = os.path.dirname(PROJECT_ROOT)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from causalvc.update import Updater

    return Updater("realtime", emit)


def clean_data_folder():
    """Drop what older versions unpacked outside the project, and old voice backups (in the background: it can
    be gigabytes)."""
    try:
        from tools.model_import import voice_files

        voice_files.clean_data_folder()
    except Exception as error:  # best effort: never stops the engine
        print(f"Could not clean the voice data folder: {error}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="CausalVC realtime engine server")
    parser.add_argument(
        "--socket",
        default=default_address(),
        help="Unix socket path, or tcp:<endpoint file> (the default on Windows)",
    )
    parser.add_argument(
        "--exit-when-idle",
        type=float,
        metavar="SECONDS",
        help="Exit after no client has been connected for this long",
    )
    options = parser.parse_args(argv)
    server = EngineServer(options.socket, exit_when_idle=options.exit_when_idle, updater_factory=make_updater, clean_on_start=True)
    sys.stdout = LogWriter(server, sys.stdout)
    sys.stderr = LogWriter(server, sys.stderr)
    asyncio.run(server.serve())
    print("Engine stopped.")
    sys.stdout.flush()
    sys.stderr.flush()
    # Exit now: a worker thread stuck in an audio driver, or library threads
    # (JACK, CUDA), would otherwise keep the process alive at interpreter exit.
    os._exit(0)


if __name__ == "__main__":
    if os.name == "nt":
        # PortAudio's ASIO build (shipped with sounddevice) lists ASIO drivers too;
        # CAUSALVC_ASIO=0 keeps the plain build for a driver that misbehaves.
        if os.environ.get("CAUSALVC_ASIO", "1") != "0":
            os.environ.setdefault("SD_ENABLE_ASIO", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ["OMP_NUM_THREADS"] = "4"
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    open_startup_log()
    # Load PyTorch first, on the main thread. On Windows, AMD's ROCm build can fail to initialise
    # (error 1114) when other libraries' DLLs are loaded before it (NumPy, sounddevice's ASIO
    # build) or when it is loaded from a worker thread, as the engine otherwise does. A failure
    # here is reported by init_engine, which loads it again and explains what to do.
    try:
        import torch  # noqa: F401
    except Exception:
        print("PyTorch did not load on the main thread (the engine tries again):\n" + traceback.format_exc())
    main()
