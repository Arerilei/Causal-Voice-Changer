"""Headless realtime engine for CausalVC voices.

Model and device discovery, settings, stream routing, conversion, file input
and recording.  Front ends talk to it through ``engine.server``.

A CausalVC voice converts each block as it arrives and its output is already
continuous from block to block, so there is no context window, splice or
pitch cache here: a block goes in, the same number of samples comes out.

Threading: every public method is called from one command thread (the
server serializes commands and ``tick``).  PortAudio callbacks, the native
JACK worker, and the file decoder only touch the audio buffers and the
``latest_*`` meter values.
"""

import dataclasses
import gc
import json
import math
import os
import queue
import shutil
import subprocess
import threading
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi
import sounddevice as sd
import torch

from engine.devices import DeviceCatalog
from engine.gpu import Device, backend_label, cuda_indices, default_index, gpu_name
from engine.settings import (
    DEFAULT_RECORDING_FOLDER,
    MODEL_SETTING_KEYS,
    FORMERLY_PER_VOICE_KEYS,
    look_back_seconds,
    saved_setting_keys,
    PERFORMANCE_DEFAULT_KEYS,
    CLEANUP_DEFAULT_KEYS,
    PITCH_CURVE_KEYS,
    PITCH_MAP_KEYS,
    PROJECT_ROOT,
    RESETTABLE_MODEL_SETTING_KEYS,
    RESTART_SETTING_KEYS,
    VOICE_CHECKPOINT_KEY,
    EngineSettings,
    coerce_setting,
    has_model_settings,
    load_pitch_curves,
    load_settings,
    load_voice_settings,
    migrate_voice_settings,
    model_settings_from,
    model_settings_to_save,
    sanitize_curve_points,
    save_pitch_curves,
    save_settings,
    save_voice_settings,
)
from engine.version import APP_TITLE, BUILD_LABEL
from infer import causalvc_backend
from tools.audio_fifo import AudioFrameFifo, BlockQueue, OutputSeam, enqueue_latest
from tools.audio_thread import boost_audio_thread
from tools.output_reserve import OutputReserve
from tools.audio_routing import (
    ASIO_API,
    JACK_API,
    check_options,
    uses_frame_fifo,
    scatter_mono,
    select_channels,
    stream_options,
)
from tools.file_audio_source import FileAudioSource
from tools.model_import import ModelImportError, import_models, voice_files
from causalvc import merge as voice_merge
from causalvc import upgrades as voice_upgrades
from tools import asio as asio_driver
from tools import hushwire, rnnoise
from tools.limiter import SAFETY_KNEE, PeakLimiter, soft_clip
from tools.formant import FormantShifter, DELAY_SECONDS as FORMANT_SHIFTER_DELAY
from tools.lowpass import OutputLowPass
from tools.noise_gate import NoiseGate
from tools.treble_softener import TrebleSoftener, DELAY_SECONDS as TREBLE_SOFTENER_DELAY
from tools.loudness import CHANNEL_SUM_TARGETS, TARGETS_LUFS, LoudnessMeter, channel_offset_db
from tools.model_registry import (
    TrashError,
    discover_models,
    VoiceGroup,
    embedded_settings,
    group_voices,
    is_antialiased,
    model_name_problem,
    move_to_trash,
    remove_if_empty,
    rename_model,
    voice_folder_name,
)
from tools.wav_recorder import WavRecorder

MODELS_ROOT = os.path.join(PROJECT_ROOT, "models")
MODEL_SETTINGS_SAVE_DELAY_SECONDS = 0.25
METER_INTERVAL_SECONDS = 0.1
#: RNNoise's own output delay: one 10 ms frame of buffering plus its 10 ms
#: window overlap (960 samples, measured on real speech; tests/test_rnnoise.py).
RNNOISE_DELAY_SECONDS = 0.020
#: Audio queued for an output beyond one chunk plus this margin is a standing
#: backlog: a moment when inference fell behind leaves extra audio queued
#: that, with input and output running at the same rate, never drains.  It
#: is trimmed by dropping silent blocks (see ``queue_output``).  The margin
#: is at least twice the recent inference time, so trimming never leaves the
#: output at risk of running dry.
BACKLOG_MARGIN_SECONDS = 0.010
#: Less than this is not worth a cut (1 ms at 48 kHz).
BACKLOG_SMALLEST_CUT = 48
#: Post-gain peak below which a block counts as silence (-60 dBFS: safely above
#: neural decoder silence even at +24 dB output gain, well below whispers).
BACKLOG_SILENCE_PEAK = 1e-3
#: Linear ramp applied to the first kept block after dropping non-zero silence (2 ms at 48 kHz).
BACKLOG_RAMP_SAMPLES = 96
#: Raw input kept for a denoiser whose delay is longer than the voice's lookahead can hide (50 ms at 48 kHz).
RAW_HISTORY_SAMPLES = 2400
#: Smooth cosine crossfade applied on the first block after hot-swapping voices (10 ms at 48 kHz).
SWAP_FADE_SAMPLES = 480
#: Without Fast GPU replay, the share of a chunk's length its conversion may take before the chunk
#: is lengthened (the rest is left for denoising, the output effects and scheduling).
FIT_BLOCK_SHARE = 0.6
FIT_BLOCK_MAX_SECONDS = 0.2
BLOCK_STEP_FRAMES = 960
#: Gentle subsonic/plosive high-pass cutoff for VC input (keeps 32 Hz vocal fry harmonics intact).
INPUT_HPF_HZ = 45.0
#: How often a growing underrun count is logged.
UNDERRUN_LOG_SECONDS = 5.0
#: A device latency above this is a bogus report, not a real buffer: some
#: PipeWire JACK nodes make PortAudio report 2**32 - period frames (~89478 s).
MAX_PLAUSIBLE_STREAM_LATENCY = 2.0
FUNCTIONS = {"vc": "vc", "passthrough": "im"}


class EngineError(Exception):
    """An error a front end can show; ``code`` is stable and translatable."""

    def __init__(self, code, message, **details):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details


def printt(strr, *args):
    if len(args) == 0:
        print(strr)
    else:
        print(strr % args)


def plausible_stream_latency(latency):
    """The device's reported latency in seconds, or 0.0 if it is impossible."""
    if isinstance(latency, (tuple, list)):
        latency = latency[-1] if latency else None
    try:
        latency = float(latency)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(latency) or not 0.0 <= latency <= MAX_PLAUSIBLE_STREAM_LATENCY:
        printt("Ignoring the device's reported latency of %.3f s: not plausible", latency)
        return 0.0
    return latency


def stream_side_latency(stream, side):
    """Input or output buffer latency of ``stream`` in seconds, or 0.0."""
    if stream is None:
        return 0.0
    latency = getattr(stream, "latency", None)
    if isinstance(latency, (tuple, list)):
        if not latency:
            return 0.0
        latency = latency[0] if side == "input" else latency[-1]
    return plausible_stream_latency(latency)


def peak_meter(samples):
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    peak_db = 20.0 * np.log10(max(peak, 1e-6))
    return float(np.clip((peak_db + 60.0) / 60.0, 0.0, 1.0))


def _to_mono(indata):
    """Fast zero-overhead mono fold-down (replaces librosa.to_mono on the realtime audio thread)."""
    arr = np.asarray(indata, dtype=np.float32)
    if arr.ndim == 1:
        return arr.copy()
    if arr.shape[1] == 1:
        return arr[:, 0].copy()
    return arr.mean(axis=1, dtype=np.float32)


def settle_garbage():
    """Collect garbage, then exclude everything alive from later collections (``gc.freeze``).

    A full collection walks every object (~75 ms with a voice loaded) while holding the GIL, so
    one that falls during a stream stalls the audio thread long enough to leave audio queued for
    good. Frozen, a collection only walks what was made since (well under 1 ms). Called as a
    stream starts and after a hot swap builds its voice; ``stop`` unfreezes."""
    gc.collect()
    gc.freeze()


def _voice_block_multiple(voice):
    multiple = getattr(voice, "block_multiple", None)
    if isinstance(multiple, int) and not isinstance(multiple, bool) and multiple > 0:
        return multiple
    return causalvc_backend.BLOCK_MULTIPLE


class RealtimeEngine:
    def __init__(self, emit):
        """``emit(event, payload)`` delivers events to connected clients."""
        self.emit = emit
        self.config = Device()
        self.auto_gpu_index = default_index()
        printt(APP_TITLE)
        printt(BUILD_LABEL)
        self.running = False
        self.function = "vc"
        self.delay_time = 0.0
        self.samplerate = None
        self.input_channels = 1
        self.output_channels = 2
        self.input_api = ""
        self.output_api = ""
        self.monitor_api = ""
        self.input_selectors = []
        self.output_selectors = []
        self.monitor_selectors = []
        self.monitor_device_index = None
        #: The monitor is on the same ASIO device as the input or output and shares its stream.
        self.monitor_shares_asio = False
        #: What the ASIO driver accepts, per PortAudio device (read while idle).
        self.asio_sizes = {}
        #: The ASIO buffer the driver actually delivers, in samples (from its callbacks).
        self.asio_frames = None
        self.reported_asio_frames = None
        #: The latency asked of ASIO streams this run ("low" or seconds).
        self.asio_latency = None
        self.stream = None
        self.input_stream = None
        self.output_stream = None
        self.monitor_stream = None
        self.output_queue = None
        self.monitor_queue = None
        self.native_input_fifo = None
        self.native_worker_stop = None
        self.native_worker_wakeup = None
        self.native_worker = None
        self.last_input_meter_update = 0.0
        self.last_output_meter_update = 0.0
        self.latest_input_meter = 0.0
        self.latest_output_meter = 0.0
        self.latest_monitor_meter = 0.0
        self.latest_input_pitch_hz = 0.0
        self.latest_output_pitch_hz = 0.0
        self.latest_infer_time = 0
        #: Silence dropped to drain a standing output backlog, in frames.
        self.trimmed_frames = 0
        #: Output callbacks that found less audio queued than they needed,
        #: counted once audio has started flowing (reset per stream).
        self.output_underruns = 0
        self.logged_underruns = 0
        self.underrun_logged_at = 0.0
        self.output_flowing = False
        #: The input denoiser in use (RNNoise or Hushwire), or None; read by the audio callback.
        self.active_denoiser = None
        self.active_denoise_method = None
        self.active_denoise_delay = 0.0
        self.active_denoise_reported_delay = 0.0
        self.parallel_denoise_active = False
        #: How late the voice hears the raw mic while the denoiser runs in its lookahead, in samples (parallel_hold).
        self.raw_hold = 0
        #: Denoisers built for the current stream, by method (switching back keeps their state).
        self.denoisers = {}
        self.denoise_lock = threading.RLock()
        #: The treble softener on the converted voice, or None; read by the audio callback.
        self.treble_softener = None
        #: The streaming formant shifter on the converted voice, or None; read by the audio callback.
        self.formant_shifter = None
        #: The 13 kHz stopband Chebyshev-II output low-pass filter, or None.
        self.output_lpf = None
        #: Hushwire's model download: None, "downloading" or "failed".
        self.hushwire_download = None
        self.recorder = WavRecorder()
        self.file_audio_source = None
        self.file_input_path = ""
        self.file_state = (False, False)
        self.pending_model_settings_name = None
        self.model_settings_save_due = 0.0
        #: Live merge preview state (preview_merge / stop_merge_preview).
        self.merge_preview_session = None
        self.merge_preview_voices = None
        self.merge_preview_active_index = False
        self._pre_preview_settings = None
        #: Every voice's saved settings (configs/voice_settings.json), by name.
        self.voice_settings = load_voice_settings()
        #: Saved named custom pitch curve presets (configs/pitch_curves.json).
        self.pitch_curves = load_pitch_curves()
        self.ffmpeg_path = shutil.which("ffmpeg") or os.path.join(
            PROJECT_ROOT, "tools", "ffmpeg", "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
        )
        os.makedirs(MODELS_ROOT, exist_ok=True)
        self.devices = DeviceCatalog(sd)
        self.refresh_gpu_options()
        self.refresh_models()
        self.devices.refresh()
        self.settings = load_settings()
        self.normalize_settings()
        self.migrate_voice_settings()
        self.adopt_former_voice_settings()
        self.settings.__dict__.update(self.model_settings_for(self.settings.model_name))
        self.log_startup_diagnostics()

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------
    def state(self):
        source = self.file_audio_source
        return {
            "running": self.running,
            "function": "passthrough" if self.function == "im" else "vc",
            "settings": self.settings.to_dict(),
            "models": [
                {
                    "name": model.name,
                    "model_file": model.model_path.name,
                    # The folder the voice's file is in (a checkpoint shares its voice's folder).
                    "folder": str(model.model_path.parent.resolve()),
                    "size_bytes": model.size_bytes,
                    "modified": int(model.modified),
                    # Voices with the same value can be merged together (null: cannot be merged).
                    "merge_family": self.merge_family(model),
                    # The voice's file carries an index (its Index slider does something).
                    "has_index": self.has_index(model),
                    # The voice this checkpoint belongs to, and the training step in its name (or null).
                    "voice": model.voice,
                    "step": model.step,
                    # What an update or a rebuild would bring this checkpoint (causalvc.upgrades).
                    "upgrade": self.upgrade_status(model),
                }
                for model in self.models
            ],
            "voices": self.state_voices(),
            "pitch_curves": dict(getattr(self, "pitch_curves", {})),
            "devices": self.devices.to_dict(),
            "gpus": self.gpu_options,
            "samplerate": self.samplerate if self.running else None,
            "delay_ms": int(np.round(self.delay_time * 1000)) if self.running else None,
            "recording": self.recorder.active,
            "file": {
                "path": self.file_input_path or None,
                "duration": source.duration if source else None,
                "playing": bool(source and source.playing),
            },
            "ffmpeg": os.path.isfile(self.ffmpeg_path),
            # The voice being updated in the background (update_voice), or null.
            "voice_update": getattr(self, "voice_update", None),
            # Active live merge preview (preview_merge), or null.
            "merge_preview": (
                {
                    "voices": [dict(item) for item in self.merge_preview_voices],
                    "has_index": bool(self.merge_preview_session.has_index),
                    "active_index": bool(getattr(self, "merge_preview_active_index", False)),
                }
                if self.merge_preview_active and getattr(self, "merge_preview_voices", None)
                else None
            ),
            "rnnoise": rnnoise.available(),
            "hushwire": self.hushwire_status(),
            "asio": self.asio_state(),
        }

    def state_voices(self):
        """Each voice once, with its checkpoints (oldest step first) and the one picking the voice loads."""
        return [
            {
                "name": group.name,
                "checkpoints": [entry.name for entry in group.checkpoints],
                "checkpoint": self.voice_checkpoint(group).name,
            }
            for group in self.voice_groups
        ]

    def emit_state(self):
        self.emit("state", self.state())

    def status(self, code, **details):
        self.emit("status", {"code": code, **details})

    # ------------------------------------------------------------------
    # Models, GPUs, devices
    # ------------------------------------------------------------------
    def merge_family(self, model):
        """causalvc.merge.family, remembered per version of the file (state is sent often)."""
        if not model.is_file:
            return None
        cache = self.__dict__.setdefault("merge_families", {})
        key = (str(model.path), model.size_bytes, model.modified)
        if key not in cache:
            cache[key] = voice_merge.family(model.path)
        return cache[key]

    def upgrade_status(self, model):
        """causalvc.upgrades.status for the UI, remembered per version of the file, with whether its update can run,
        whether the voice's training audio is on this machine (`recordings`: else the update estimates from the
        voice itself), and whether the user dismissed or acknowledged what it lists."""
        if not model.is_file:
            return {"level": "none", "tracked": False, "items": [], "can_update": False, "recordings": False,
                    "dismissed": False, "seen": False}
        cache = self.__dict__.setdefault("upgrade_flags", {})
        key = (str(model.path), model.size_bytes, model.modified)
        if key not in cache:
            found = voice_upgrades.status(model.path)
            speaker = None
            if any(item["kind"] == "update" for item in found["items"]):
                try:
                    speaker = voice_files.read_cvc(model.path)["speaker"]
                except (voice_files.VoiceFileError, KeyError):
                    speaker = None
            has_update = any(item["kind"] == "update" for item in found["items"])
            # the update runs either way: from the voice's recordings when they are here, else estimated from the voice
            cache[key] = {**found, "can_update": has_update,
                          "recordings": bool(speaker and voice_upgrades.training_audio(speaker))}
        found = cache[key]
        saved = self.voice_settings.get(model.voice) if isinstance(getattr(self, "voice_settings", None), dict) else None
        saved = saved if isinstance(saved, dict) else {}
        ids = {item["id"] for item in found["items"]}
        dismissed = bool(ids) and ids <= set(saved.get("upgrade_dismissed") or [])
        # seen: the user acknowledged the Library's banner; the voice keeps its badge but no longer calls for attention
        seen = bool(ids) and ids <= set(saved.get("upgrade_seen") or [])
        return {**found, "dismissed": dismissed, "seen": seen}

    def voice_upgrade_ids(self, group):
        return sorted({item["id"] for entry in group.checkpoints for item in self.upgrade_status(entry)["items"]})

    def acknowledge_upgrades(self):
        """The Library's banner was dismissed: what every voice lists now stops calling for attention (the banner
        and the navigation count), while each voice keeps its badge. Something new calls again."""
        for group in self.voice_groups_by_key.values():
            ids = self.voice_upgrade_ids(group)
            if ids:
                self.voice_settings[group.name] = {**self.voice_settings.get(group.name, {}), "upgrade_seen": ids}
        self.save_voice_settings()
        self.emit_state()

    def dismiss_upgrade(self, voice):
        """Stop flagging what a voice's checkpoints list now (something new still shows)."""
        group = self.voice_groups_by_key.get(str(voice).casefold())
        if group is None:
            raise EngineError("no_model", f"Unknown voice: {voice}")
        ids = self.voice_upgrade_ids(group)
        self.voice_settings[group.name] = {**self.voice_settings.get(group.name, {}), "upgrade_dismissed": ids}
        self.save_voice_settings()
        self.emit_state()

    def update_voice(self, voice, audio=None):
        """Bring every checkpoint of a voice up to date in place (causalvc.upgrades.update_voice), in the
        background: measured from `audio` (a folder or file of the voice's own recordings), else from the
        training audio its build record names, else (a voice from someone else) estimated from the voice itself.
        Each file is backed up first."""
        group = self.voice_groups_by_key.get(str(voice).casefold())
        if group is None:
            raise EngineError("no_model", f"Unknown voice: {voice}")
        if getattr(self, "voice_update", None):
            raise EngineError("voice_update_busy", "A voice is being updated already.")
        names = {entry.name for entry in group.checkpoints}
        if self.running and self.function == "vc" and (names & self._in_use_model_names()):
            raise EngineError("voice_update_in_use", "Stop converting before updating this voice.")
        paths = [entry.path for entry in group.checkpoints if entry.is_file]
        if not paths:
            raise EngineError("voice_update_failed", "Only voice files (.cvc) can be updated.")
        if audio is None:
            try:
                speaker = voice_files.read_cvc(paths[0])["speaker"]
            except (voice_files.VoiceFileError, KeyError) as error:
                raise EngineError("voice_update_failed", str(error)) from error
            audio = voice_upgrades.training_audio(speaker)  # None: estimated from the voice
        elif not os.path.exists(audio):
            raise EngineError("voice_needs_audio", f"{audio} does not exist.", voice=group.name)
        backup = voice_files.backup_folder() / f"{group.name}-{time.strftime('%Y%m%d-%H%M%S')}"
        self.voice_update = group.name
        self.status("voice_updating", voice=group.name)
        self.emit_state()
        # on the CPU while a stream runs, so the update can't take GPU memory or time from live audio
        device = str(self.config.device) if str(self.config.device).startswith("cuda") and not self.running else "cpu"

        def run():
            try:
                done = voice_upgrades.update_voice(paths, audio, device, backup)
            except Exception as error:
                printt("Updating %s failed: %s", group.name, error)
                result = ("error", {"code": "voice_update_failed", "message": str(error), "voice": group.name})
            else:
                printt("Updated %s (%s); the old files are in %s", group.name, ", ".join(done) or "nothing to do", backup)
                try:
                    voice_files.prune_backups()
                except OSError as error:  # only housekeeping: the update itself is done
                    printt("Could not remove old voice backups: %s", error)
                result = ("status", {"code": "voice_updated", "voice": group.name, "backup": str(backup)})
            self.voice_update_result = result  # tick() reloads the models and reports it, on the command thread

        threading.Thread(target=run, name="voice-update", daemon=True).start()

    def finish_voice_update(self):
        """On the command thread (tick): once update_voice's background job is done, reload and report it."""
        result = getattr(self, "voice_update_result", None)
        if result is None:
            return
        self.voice_update_result = None
        self.voice_update = None
        self.reload_models()
        self.emit(*result)

    def has_index(self, model):
        cache = self.__dict__.setdefault("index_flags", {})
        key = (str(model.path), model.size_bytes, model.modified)
        if key not in cache:
            try:
                with zipfile.ZipFile(model.path) as archive:
                    cache[key] = "index.pt" in archive.namelist()
            except (OSError, zipfile.BadZipFile):
                cache[key] = False
        return cache[key]

    def merge_models(self, voices, new_name):
        """Write a new voice that is a weighted average of ``voices`` ([{"name", "strength"}])
        into models/NEW_NAME/, with the first voice's settings, and select it."""
        if not isinstance(voices, list) or not all(
            isinstance(item, dict) and isinstance(item.get("name"), str)
            and isinstance(item.get("strength"), (int, float)) and not isinstance(item.get("strength"), bool)
            for item in voices
        ):
            raise EngineError("bad_request", "voices must be a list of {name, strength}")
        problem = model_name_problem(new_name)
        if problem is not None:
            raise EngineError("bad_model_name", f"Invalid model name: {new_name!r}", reason=problem)
        clash = next((other for other in self.models_by_name if other.casefold() == new_name.casefold()), None)
        if clash is not None:
            raise EngineError("model_name_taken", f"A model named {clash} already exists.")
        chosen = [item for item in voices if item["strength"] > 0]
        names = [item["name"] for item in chosen]
        if len(chosen) < 2 or len(set(names)) < len(names):
            raise EngineError("merge_failed", "Choose at least two different voices with a strength above zero.")
        models = []
        for name in names:
            model = self.models_by_name.get(name)
            if model is None:
                raise EngineError("no_model", f"Unknown model: {name}")
            models.append(model)
        families = {self.merge_family(model) for model in models}
        if None in families or len(families) != 1:
            raise EngineError("merge_incompatible", "These voices cannot be merged: they were built differently.")
        self.flush_model_settings_save(force=True)
        # While live-previewing a merge, carry over the live settings the user actually auditioned.
        chosen_settings = (
            model_settings_to_save(self.settings)
            if self.merge_preview_active
            else model_settings_to_save(self.model_settings_for(names[0]))
        )
        settings = json.dumps(chosen_settings, indent=2).encode()
        target = voice_files.voice_folder(MODELS_ROOT, voice_folder_name(new_name)) / f"{new_name}{voice_files.CVC_SUFFIX}"
        if target.exists():
            raise EngineError("model_name_taken", f"{target.name} already exists.")
        self.status("merging_models")
        try:
            voice_merge.merge([(model.path, item["strength"]) for model, item in zip(models, chosen)],
                              target, new_name, settings)
        except voice_merge.MergeError as error:
            raise EngineError("merge_incompatible", str(error)) from error
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            raise EngineError("merge_failed", f"Could not merge: {error}") from error
        printt("Merged %s into %s", ", ".join(f"{item['name']} ({item['strength']:g})" for item in chosen), new_name)
        self.refresh_models()
        self.update_settings({"model_name": new_name})
        self.status("model_merged", name=new_name)
        self.emit_state()
        return new_name

    @property
    def merge_preview_active(self):
        return getattr(self, "merge_preview_session", None) is not None

    def _in_use_model_names(self):
        """Model names actively converting (including every source voice of an active merge preview)."""
        names = {self.settings.model_name}
        for item in getattr(self, "merge_preview_voices", None) or ():
            names.add(item["name"])
        return names

    def _clear_merge_preview(self, restore_settings=True):
        had_session = getattr(self, "merge_preview_session", None) is not None
        self.merge_preview_session = None
        self.merge_preview_voices = None
        self.merge_preview_active_index = False
        saved = getattr(self, "_pre_preview_settings", None)
        self._pre_preview_settings = None
        if restore_settings and saved is not None:
            self.settings.__dict__.update(saved)
        if had_session and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _validate_preview_voices(self, voices):
        if not isinstance(voices, list) or not all(
            isinstance(item, dict)
            and isinstance(item.get("name"), str)
            and isinstance(item.get("strength"), (int, float))
            and not isinstance(item.get("strength"), bool)
            and math.isfinite(item.get("strength"))
            and item.get("strength") >= 0
            for item in voices
        ):
            raise EngineError("bad_request", "voices must be a list of {name, strength >= 0}")
        names = [item["name"] for item in voices]
        strengths = [float(item["strength"]) for item in voices]
        if len(voices) < 2 or len(set(names)) < len(names):
            raise EngineError("merge_failed", "Choose at least two different voices to preview.")
        if sum(strengths) <= 0:
            raise EngineError("merge_failed", "Give at least one voice a strength above zero.")
        models = []
        updating = getattr(self, "voice_update", None)
        for name in names:
            model = self.models_by_name.get(name)
            if model is None:
                raise EngineError("no_model", f"Unknown model: {name}")
            if not model.model_path.is_file():
                raise EngineError(
                    "model_file_missing",
                    f"Voice file not found: {model.model_path}",
                    path=str(model.model_path),
                )
            if updating and model.voice.casefold() == updating.casefold():
                raise EngineError(
                    "voice_updating",
                    "This voice is being updated; it can be used in a moment.",
                    model=model.name,
                )
            models.append(model)
        families = {self.merge_family(model) for model in models}
        if None in families or len(families) != 1:
            raise EngineError("merge_incompatible", "These voices cannot be merged: they were built differently.")
        spec = [{"name": n, "strength": s} for n, s in zip(names, strengths)]
        return models, names, strengths, spec

    def build_preview_voice(self, session, strengths, first_model, voice_settings=None):
        get = voice_settings.__getitem__ if voice_settings is not None else lambda key: getattr(self.settings, key)
        try:
            voice = causalvc_backend.CausalVC(
                get("pitch"),
                str(first_model.model_path),
                self.config.device,
                *(get(key) for key in PITCH_MAP_KEYS),
                cuda_graphs=self.settings.cuda_graphs,
                index_rate=get("index_rate"),
                content_look_back=look_back_seconds(self.settings.content_look_back),
                pitch_curve_mode=get("pitch_curve_mode"),
                pitch_curve_strength=get("pitch_curve_strength"),
                pitch_curve_pivot_hz=self.settings.pitch_baseline_hz,
                pitch_curve_points=get("pitch_curve_points"),
                vowel_smoothing=self.settings.vowel_smoothing,
                creak_repair=self.settings.creak_repair,
                merge_session=session,
                merge_strengths=strengths,
            )
        except voice_merge.MergeError as error:
            raise EngineError("merge_incompatible", str(error)) from error
        except Exception as error:
            raise EngineError("merge_failed", f"Could not preview merge: {error}") from error
        if voice_settings is not None and not self._has_saved_output_lpf(first_model):
            voice_settings["output_lpf"] = not getattr(voice, "is_antialiased", False)
        return voice

    def preview_merge(self, voices):
        """Audition a live voice merge in memory without writing a .cvc file.

        When the same set of voices is already being previewed, updates the live decoder weights,
        tone_ref, and index in place (~4 ms on GPU, no CUDA graph recapture). Otherwise loads the
        source voices and hot-swaps (or starts conversion) into the live blend.
        """
        models, names, strengths, spec = self._validate_preview_voices(voices)
        session = getattr(self, "merge_preview_session", None)
        prev_names = [item["name"] for item in (getattr(self, "merge_preview_voices", None) or ())]
        if self.running and self.function == "vc" and session is not None and prev_names == names:
            try:
                staged = session.stage(strengths)
                with self.voice_lock:
                    active_index = self.voice.apply_merge_staged(session, staged)
            except voice_merge.MergeError as error:
                raise EngineError("merge_failed", str(error)) from error
            except Exception as error:
                raise EngineError("merge_failed", f"Could not update merge preview: {error}") from error
            self.merge_preview_voices = spec
            self.merge_preview_active_index = bool(active_index)
            self.emit_state()
            return {"voices": spec, "active_index": self.merge_preview_active_index}

        self.apply_selected_gpu()
        already_previewing = self.merge_preview_active
        if already_previewing:
            pre_preview = getattr(self, "_pre_preview_settings", None)
            preview_settings = None  # keep live preview pitch/gain while changing a slot's voice
        else:
            self.flush_model_settings_save(force=True)
            pre_preview = self.settings.model_dict()
            preview_settings = self.model_settings_for(names[0])

        try:
            new_session = voice_merge.MergeSession([m.path for m in models], device=str(self.config.device))
        except voice_merge.MergeError as error:
            raise EngineError("merge_incompatible", str(error)) from error
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            raise EngineError("merge_failed", f"Could not load voices for preview: {error}") from error

        # Hot-swap seamlessly when already converting live audio.
        if self.running and self.function == "vc" and hasattr(self, "voice"):
            self.status("preparing")
            voice = self.build_preview_voice(new_session, strengths, models[0], voice_settings=preview_settings)
            block_frame = self.block_frame
            if block_frame % _voice_block_multiple(voice) == 0:
                try:
                    voice.warm(block_frame, record=False)
                    voice.record(block_frame)
                    settle_garbage()
                    with self.voice_lock:
                        old, self.voice = self.voice, voice
                        if hasattr(voice, "copy_frontend_state"):
                            voice.copy_frontend_state(old)
                        old_gain_ratio = 1.0
                        if preview_settings is not None:
                            old_out_db = self.settings.output_gain_db
                            new_out_db = preview_settings.get("output_gain_db", old_out_db)
                            old_gain_ratio = float(10.0 ** ((old_out_db - new_out_db) / 20.0))
                            self._pre_preview_settings = pre_preview
                            self.settings.__dict__.update(preview_settings)
                        self.merge_preview_session = new_session
                        self.merge_preview_voices = spec
                        self.merge_preview_active_index = bool(getattr(voice, "active_index", False))
                        self._swap_old_voice = (old, old_gain_ratio)
                        self._swap_fade_pending = True
                        self._update_delay_after_swap(old, voice)
                except Exception as error:
                    raise EngineError("merge_failed", f"Could not preview merge: {error}") from error
                if getattr(self, "loudness", None) is not None:
                    self.loudness.reset()
                if getattr(self, "output_lpf", None) is not None:
                    self.output_lpf.reset_air_shape()
                self.refresh_formant_shifter()
                self.refresh_output_lpf()
                printt(
                    "Live merge preview: %s",
                    ", ".join(f"{item['name']} ({item['strength']:g})" for item in spec),
                )
                self.status("merge_preview_started")
                self.emit_state()
                return {"voices": spec, "active_index": self.merge_preview_active_index}
            del voice

        # Cold start (idle, passthrough, or incompatible block multiple): start VC directly in preview mode.
        cold_settings = self.settings.model_dict() if preview_settings is None else preview_settings
        if self.running or self.output_stream is not None:
            self.stop()
        if self.file_source_active:
            if not self.file_input_path:
                raise EngineError("no_audio_file", "Select an audio file first.")
            if not os.path.isfile(self.ffmpeg_path):
                raise EngineError("ffmpeg_missing", "FFmpeg was not found.")
        self.set_devices()
        self.function = "vc"
        self.status("preparing")
        try:
            self._pre_preview_settings = pre_preview
            if cold_settings is not None:
                self.settings.__dict__.update(cold_settings)
            torch.cuda.empty_cache()
            self.voice = self.build_preview_voice(new_session, strengths, models[0])
            if not self._has_saved_output_lpf(models[0]):
                self.settings.output_lpf = not getattr(self.voice, "is_antialiased", False)
            self.merge_preview_session = new_session
            self.merge_preview_voices = spec
            self.merge_preview_active_index = bool(getattr(self.voice, "active_index", False))
            self.input_channels = 1 if self.file_source_active else self.get_device_channels()
            self.output_channels = self.get_output_channels()
            self.prepare_inference(self.get_automatic_samplerate(causalvc_backend.SAMPLE_RATE))
            self.status("starting_audio")
            self.start_stream()
        except EngineError:
            self.stop()
            raise
        except Exception as error:
            printt(traceback.format_exc())
            self.stop()
            raise EngineError("audio_start_failed", str(error)) from error
        if self.stream is not None:
            self.delay_time = self.compute_initial_delay()
        self.refresh_denoiser()
        self.refresh_treble_softener()
        self.refresh_formant_shifter()
        self.refresh_output_lpf()
        printt(
            "Live merge preview: %s",
            ", ".join(f"{item['name']} ({item['strength']:g})" for item in spec),
        )
        self.status("merge_preview_started")
        self.emit_state()
        return {"voices": spec, "active_index": self.merge_preview_active_index}

    def stop_merge_preview(self):
        """Leave live merge preview and hot-swap back to the normal selected voice."""
        if not self.merge_preview_active:
            self.emit_state()
            return
        restore = getattr(self, "_pre_preview_settings", None)
        self._clear_merge_preview(restore_settings=False)
        if self.running and self.function == "vc":
            model = self.models_by_name.get(self.settings.model_name)
            if model is not None:
                target_settings = dict(restore) if restore is not None else self.model_settings_for(model.name)
                try:
                    swapped = self.swap_voice(model, checkpoint=False, voice_settings=target_settings)
                except EngineError:
                    if restore is not None:
                        self.settings.__dict__.update(restore)
                    self.stop()
                    raise
                if not swapped:
                    if restore is not None:
                        self.settings.__dict__.update(restore)
                    self.stop()
            else:
                if restore is not None:
                    self.settings.__dict__.update(restore)
                self.stop()
        elif restore is not None:
            self.settings.__dict__.update(restore)
        self.status("merge_preview_stopped")
        self.emit_state()

    def refresh_models(self):
        self.models = discover_models(MODELS_ROOT)
        self.models_by_name = {model.name: model for model in self.models}
        self.voice_groups = group_voices(self.models)
        self.voice_groups_by_key = {group.name.casefold(): group for group in self.voice_groups}

    def voice_group(self, model_name):
        """The voice (``VoiceGroup``) a checkpoint belongs to, or None for an unknown model."""
        model = self.models_by_name.get(model_name)
        return self.voice_groups_by_key.get(model.voice.casefold()) if model else None

    def voice_checkpoint(self, group):
        """The checkpoint picking ``group`` loads: the one picked last, else the newest."""
        picked = self.voice_settings.get(group.name, {}).get(VOICE_CHECKPOINT_KEY)
        return next((entry for entry in group.checkpoints if entry.name == picked), group.latest)

    def remember_checkpoint(self, model_name):
        """Remember ``model_name`` as its voice's picked checkpoint (forgotten when it is the newest,
        so a checkpoint saved later is picked instead)."""
        group = self.voice_group(model_name)
        if group is None or len(group.checkpoints) < 2:
            return
        entry = self.voice_settings.get(group.name, {})
        if model_name == group.latest.name:
            if VOICE_CHECKPOINT_KEY not in entry:
                return
            entry = {key: value for key, value in entry.items() if key != VOICE_CHECKPOINT_KEY}
        elif entry.get(VOICE_CHECKPOINT_KEY) == model_name:
            return
        else:
            entry = {**entry, VOICE_CHECKPOINT_KEY: model_name}
        if entry:
            self.voice_settings[group.name] = entry
        else:
            self.voice_settings.pop(group.name, None)
        self.save_voice_settings()

    def migrate_voice_settings(self):
        """Settings saved per checkpoint (before checkpoints were grouped) become their voice's."""
        if migrate_voice_settings(self.voice_settings, self.voice_groups, self.settings.model_name):
            self.save_voice_settings()

    def adopt_former_voice_settings(self):
        """Input gain and vowel smoothing used to be saved per voice: the voice in use passes its values on to the
        now-global settings, once (from then on engine.json holds them)."""
        group = self.voice_group(self.settings.model_name)
        saved = self.voice_settings.get(group.name) if group is not None else None
        if not isinstance(saved, dict):
            return
        in_config = saved_setting_keys()
        adopted = False
        for key in FORMERLY_PER_VOICE_KEYS:
            if key in in_config or key not in saved:
                continue
            try:
                setattr(self.settings, key, coerce_setting(key, saved[key]))
                adopted = True
            except SettingError:
                continue
        if adopted:
            self.save_global_settings()

    def model_settings_for(self, model_name):
        """A voice's settings, shared by its checkpoints: the ones saved for the voice here, else the
        ones its checkpoints came with (the newest that carries any)."""
        group = self.voice_group(model_name)
        if group is None:
            return model_settings_from(None)
        saved = self.voice_settings.get(group.name)
        if has_model_settings(saved):
            source = saved
        else:
            source = next(
                (carried for entry in reversed(group.checkpoints) if (carried := embedded_settings(entry)) is not None),
                None,
            )
        values = model_settings_from(source)
        if not (isinstance(source, dict) and "output_lpf" in source):
            # Unless chosen for this voice, reshaping follows the voice (off for v4.5 and later) from the moment
            # it is selected, not only once it loads: else a setting saved before then keeps it on for good.
            model = getattr(self, "models_by_name", {}).get(model_name) or group.latest
            antialiased = is_antialiased(model)
            if antialiased is not None:
                values["output_lpf"] = not antialiased
        return values

    def save_voice_settings(self):
        try:
            save_voice_settings(self.voice_settings)
        except OSError as error:
            printt("Could not save voice settings: %s", error)

    def refresh_gpu_options(self):
        self.gpu_options = [{"id": "auto", "label": None}]
        for index in cuda_indices():
            self.gpu_options.append(
                {
                    "id": str(index),
                    "label": f"GPU {index} — {gpu_name(index)}",
                }
            )

    def apply_selected_gpu(self):
        gpu = self.settings.gpu
        index = self.auto_gpu_index if gpu == "auto" else int(gpu)
        if index is None:
            return
        try:
            self.config.select_cuda_device(index)
        except ValueError as error:
            raise EngineError("gpu_invalid", str(error)) from error

    def normalize_settings(self):
        """Point saved model/device/GPU choices at ones that exist now."""
        settings = self.settings
        if settings.model_name not in self.models_by_name:
            settings.model_name = self.models[0].name if self.models else ""
        settings.input_device = self.devices.resolve(settings.input_device, "input")
        settings.output_device = self.devices.resolve(settings.output_device, "output")
        settings.monitor_device = self.devices.resolve_monitor(settings.monitor_device)
        if settings.gpu not in {option["id"] for option in self.gpu_options}:
            settings.gpu = "auto"

    def reload_models(self):
        self.flush_model_settings_save(force=True)
        previous = self.settings.model_name
        self.refresh_models()
        self.normalize_settings()
        self.migrate_voice_settings()
        if self.merge_preview_active:
            preview_names = [item["name"] for item in (self.merge_preview_voices or ())]
            if any(name not in self.models_by_name for name in preview_names):
                self.stop_merge_preview()
                return
            self.emit_state()
            return
        if self.settings.model_name != previous and self.running:
            self.stop()
            self.status("settings_changed")
        self.settings.__dict__.update(self.model_settings_for(self.settings.model_name))
        self.emit_state()

    def import_model(self, paths):
        """Install dropped voice files (.cvc, or older .causalvc.json) into models/ and select the first."""
        if not isinstance(paths, list) or not all(isinstance(path, str) for path in paths):
            raise EngineError("bad_request", "paths must be a list of strings")
        self.status("importing_model")
        try:
            names = import_models(paths, MODELS_ROOT)
        except ModelImportError as error:
            raise EngineError(error.code, error.message) from error
        printt("Imported model(s): %s", ", ".join(names))
        self.refresh_models()
        self.update_settings({"model_name": names[0]})
        self.status("model_imported", names=names)
        self.emit_state()
        return names

    def export_model(self, name, path):
        """Write a voice as one .cvc file at ``path``, with its settings, to share."""
        model = self.models_by_name.get(name)
        if model is None:
            raise EngineError("no_model", f"No model named {name}.")
        if not isinstance(path, str) or not os.path.isabs(path):
            raise EngineError("bad_request", "path must be an absolute file path")
        if not path.lower().endswith(voice_files.CVC_SUFFIX):
            path += voice_files.CVC_SUFFIX
        self.flush_model_settings_save(force=True)  # its settings go along
        settings = json.dumps(model_settings_to_save(self.model_settings_for(name)), indent=2).encode()
        try:
            if model.is_file:
                written = voice_files.copy_with_settings(model.path, path, settings)
            else:  # an older voice folder
                written = voice_files.folder_to_cvc(model.path, path, settings=False, name=name)
                voice_files.copy_with_settings(written, written, settings)
        except (OSError, ValueError, KeyError) as error:
            raise EngineError("export_failed", f"Could not write {path}: {error}") from error
        printt("Exported %s to %s", name, written)
        self.status("model_exported", name=name, path=str(written))
        return str(written)

    def delete_model(self, name):
        """Move a voice (its .cvc, or an older voice's folder) to the Trash, and its voice's folder
        once that is empty; another is selected if needed."""
        model = self.models_by_name.get(name)
        if model is None:
            raise EngineError("no_model", f"Unknown model: {name}")
        if self.running and self.function == "vc" and name in self._in_use_model_names():
            raise EngineError("model_in_use", "Stop converting before deleting this model.")
        self.flush_model_settings_save(force=True)
        try:
            move_to_trash(model.path)
        except (OSError, subprocess.SubprocessError, TrashError) as error:
            raise EngineError("delete_failed", str(error), model=name) from error
        printt("Moved model to the Trash: %s", model.path)
        if model.is_file:
            remove_if_empty(model.path.parent, MODELS_ROOT)
        group = self.voice_group(name)
        rest = [entry for entry in group.checkpoints if entry.name != name]
        forgot = self.voice_settings.pop(name, None) is not None  # its entry from before checkpoints were grouped
        voice = self.voice_settings.get(group.name)
        if not rest:  # the voice's last checkpoint: its settings go with it
            forgot = self.voice_settings.pop(group.name, None) is not None or forgot
        elif voice is not None and voice.get(VOICE_CHECKPOINT_KEY) == name:
            self.voice_settings[group.name] = {key: value for key, value in voice.items() if key != VOICE_CHECKPOINT_KEY}
            forgot = True
        if forgot:
            self.save_voice_settings()
        if self.settings.model_name == name and rest:  # the selection stays with the voice
            self.settings.model_name = VoiceGroup(group.name, tuple(rest)).latest.name
        self.reload_models()
        self.save_global_settings()
        self.status("model_deleted", name=name)

    def delete_voice(self, voice):
        """Move a voice and all its checkpoints to the Trash: its folder in one piece when that
        holds nothing else, otherwise each checkpoint; the voice's settings go with it."""
        group = self.voice_groups_by_key.get(voice.casefold())
        if group is None:
            raise EngineError("no_model", f"Unknown voice: {voice}")
        names = {entry.name for entry in group.checkpoints}
        if self.running and self.function == "vc" and (names & self._in_use_model_names()):
            raise EngineError("model_in_use", "Stop converting before deleting this voice.")
        self.flush_model_settings_save(force=True)
        folders = {entry.path.parent for entry in group.checkpoints}
        try:
            folder = next(iter(folders))
            whole = (
                len(folders) == 1
                and all(entry.is_file for entry in group.checkpoints)
                and folder.resolve() != Path(MODELS_ROOT).resolve()
                and {path.resolve() for path in folder.iterdir() if not path.name.startswith(".")}
                == {entry.path for entry in group.checkpoints}
            )
            targets = [folder] if whole else [entry.path for entry in group.checkpoints]
            for target in targets:
                move_to_trash(target)
                printt("Moved to the Trash: %s", target)
        except (OSError, subprocess.SubprocessError, TrashError) as error:
            self.reload_models()  # some checkpoints may be gone already
            raise EngineError("delete_failed", str(error), model=group.name) from error
        if not whole:
            for parent in folders:
                remove_if_empty(parent, MODELS_ROOT)
        forgot = False
        for key in (group.name, *names):
            forgot = self.voice_settings.pop(key, None) is not None or forgot
        if forgot:
            self.save_voice_settings()
        self.reload_models()
        self.save_global_settings()
        self.status("voice_deleted", voice=group.name, count=len(names))

    def rename_model(self, name, new_name):
        """Rename a voice (its .cvc, or an older voice's folder); its settings go with it."""
        model = self.models_by_name.get(name)
        if model is None:
            raise EngineError("no_model", f"Unknown model: {name}")
        if new_name == name:
            return
        problem = model_name_problem(new_name)
        if problem is not None:
            raise EngineError("bad_model_name", f"Invalid model name: {new_name!r}", reason=problem)
        clash = next(
            (other for other in self.models_by_name
             if other != name and other.casefold() == new_name.casefold()),
            None,
        )
        if clash is not None:
            raise EngineError("model_name_taken", f"A model named {clash} already exists.")
        if self.running and self.function == "vc" and name in self._in_use_model_names():
            raise EngineError("model_in_use", "Stop converting before renaming this model.")
        self.flush_model_settings_save(force=True)
        try:
            rename_model(model.path, new_name)
        except FileExistsError as error:
            raise EngineError("model_name_taken", f"{new_name} already exists.") from error
        except OSError as error:
            raise EngineError("rename_failed", str(error), model=name) from error
        printt("Renamed model %s to %s", name, new_name)
        old_group = self.voice_group(name)
        if name in self.voice_settings and name != old_group.name:  # an entry from before checkpoints were grouped
            self.voice_settings[new_name] = self.voice_settings.pop(name)
        voice = dict(self.voice_settings.get(old_group.name, {}))
        if voice.get(VOICE_CHECKPOINT_KEY) == name:
            voice[VOICE_CHECKPOINT_KEY] = new_name
            self.voice_settings[old_group.name] = voice
        if self.settings.model_name == name:
            self.settings.model_name = new_name
        self.refresh_models()
        new_group = self.voice_group(new_name)
        if new_group is not None and new_group.name != old_group.name:
            # It left its voice (a loose file renamed): the voice's settings go with it, and stay
            # with the voice too when it has other checkpoints.
            voice.pop(VOICE_CHECKPOINT_KEY, None)
            still = self.voice_groups_by_key.get(old_group.name.casefold())
            if still is None or still.name != old_group.name:
                self.voice_settings.pop(old_group.name, None)
            if voice and not has_model_settings(self.voice_settings.get(new_group.name)):
                self.voice_settings[new_group.name] = {**self.voice_settings.get(new_group.name, {}), **voice}
        self.save_voice_settings()
        self.reload_models()
        self.save_global_settings()
        self.status("model_renamed", name=name, new_name=new_name)

    def reload_devices(self):
        if self.running:
            self.stop()
            self.status("settings_changed")
        self.devices.refresh()
        self.asio_sizes.clear()
        self.normalize_settings()
        self.save_global_settings()
        self.emit_state()

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    def update_settings(self, changes):
        if not isinstance(changes, dict) or not changes:
            raise EngineError("bad_request", "settings must be a non-empty object")
        coerced = {}
        for key, value in changes.items():
            try:
                coerced[key] = coerce_setting(key, value)
            except ValueError as error:
                raise EngineError("bad_setting", str(error), key=key) from error
        if "model_name" in coerced and coerced["model_name"] not in self.models_by_name:
            raise EngineError("no_model", f"Unknown model: {coerced['model_name']}")
        for key in ("input_device", "output_device"):
            endpoints = self.devices.inputs if key == "input_device" else self.devices.outputs
            if key in coerced and coerced[key] not in endpoints:
                raise EngineError("bad_device", f"Unknown device: {coerced[key]}", key=key)
        if coerced.get("monitor_device") and coerced["monitor_device"] not in self.devices.outputs:
            raise EngineError("bad_device", "Unknown monitor device", key="monitor_device")
        if "gpu" in coerced and coerced["gpu"] not in {o["id"] for o in self.gpu_options}:
            raise EngineError("gpu_invalid", f"Unknown GPU: {coerced['gpu']}")

        # Re-selecting the underlying normal voice while in merge preview exits preview back to it.
        if (
            "model_name" in coerced
            and self.merge_preview_active
            and coerced["model_name"] == self.settings.model_name
        ):
            self.stop_merge_preview()
            rest = {key: value for key, value in coerced.items() if key != "model_name"}
            if rest:
                self.update_settings(rest)
            return

        changed = {
            key: value
            for key, value in coerced.items()
            if getattr(self.settings, key) != value
        }
        if not changed:
            self.emit_state()
            return
        if "block_time" in changed:  # chosen now, so no raise from an earlier start applies
            self.requested_block_time = None
        was_merge_preview = self.merge_preview_active
        previous_model = self.settings.model_name
        previous_model_settings = self.settings.model_dict()
        # Another checkpoint of the same voice keeps the voice's settings; switching to another voice
        # loads that voice's saved settings.  Either way, a running stream hot-swaps in the background
        # while the old voice keeps converting, then hands off cleanly on the next block.
        checkpoint_switch = (
            "model_name" in changed
            and not was_merge_preview
            and self.voice_group(previous_model) is not None
            and self.voice_group(previous_model) is self.voice_group(changed["model_name"])
        )
        hot_swap = "model_name" in changed and self.running and hasattr(self, "voice") and not any(
            key in RESTART_SETTING_KEYS for key in changed if key != "model_name")
        if "model_name" in changed:
            self.flush_model_settings_save(force=True)
        next_voice_settings = None
        if "model_name" in changed and not checkpoint_switch:
            next_voice_settings = self.model_settings_for(changed["model_name"])
            for key, value in changed.items():
                if key in MODEL_SETTING_KEYS:
                    next_voice_settings[key] = value
        if hot_swap:
            # Apply non-model settings immediately, but keep the old voice's per-voice gains/pitch
            # active while the new voice loads and warms in the background; swap_voice flips them
            # atomically under voice_lock on handoff.
            for key, value in changed.items():
                if key != "model_name" and (checkpoint_switch or key not in MODEL_SETTING_KEYS):
                    setattr(self.settings, key, value)
            if checkpoint_switch and any(key in MODEL_SETTING_KEYS for key in changed):
                self.schedule_model_settings_save()
            try:
                hot_swap = self.swap_voice(
                    self.models_by_name[changed["model_name"]],
                    checkpoint=checkpoint_switch,
                    voice_settings=next_voice_settings,
                )
            except EngineError:
                self.settings.model_name = previous_model
                if not checkpoint_switch:
                    self.settings.__dict__.update(previous_model_settings)
                self.emit_state()
                raise
            if was_merge_preview:
                self._clear_merge_preview(restore_settings=False)
            if not hot_swap:
                # Incompatible block multiple (e.g. 50 Hz voice on 10 ms stream): fall back to restart.
                self.settings.model_name = changed["model_name"]
                if next_voice_settings is not None:
                    self.settings.__dict__.update(next_voice_settings)
        else:
            if "model_name" in changed and was_merge_preview:
                self._clear_merge_preview(restore_settings=False)
            for key, value in changed.items():
                setattr(self.settings, key, value)
            if next_voice_settings is not None:
                self.settings.__dict__.update(next_voice_settings)
            elif any(key in MODEL_SETTING_KEYS for key in changed) and not self.merge_preview_active:
                self.schedule_model_settings_save()
        if "model_name" in changed:
            self.remember_checkpoint(changed["model_name"])
        self.apply_hot_settings(changed)
        if self.running and not hot_swap and any(key in RESTART_SETTING_KEYS for key in changed):
            self.stop()
            self.status("settings_changed")
        if any(key not in MODEL_SETTING_KEYS for key in changed):
            self.save_global_settings()
        self.emit_state()

    def apply_hot_settings(self, changed):
        if not hasattr(self, "voice"):
            return
        if "pitch" in changed:
            self.voice.change_key(self.settings.pitch)
        if set(PITCH_MAP_KEYS) & set(changed):
            self.voice.change_pitch_map(*(getattr(self.settings, key) for key in PITCH_MAP_KEYS))
        if set(PITCH_CURVE_KEYS) & set(changed) and hasattr(self.voice, "change_pitch_curve"):
            self.voice.change_pitch_curve(
                self.settings.pitch_curve_mode,
                self.settings.pitch_curve_strength,
                self.settings.pitch_baseline_hz,
                self.settings.pitch_curve_points,
            )
        if "index_rate" in changed and hasattr(self.voice, "change_index_rate"):
            self.voice.change_index_rate(self.settings.index_rate)
        if "vowel_smoothing" in changed and hasattr(self.voice, "change_vowel_smoothing"):
            self.voice.change_vowel_smoothing(self.settings.vowel_smoothing)
        if "creak_repair" in changed and hasattr(self.voice, "change_creak_repair"):
            self.voice.change_creak_repair(self.settings.creak_repair)
        if "content_look_back" in changed and hasattr(self.voice, "change_look_back"):
            self.voice.change_look_back(look_back_seconds(self.settings.content_look_back))
        if "input_gain_db" in changed and getattr(self, "loudness", None) is not None:
            # The model follows the input level: earlier readings no longer apply.
            self.loudness.reset()
        if {"input_denoise", "input_denoise_method", "hushwire_model"} & set(changed):
            self.refresh_denoiser()
        if "soften_treble" in changed:
            self.refresh_treble_softener()
        if "formant_shift" in changed:
            self.refresh_formant_shifter()
        if "output_lpf" in changed:
            self.refresh_output_lpf()

    def reset_settings(self, group):
        defaults = EngineSettings()
        if group == "general":
            keys = RESETTABLE_MODEL_SETTING_KEYS
        elif group == "performance":
            keys = PERFORMANCE_DEFAULT_KEYS
        elif group == "cleanup":
            keys = CLEANUP_DEFAULT_KEYS
        else:
            raise EngineError("bad_request", "group must be general, performance or cleanup")
        updates = {key: getattr(defaults, key) for key in keys}
        if group == "general" and hasattr(self, "voice"):
            updates["output_lpf"] = not getattr(self.voice, "is_antialiased", False)
        self.update_settings(updates)
        if group == "general":
            self.flush_model_settings_save(force=True)

    def save_pitch_curve(self, name, points=None):
        clean_name = str(name).strip()[:64]
        if not clean_name:
            raise EngineError("bad_request", "Pitch curve preset name cannot be empty.")
        pts = sanitize_curve_points(self.settings.pitch_curve_points if points is None else points)
        self.pitch_curves[clean_name] = pts
        self.pitch_curves = dict(sorted(self.pitch_curves.items(), key=lambda item: item[0].casefold()))
        save_pitch_curves(self.pitch_curves)
        self.emit_state()
        return clean_name

    def delete_pitch_curve(self, name):
        clean_name = str(name).strip()
        if clean_name in self.pitch_curves:
            del self.pitch_curves[clean_name]
            save_pitch_curves(self.pitch_curves)
            self.emit_state()

    def schedule_model_settings_save(self):
        if self.merge_preview_active:
            return
        if self.settings.model_name not in self.models_by_name:
            return
        self.pending_model_settings_name = self.settings.model_name
        self.model_settings_save_due = time.monotonic() + MODEL_SETTINGS_SAVE_DELAY_SECONDS

    def flush_model_settings_save(self, force=False):
        model_name = self.pending_model_settings_name
        if not model_name:
            return
        if not force and time.monotonic() < self.model_settings_save_due:
            return
        group = self.voice_group(model_name)
        if group is not None:  # into the voice's entry, keeping its picked checkpoint
            self.voice_settings[group.name] = {**self.voice_settings.get(group.name, {}),
                                               **model_settings_to_save(self.settings)}
            self.save_voice_settings()
        self.pending_model_settings_name = None
        self.model_settings_save_due = 0.0

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def log_startup_diagnostics(self):
        """Log release-relevant checks without opening any audio stream."""
        printt("=== Startup diagnostics ===")
        printt("FFmpeg: %s (found=%s)", self.ffmpeg_path, os.path.isfile(self.ffmpeg_path))
        printt("Models discovered: %s", len(self.models))
        printt("GPU backend: %s (available=%s)", backend_label(), torch.cuda.is_available())
        if torch.cuda.is_available():
            printt("GPUs: %s", ", ".join(gpu_name(index) for index in cuda_indices()))
            printt("Selected GPU: %s", self.settings.gpu)
        try:
            os.makedirs(self.settings.recording_folder, exist_ok=True)
            printt(
                "Recording folder writable: %s",
                os.access(self.settings.recording_folder, os.W_OK),
            )
        except OSError as error:
            printt("Recording folder unavailable: %s", error)
        printt(
            "Configured route: input=%s / output=%s / monitor=%s",
            self.settings.input_device,
            self.settings.output_device,
            self.settings.monitor_device or "Disabled",
        )
        printt("=== Startup diagnostics complete ===")

    def log_active_audio_route(self):
        printt("=== Active audio route ===")
        printt(
            "Input=%s / Output=%s / Monitor=%s",
            self.input_api or "File",
            self.output_api,
            self.monitor_api or "Disabled",
        )
        printt(
            "Rate=%s Hz / Chunk=%.3f sec / PIPEWIRE_QUANTUM=%s",
            self.samplerate,
            self.settings.block_time,
            os.environ.get("PIPEWIRE_QUANTUM", "(server default)"),
        )
        printt(
            "Channel selectors: input=%s output=%s monitor=%s",
            self.input_selectors,
            self.output_selectors,
            self.monitor_selectors,
        )
        printt("=== Active audio route complete ===")

    # ------------------------------------------------------------------
    # Periodic work
    # ------------------------------------------------------------------
    def tick(self):
        """Called about 20 times per second from the command thread."""
        self.flush_model_settings_save()
        self.finish_voice_update()
        self.log_underruns()
        if self.asio_frames != self.reported_asio_frames:
            self.reported_asio_frames = self.asio_frames
            if self.asio_frames is not None:
                printt("ASIO buffer in use: %s samples", self.asio_frames)
            self.emit_state()
        if self.running and not self.streams_active():
            printt("Audio stream stopped unexpectedly; returning to the idle state.")
            self.stop()
            self.status("stream_stopped")
        source = self.file_audio_source
        if source is not None:
            if source.error:
                error, source.error = source.error, None
                self.emit("error", {"code": "file_error", "message": str(error)})
            file_state = (bool(source.playing and not source.finished), source.finished)
            if file_state != self.file_state:
                self.file_state = file_state
                self.emit_state()
        if self.running or (source is not None and source.playing):
            self.emit("meters", self.meters())

    def streams_active(self):
        def active(stream):
            return stream is not None and bool(getattr(stream, "active", False))

        worker = getattr(self, "native_worker", None)
        if worker is not None and not worker.is_alive():
            # The thread converting a frame-FIFO route's blocks ended on an error (logged): the streams still
            # run but carry only silence. A route converting in the input callback stops its stream instead.
            return False
        if self.file_source_active:
            # File input owns no PortAudio input stream: decoded blocks are
            # fed into audio_callback by FileAudioSource.
            return active(self.output_stream)
        return active(self.input_stream) and active(self.output_stream)

    def meters(self):
        recording_seconds = None
        if self.recorder.active and self.recorder.started_at is not None:
            recording_seconds = (
                time.time() - self.recorder.started_at.timestamp()
            )
        source = self.file_audio_source
        return {
            "input": self.latest_input_meter if self.running else 0.0,
            "output": self.latest_output_meter if self.running else 0.0,
            "monitor": self.latest_monitor_meter if self.running else 0.0,
            "input_pitch_hz": self.latest_input_pitch_hz if self.running else 0.0,
            "output_pitch_hz": self.latest_output_pitch_hz if self.running else 0.0,
            "infer_ms": self.latest_infer_time if self.running else None,
            "queued_ms": self.queued_ms(),
            "underruns": self.output_underruns if self.running else None,
            "recording_seconds": recording_seconds,
            "file_position": source.position if source else None,
            "loudness": self.output_loudness() if self.running else None,
        }

    def output_loudness(self):
        """The output-level reading at the current gain (tools/loudness.py)."""
        meter = getattr(self, "loudness", None)
        if meter is None:
            return None
        gain_db = self.settings.output_gain_db
        if self.file_source_active:
            volume = float(np.clip(self.settings.file_input_volume, 0.0, 1.0))
            gain_db += 20 * np.log10(max(volume, 1e-6))
        target = self.settings.loudness_target
        # Streaming: what a stereo meter on the output reads (the voice is on both channels).
        offset = channel_offset_db(self.voice_output_channels()) if target in CHANNEL_SUM_TARGETS else 0.0
        return meter.summary(gain_db, TARGETS_LUFS[target], offset)

    def voice_output_channels(self):
        """Output channels the converted voice is written to (scatter_mono)."""
        selectors = getattr(self, "output_selectors", None)
        return len(selectors) if selectors else int(getattr(self, "output_channels", 2))

    def shutdown(self):
        self.flush_model_settings_save(force=True)
        self.stop()

    # ------------------------------------------------------------------
    # Start / stop
    # ------------------------------------------------------------------
    @property
    def file_source_active(self):
        return self.settings.input_source == "file"

    def start(self, function="vc"):
        if function not in FUNCTIONS:
            raise EngineError("bad_request", "function must be vc or passthrough")
        if self.running:
            self.stop()
        self.function = FUNCTIONS[function]
        model = self.validate_start()
        self.status("preparing")
        try:
            self.start_vc(model)
        except EngineError:
            self.stop()
            raise
        except Exception as error:
            printt(traceback.format_exc())
            self.stop()
            raise EngineError("audio_start_failed", str(error)) from error
        if self.stream is not None:
            self.delay_time = self.compute_initial_delay()
        self.refresh_denoiser()  # prepare_inference cleared the last stream's denoiser
        self.refresh_treble_softener()
        self.refresh_formant_shifter()
        self.refresh_output_lpf()
        self.save_global_settings()
        self.status(
            "passthrough_started" if self.function == "im" else "conversion_started"
        )
        self.emit_state()

    def validate_start(self):
        model = self.models_by_name.get(self.settings.model_name)
        if model is None:
            raise EngineError("no_model", "Select a voice from the models folder.")
        if not model.model_path.is_file():
            raise EngineError(
                "model_file_missing",
                f"Voice file not found: {model.model_path}",
                path=str(model.model_path),
            )
        self.apply_selected_gpu()
        if self.file_source_active:
            if not self.file_input_path:
                raise EngineError("no_audio_file", "Select an audio file first.")
            if not os.path.isfile(self.ffmpeg_path):
                raise EngineError("ffmpeg_missing", "FFmpeg was not found.")
        self.set_devices()
        return model

    def set_devices(self):
        settings = self.settings
        output = self.devices.outputs.get(settings.output_device)
        if output is None:
            raise EngineError("bad_device", "Select an output device.", key="output_device")
        if self.file_source_active:
            # A decoded file has no PortAudio input endpoint.  Binding the
            # unused input side to the output endpoint prevents a stale or
            # disabled microphone from vetoing conversion startup.
            input_index = output.index
            self.input_api = "File"
            self.input_selectors = []
        else:
            endpoint = self.devices.inputs.get(settings.input_device)
            if endpoint is None:
                raise EngineError("bad_device", "Select an input device.", key="input_device")
            input_index = endpoint.index
            self.input_api = endpoint.api
            self.input_selectors = endpoint.selectors
        sd.default.device = (input_index, output.index)
        self.output_api = output.api
        self.output_selectors = output.selectors
        monitor = self.devices.outputs.get(settings.monitor_device or "")
        self.monitor_device_index = monitor.index if monitor else None
        self.monitor_selectors = monitor.selectors if monitor else []
        if (
            self.monitor_device_index == output.index
            and self.monitor_selectors == self.output_selectors
        ):
            printt(
                "Monitor output is the same as the main output; "
                "the duplicate stream was omitted."
            )
            self.monitor_device_index = None
            self.monitor_selectors = []
        self.monitor_api = monitor.api if self.monitor_device_index is not None else ""
        self.check_asio_route(input_index, output.index)
        printt(
            "Audio route: Input [%s] %s / Output [%s] %s / Monitor [%s] %s",
            self.input_api,
            settings.input_device,
            self.output_api,
            settings.output_device,
            self.monitor_api or "Disabled",
            settings.monitor_device or "Disabled",
        )

    def check_asio_route(self, input_index, output_index):
        """PortAudio's ASIO host opens one stream on one driver at a time.

        Input, output and monitor on the same ASIO device therefore share one
        stream (``open_asio_stream``); a second ASIO device cannot be used
        alongside the first.
        """
        asio_index = None
        for api, index in ((self.input_api, input_index), (self.output_api, output_index)):
            if api != ASIO_API:
                continue
            if asio_index is not None and index != asio_index:
                raise EngineError(
                    "asio_one_device",
                    "ASIO can only use one device at a time. Choose the same ASIO device for "
                    "input and output, or a [WASAPI] device for one of them.",
                    key="output_device",
                )
            asio_index = index
        self.monitor_shares_asio = False
        if self.monitor_api != ASIO_API or asio_index is None:
            return
        if self.monitor_device_index == asio_index:
            self.monitor_shares_asio = True
            return
        printt("The monitor is on a second ASIO device; it was turned off for this run.")
        self.emit(
            "error",
            {
                "code": "monitor_failed",
                "message": "ASIO can only use one device at a time; "
                "choose a [WASAPI] device or the same ASIO device for the monitor.",
            },
        )
        self.monitor_device_index = None
        self.monitor_selectors = []
        self.monitor_api = ""

    def start_vc(self, model):
        self.load_model(model)
        # Decoded files are always supplied as mono float32 blocks.  Do not
        # inherit a JACK input endpoint's channel layout for file input.
        self.input_channels = 1 if self.file_source_active else self.get_device_channels()
        self.output_channels = self.get_output_channels()
        self.prepare_inference(self.get_automatic_samplerate(causalvc_backend.SAMPLE_RATE))
        self.status("starting_audio")
        if self.output_stream is not None:
            self.stop()
        self.start_stream()

    def load_model(self, model):
        if getattr(self, "voice_update", None) and model.voice.casefold() == self.voice_update.casefold():
            raise EngineError("voice_updating", "This voice is being updated; it can be used in a moment.", model=model.name)
        self.status("loading_model")
        torch.cuda.empty_cache()
        self.voice = self.build_voice(model)
        if not self._has_saved_output_lpf(model):
            self.settings.output_lpf = not getattr(self.voice, "is_antialiased", False)

    def _has_saved_output_lpf(self, model):
        return self._has_saved_setting(model, "output_lpf")

    def _has_saved_setting(self, model, key):
        """Whether this voice's saved or embedded settings choose ``key`` (else its default comes from the voice)."""
        saved = self.voice_settings.get(model.voice) if hasattr(self, "voice_settings") else None
        if isinstance(saved, dict) and key in saved:
            return True
        embedded = embedded_settings(model)
        return isinstance(embedded, dict) and key in embedded

    def build_voice(self, model, voice_settings=None):
        get = voice_settings.__getitem__ if voice_settings is not None else lambda key: getattr(self.settings, key)
        try:
            voice = causalvc_backend.CausalVC(
                get("pitch"), str(model.model_path), self.config.device,
                *(get(key) for key in PITCH_MAP_KEYS),
                cuda_graphs=self.settings.cuda_graphs,
                index_rate=get("index_rate"),
                content_look_back=look_back_seconds(self.settings.content_look_back),
                pitch_curve_mode=get("pitch_curve_mode"),
                pitch_curve_strength=get("pitch_curve_strength"),
                pitch_curve_pivot_hz=self.settings.pitch_baseline_hz,
                pitch_curve_points=get("pitch_curve_points"),
                vowel_smoothing=self.settings.vowel_smoothing,
                creak_repair=self.settings.creak_repair,
            )
        except Exception as error:
            raise EngineError(
                "model_load_failed",
                f"Could not load {model.model_path.name}: {error}",
                model=model.name,
            ) from error
        if voice_settings is not None and not self._has_saved_output_lpf(model):
            voice_settings["output_lpf"] = not getattr(voice, "is_antialiased", False)
        return voice

    @property
    def voice_lock(self):
        """Held by the audio thread for each block, and while a new voice takes over."""
        return self.__dict__.setdefault("_voice_lock", threading.Lock())

    def _update_delay_after_swap(self, old, voice):
        if self.function != "vc":
            return
        self.delay_time += voice.delay_seconds - old.delay_seconds
        with self.__dict__.setdefault("denoise_lock", threading.RLock()):
            active = getattr(self, "active_denoiser", None)
            delay = getattr(self, "active_denoise_delay", 0.0)
            prev_reported = getattr(self, "active_denoise_reported_delay", 0.0)
            hold = self.parallel_hold(delay, voice) if active is not None else None
            reported = delay if hold is None else hold / self.samplerate
            self.delay_time += reported - prev_reported
            self.parallel_denoise_active = hold is not None
            self.raw_hold = hold or 0
            self.active_denoise_reported_delay = reported

    def swap_voice(self, model, *, checkpoint=True, voice_settings=None):
        """Switch a running stream to another voice or checkpoint while the old one keeps converting.

        The new voice is loaded, warmed and its CUDA graph recorded on the command thread while the
        old one keeps converting; only the handoff (the live history copied across) holds
        ``voice_lock``, so the audio thread never waits for the recording (tens of ms, which used to
        leave that much audio queued for good). A 5 ms crossfade follows on the next block.
        """
        if getattr(self, "voice_update", None) and model.voice.casefold() == self.voice_update.casefold():
            raise EngineError("voice_updating", "This voice is being updated; it can be used in a moment.", model=model.name)
        self.status("loading_model" if checkpoint else "switching_model", model=model.name, name=model.name)
        voice = self.build_voice(model, voice_settings=voice_settings) if voice_settings is not None else self.build_voice(model)
        block_frame = self.block_frame
        if block_frame % _voice_block_multiple(voice) != 0:
            del voice
            return False
        try:
            voice.warm(block_frame, record=False)
            voice.record(block_frame)
            settle_garbage()  # what building the voice left behind, so no full collection lands mid-stream
            with self.voice_lock:
                old, self.voice = self.voice, voice
                if hasattr(voice, "copy_frontend_state"):
                    voice.copy_frontend_state(old)
                old_gain_ratio = 1.0
                if voice_settings is not None:
                    old_out_db = self.settings.output_gain_db
                    new_out_db = voice_settings.get("output_gain_db", old_out_db)
                    old_gain_ratio = float(10.0 ** ((old_out_db - new_out_db) / 20.0))
                self.settings.model_name = model.name
                if voice_settings is not None:
                    self.settings.__dict__.update(voice_settings)
                self._swap_old_voice = (old, old_gain_ratio)
                self._swap_fade_pending = True
                self._update_delay_after_swap(old, voice)
        except Exception as error:
            raise EngineError(
                "model_load_failed", f"Could not load {model.model_path.name}: {error}", model=model.name
            ) from error
        if not checkpoint and getattr(self, "loudness", None) is not None:
            self.loudness.reset()
        if not checkpoint and getattr(self, "output_lpf", None) is not None:
            self.output_lpf.reset_air_shape()  # the new voice's top band is learned afresh
        self.refresh_formant_shifter()
        self.refresh_output_lpf()
        if checkpoint:
            printt("Switched to checkpoint %s", model.name)
            self.status("checkpoint_switched", name=model.name)
        else:
            printt("Switched to voice %s", model.name)
            self.status("model_switched", name=model.name)
        return True

    def prepare_inference(self, samplerate):
        """Allocate the stream buffers for ``samplerate``; no audio devices."""
        if samplerate != causalvc_backend.SAMPLE_RATE:
            raise EngineError("samplerate_unsupported", "CausalVC voices need a 48 kHz audio route.")
        self.samplerate = samplerate
        self.zc = self.samplerate // 100
        # Whole encoder frames (10 ms at 100 Hz, 20 ms for custom 50 Hz encoders).
        multiple = _voice_block_multiple(getattr(self, "voice", None))
        self.block_frame = max(1, round(self.settings.block_time * self.samplerate / multiple)) * multiple
        self.input_wav = torch.zeros(2 * self.block_frame, device=self.config.device, dtype=torch.float32)
        self.input_wav_denoise = self.input_wav.clone()
        self.input_hpf_sos = butter(2, INPUT_HPF_HZ, "high", fs=self.samplerate, output="sos")
        self.input_hpf_zi = sosfilt_zi(self.input_hpf_sos) * 0.0
        self.noise_gate = NoiseGate(self.samplerate)
        self.output_limiter = PeakLimiter(self.samplerate)
        self.monitor_limiter = PeakLimiter(self.samplerate)
        self._swap_old_voice = None
        self._swap_fade_pending = False
        self._last_vc_sample = 0.0
        # Input denoisers are built on demand for this stream (refresh_denoiser).
        self.active_denoiser = None
        self.active_denoise_method = None
        self.active_denoise_delay = 0.0
        self.active_denoise_reported_delay = 0.0
        self.parallel_denoise_active = False
        self.raw_hold = 0
        self.raw_history = np.zeros(RAW_HISTORY_SAMPLES, dtype=np.float32)
        self.denoisers = {}
        self.treble_softener = None  # refresh_treble_softener builds this stream's
        self.formant_shifter = None  # refresh_formant_shifter builds this stream's
        self.output_lpf = None  # refresh_output_lpf builds this stream's
        # Per-stream counters (see __init__).
        self.trimmed_frames = 0
        self.recent_infer_peak_s = 0.0
        self._output_seams = {}
        self.native_inflight_frames = 0
        self.output_underruns = 0
        self.logged_underruns = 0
        self.output_flowing = False
        #: Speech loudness of the output before the gain (output-level indicator).
        self.loudness = LoudnessMeter(self.samplerate)
        self.voice.reset_stream_state()
        self.status("preparing_inference")
        self.voice.warm(self.block_frame)
        graph = getattr(self.voice, "uses_cuda_graph", None)
        if self.settings.cuda_graphs and graph is not None:
            printt("CUDA graph: %s", "in use" if graph else "not available here; converting block by block")
        if not graph:
            self.fit_block_to_device(multiple)

    def save_global_settings(self):
        """Save the global settings, with the chunk the user chose rather than one fit_block_to_device raised
        for this run (the raise is redone at every start that needs it)."""
        requested = getattr(self, "requested_block_time", None)
        save_settings(self.settings if requested is None else dataclasses.replace(self.settings, block_time=requested))

    def fit_block_to_device(self, multiple):
        """Without Fast GPU replay a short chunk can take most of its own length to convert (an RTX
        5050: 11.5 ms of a 20 ms chunk), and a slower device none of it: then the output runs dry
        every chunk. Time a few chunks and lengthen the chunk until conversion fits in 60% of it."""
        if not hasattr(self.voice, "process"):
            return
        silence = torch.zeros(self.block_frame, device=self.config.device)
        times = []
        for _ in range(6):
            start = time.perf_counter()
            self.voice.process(silence).cpu()  # .cpu() waits for the device
            times.append(time.perf_counter() - start)
        self.voice.reset_stream_state()
        took = sorted(times[1:])[len(times[1:]) // 2]
        block_seconds = self.block_frame / self.samplerate
        if took <= FIT_BLOCK_SHARE * block_seconds:
            return
        multiple = max(multiple, BLOCK_STEP_FRAMES)  # the apps' chunk steps (20 ms)
        frames = int(math.ceil(took / FIT_BLOCK_SHARE * self.samplerate / multiple)) * multiple
        frames = min(frames, int(FIT_BLOCK_MAX_SECONDS * self.samplerate) // multiple * multiple)
        if frames <= self.block_frame:
            return
        printt(
            "Chunk raised from %d to %d ms: this device takes %.1f ms to convert a %d ms chunk without Fast GPU replay",
            round(1000 * block_seconds), round(1000 * frames / self.samplerate), 1000 * took, round(1000 * block_seconds),
        )
        self.block_frame = frames
        if getattr(self, "requested_block_time", None) is None:  # saved as chosen; the raise lasts this run
            self.requested_block_time = self.settings.block_time
        self.settings.block_time = frames / self.samplerate
        self.input_wav = torch.zeros(2 * self.block_frame, device=self.config.device, dtype=torch.float32)
        self.input_wav_denoise = self.input_wav.clone()
        self.voice.warm(self.block_frame)
        self.status("block_time_raised", block_time=self.settings.block_time)

    def start_stream(self):
        if self.running:
            return
        settle_garbage()  # just before audio flows (stop() unfreezes)
        self.running = True
        self.asio_frames = None
        self.asio_latency = self.asio_request()
        self.log_active_audio_route()
        if self.file_source_active:
            self.start_file_stream()
            return
        if uses_frame_fifo(self.input_api):
            self.start_native_input_route()
            return
        self.start_output_stream()
        self.input_stream = sd.InputStream(
            callback=self.watch_asio(self.input_api, self.audio_callback),
            blocksize=self.block_frame,
            samplerate=self.samplerate,
            channels=self.input_channels,
            device=sd.default.device[0],
            dtype="float32",
            **self.stream_kwargs(self.input_api),
        )
        self.input_stream.start()
        self.stream = self.output_stream
        self.start_monitor_stream()

    def start_file_stream(self):
        """Start only the output side; file decoding feeds audio_callback."""
        self.start_output_stream()
        self.stream = self.output_stream
        self.start_monitor_stream()

    def start_output_stream(self, native=None):
        """Open the main output.

        JACK, ASIO and WASAPI outputs (and any output fed by the native input
        worker) read from a frame FIFO at the device's own period
        (blocksize=0).  ALSA outputs keep the fixed block queue.
        """
        if native is None:
            native = uses_frame_fifo(self.output_api)
        if self.output_api == ASIO_API and self.monitor_shares_asio:
            self.open_asio_stream(with_input=False).start()
            return
        self.output_queue = (
            AudioFrameFifo(1, max_frames=self.block_frame * 4)
            if native
            else BlockQueue(maxsize=3)
        )
        self.output_stream = sd.OutputStream(
            callback=self.watch_asio(self.output_api, self.output_audio_callback),
            blocksize=0 if native else self.block_frame,
            samplerate=self.samplerate,
            channels=self.output_channels,
            device=sd.default.device[1],
            dtype="float32",
            **self.stream_kwargs(self.output_api),
        )
        self.output_stream.start()

    def start_native_input_route(self):
        """Keep the device's own period (JACK, ASIO, WASAPI) separate from the conversion block."""
        # These are capacity limits, not an added latency preset.  The input
        # callbacks feed their native periods (JACK's 64-256 frames, WASAPI's
        # 10 ms) into the input FIFO; the worker consumes exact blocks.
        fifo_capacity = self.block_frame * 4
        # Without selectors (WASAPI) every channel the stream opened is kept.
        self.native_input_fifo = AudioFrameFifo(
            len(self.input_selectors) or self.input_channels, max_frames=fifo_capacity
        )
        self.native_worker_stop = threading.Event()
        self.native_worker_wakeup = threading.Event()
        self.native_worker = threading.Thread(
            target=self.native_inference_worker,
            name="causalvc-native-inference",
            daemon=True,
        )
        if self.input_api == ASIO_API and (
            self.output_api == ASIO_API or self.monitor_shares_asio
        ):
            # One full-duplex stream: ASIO cannot open the driver a second time.
            if self.output_api != ASIO_API:
                self.start_output_stream(native=True)
            if not self.monitor_shares_asio:
                self.start_monitor_stream()
            self.open_asio_stream(with_input=True)
            self.native_worker.start()
            self.input_stream.start()
            self.stream = self.input_stream
            return
        if self.input_api == JACK_API and self.output_api == JACK_API:
            pa_error = getattr(sd, "PortAudioError", RuntimeError)
            stream = None
            try:
                stream = self.open_jack_duplex_stream()
                stream.start()
            except (pa_error, OSError) as error:
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
                self.output_queue = None
                self.input_stream = None
                self.output_stream = None
                self.native_input_fifo.clear()
                self.native_worker_wakeup.clear()
                printt("JACK duplex stream unavailable (%s); falling back to separate streams", error)
            else:
                self.start_monitor_stream()
                self.native_worker.start()
                self.stream = stream
                return
        self.start_output_stream(native=True)
        self.start_monitor_stream()
        self.input_stream = sd.InputStream(
            callback=self.watch_asio(self.input_api, self.native_fifo_input_callback),
            blocksize=0,
            samplerate=self.samplerate,
            channels=self.input_channels,
            device=sd.default.device[0],
            dtype="float32",
            **self.stream_kwargs(self.input_api),
        )
        self.native_worker.start()
        self.input_stream.start()
        self.stream = self.input_stream

    def open_jack_duplex_stream(self):
        """One full-duplex JACK stream when both input and output are on JACK/PipeWire,
        so both sides share a single PipeWire graph node and input wakes the worker before
        output runs."""
        self.output_queue = AudioFrameFifo(1, max_frames=self.block_frame * 4)

        def duplex(indata, outdata, frames, times, status):
            self.native_fifo_input_callback(indata, frames, times, status)
            self.output_audio_callback(outdata, frames, times, status)

        stream = sd.Stream(
            callback=duplex,
            blocksize=0,
            samplerate=self.samplerate,
            channels=(self.input_channels, self.output_channels),
            device=(sd.default.device[0], sd.default.device[1]),
            dtype="float32",
            **self.stream_kwargs(JACK_API),
        )
        self.input_stream = stream
        self.output_stream = stream
        return stream

    def open_asio_stream(self, with_input):
        """One stream for every role on the ASIO device: the input (when
        ``with_input``), the main output and the monitor, each on its own
        channels.  Sets the role's stream attributes and queues; not started.
        """
        with_output = self.output_api == ASIO_API
        with_monitor = self.monitor_shares_asio
        device = sd.default.device[1] if with_output else self.monitor_device_index
        selectors = (self.output_selectors if with_output else []) + (
            self.monitor_selectors if with_monitor else []
        )
        out_channels = self.stream_channels(device, "output", selectors)
        if with_output:
            self.output_queue = AudioFrameFifo(1, max_frames=self.block_frame * 4)
            self.output_channels = out_channels
        if with_monitor:
            self.monitor_queue = AudioFrameFifo(1, max_frames=self.block_frame * 4)
            self.monitor_channels = out_channels

        def fill(outdata, frames, times, status):
            if with_output:
                self.output_audio_callback(outdata, frames, times, status)
            else:
                outdata.fill(0)
            if with_monitor:
                self.write_monitor_block(outdata, frames)

        options = self.stream_kwargs(ASIO_API)
        if with_input:
            def duplex(indata, outdata, frames, times, status):
                self.native_fifo_input_callback(indata, frames, times, status)
                fill(outdata, frames, times, status)

            stream = sd.Stream(
                callback=self.watch_asio(ASIO_API, duplex),
                blocksize=0,
                samplerate=self.samplerate,
                channels=(self.input_channels, out_channels),
                device=(sd.default.device[0], device),
                dtype="float32",
                **options,
            )
            self.input_stream = stream
        else:
            stream = sd.OutputStream(
                callback=self.watch_asio(ASIO_API, fill),
                blocksize=0,
                samplerate=self.samplerate,
                channels=out_channels,
                device=device,
                dtype="float32",
                **options,
            )
        if with_output:
            self.output_stream = stream
        if with_monitor:
            self.monitor_stream = stream
        return stream

    # -- ASIO buffer ----------------------------------------------------
    def asio_device(self):
        """The PortAudio index of the ASIO device the selected route uses, or None."""
        settings = self.settings
        candidates = [
            self.devices.outputs.get(settings.output_device),
            self.devices.outputs.get(settings.monitor_device or ""),
        ]
        if not self.file_source_active:
            candidates.insert(0, self.devices.inputs.get(settings.input_device))
        return next(
            (endpoint.index for endpoint in candidates if endpoint and endpoint.api == ASIO_API),
            None,
        )

    def read_asio_sizes(self, device):
        sizes = asio_driver.buffer_sizes(sd, device)
        self.asio_sizes[device] = sizes
        if sizes is not None:
            printt(
                "ASIO driver buffer sizes: min %s, max %s, preferred %s, granularity %s",
                sizes.minimum, sizes.maximum, sizes.preferred, sizes.granularity,
            )
        return sizes

    def asio_state(self):
        device = self.asio_device()
        if device is None:
            return None
        # Reading the sizes loads the driver, which an open stream holds
        # (file preview holds an output without running).
        if device not in self.asio_sizes and not self.streams_open():
            self.read_asio_sizes(device)
        sizes = self.asio_sizes.get(device)
        return {
            "sizes": sizes.to_dict() if sizes else None,
            "in_use": self.asio_frames if self.running else None,
        }

    def asio_request(self):
        """The latency to ask ASIO streams for: the chosen buffer, or the
        driver's current size (read now, so a change made in its control panel
        counts without reloading devices)."""
        device = self.asio_device()
        if device is None:
            return None
        sizes = self.read_asio_sizes(device)
        frames = self.settings.asio_buffer or (sizes.preferred if sizes else 0)
        if not frames:
            return None
        if sizes is not None and self.settings.asio_buffer:
            opened = sizes.accepts(frames)
            if opened != frames:
                printt("The ASIO driver does not take %s samples; it opens %s.", frames, opened)
        return frames / self.samplerate

    def streams_open(self):
        return self.running or any(
            getattr(self, name, None) is not None
            for name in ("input_stream", "output_stream", "monitor_stream")
        )

    def stream_kwargs(self, api):
        return stream_options(sd, api, self.asio_latency if api == ASIO_API else None)

    def watch_asio(self, api, callback):
        """Note the buffer size an ASIO stream's callbacks receive."""
        if api != ASIO_API:
            return callback

        def watched(*args):
            self.asio_frames = args[-3]  # (..., frames, time, status)
            return callback(*args)

        return watched

    def open_asio_control_panel(self):
        device = self.asio_device()
        if device is None:
            raise EngineError("bad_request", "No ASIO device is selected.")
        if self.streams_open():
            raise EngineError("asio_panel_busy", "Stop the voice changer before opening the driver's control panel.")
        if not asio_driver.show_control_panel(sd, device):
            raise EngineError("asio_panel_failed", "The ASIO driver's control panel could not be opened.")
        # The panel may have changed the buffer size.
        self.asio_sizes.pop(device, None)
        self.emit_state()

    def native_inference_worker(self):
        # This run's own events: stop() clears the engine's references, and a later start makes new ones.
        stop, wakeup = self.native_worker_stop, self.native_worker_wakeup
        revert_priority = boost_audio_thread()
        try:
            while not stop.is_set():
                wakeup.wait(0.05)
                wakeup.clear()
                while not stop.is_set():
                    fifo = self.native_input_fifo
                    if fifo is None:  # stopping
                        return
                    input_block = fifo.read(self.block_frame, exact=True)
                    if input_block is None:
                        break
                    self.native_inflight_frames = self.block_frame
                    try:
                        self.audio_callback(input_block, self.block_frame, None, None)
                    except Exception:
                        printt(traceback.format_exc())
                        stop.set()  # streams_active() now reports the route down, so tick() stops it
                        return
                    finally:
                        self.native_inflight_frames = 0
        finally:
            revert_priority()

    def native_fifo_input_callback(self, indata, frames, times, status):
        available = self.native_input_fifo.write(select_channels(indata, self.input_selectors))
        if available >= self.block_frame:
            self.native_worker_wakeup.set()

    def output_audio_callback(self, outdata, frames, times, status):
        self.note_read_period(self.output_queue, frames)
        block, dropped = self.read_audio_target(self.output_queue, frames)
        if block is not None:
            self.output_flowing = True
        if self.output_flowing and self.running and (block is None or block.shape[0] < frames):
            self.output_underruns += 1
        mono = self.write_output_block(outdata, block, frames, skipped=bool(dropped))
        # Use the real device callback timeline for recording.  The output
        # can be delayed by the engine's buffers, which is intentionally preserved.
        self.recorder.enqueue("output", mono)

    def note_read_period(self, target, frames):
        """Audio callbacks: remember the most frames a device has read from ``target`` at once (its period)."""
        periods = self.__dict__.setdefault("_read_periods", {})
        entry = periods.get(id(target))
        if entry is None or entry[0] is not target:
            periods[id(target)] = (target, int(frames))
        elif frames > entry[1]:
            periods[id(target)] = (target, int(frames))

    def read_period(self, target):
        """The most frames a device has read from ``target`` at once, or 0 before it has read."""
        entry = self.__dict__.get("_read_periods", {}).get(id(target))
        return entry[1] if entry is not None and entry[0] is target else 0

    @staticmethod
    def read_audio_target(target, frames):
        """(the next audio or None, frames or blocks dropped before it), read in one step."""
        if target is None:
            return None, 0
        if isinstance(target, AudioFrameFifo):
            return target.read_with_dropped(frames)
        if isinstance(target, BlockQueue):
            block, dropped = target.get_with_dropped()
        else:
            dropped = 0
            try:
                block = target.get_nowait()
            except queue.Empty:
                block = None
        if block is not None and block.ndim == 1:
            block = block[:, None]
        return block, dropped

    def play_seam(self, role, target, block, frames, skipped=False):
        """What to play from ``block`` (read from ``target``): faded where the audio broke off or
        skipped ahead, so an underrun or a dropped block is not a click. Audio callbacks only."""
        seams = self.__dict__.setdefault("_play_seams", {})
        entry = seams.get(role)
        if entry is None or entry[0] is not target:  # a new stream's queue starts from silence
            entry = (target, OutputSeam())
            seams[role] = entry
        mono = None if block is None else (block[:, 0] if block.ndim == 2 else block)
        return entry[1].apply(mono, frames, skipped)

    def write_output_block(self, outdata, block, frames=None, skipped=False):
        """Fill the output with the next audio (faded at gaps); returns the mono samples played."""
        outdata.fill(0)
        frames = outdata.shape[0] if frames is None else frames
        mono = self.play_seam("output", self.output_queue, block, frames, skipped)
        scatter_mono(outdata, mono[: outdata.shape[0]], self.output_selectors)
        return mono

    def start_monitor_stream(self):
        if self.monitor_shares_asio:
            return  # opened with the ASIO stream it shares
        self.monitor_stream = None
        if self.monitor_device_index is None:
            self.monitor_queue = None
            return
        try:
            self.monitor_channels = self.stream_channels(
                self.monitor_device_index, "output", self.monitor_selectors
            )
            monitor_options = self.stream_kwargs(self.monitor_api)
            sd.check_output_settings(
                device=self.monitor_device_index,
                channels=self.monitor_channels,
                dtype="float32",
                samplerate=self.samplerate,
                **check_options(monitor_options),
            )
            self.monitor_queue = AudioFrameFifo(1, max_frames=self.block_frame * 4)
            self.monitor_stream = sd.OutputStream(
                device=self.monitor_device_index,
                callback=self.watch_asio(self.monitor_api, self.monitor_audio_callback),
                blocksize=0,
                samplerate=self.samplerate,
                channels=self.monitor_channels,
                dtype="float32",
                **monitor_options,
            )
            self.monitor_stream.start()
        except Exception as error:
            if self.monitor_stream is not None:
                self.monitor_stream.close()
            self.monitor_stream = None
            self.monitor_queue = None
            # Not fatal: conversion continues on the main output only.
            self.emit("error", {"code": "monitor_failed", "message": str(error)})

    def monitor_mute_gain(self, frames):
        """The monitor's mute, as a gain for the next ``frames`` samples: 1 or 0, or a ramp over
        the block in which ``monitor_muted`` changed, so muting and unmuting do not click."""
        target = np.float32(0.0 if self.settings.monitor_muted else 1.0)
        level = self.__dict__.get("_monitor_mute_level", target)
        self._monitor_mute_level = target
        if level == target or frames <= 0:
            return target
        return np.linspace(level, target, frames, dtype=np.float32)

    def monitor_audio_callback(self, outdata, frames, times, status):
        outdata.fill(0)
        self.write_monitor_block(outdata, frames)

    def write_monitor_block(self, outdata, frames):
        """Write the next monitor audio to its channels, leaving the others."""
        self.note_read_period(self.monitor_queue, frames)
        block, dropped = self.read_audio_target(self.monitor_queue, frames)
        mono = self.play_seam("monitor", self.monitor_queue, block, frames, bool(dropped))
        if block is None and not mono.any():
            return  # nothing to fade out either: leave the channels alone
        scatter_mono(outdata, mono, self.monitor_selectors)

    def stop(self):
        was_running = self.running
        self.running = False
        if getattr(self, "requested_block_time", None) is not None:  # back to the chosen chunk (fit again next start)
            self.settings.block_time, self.requested_block_time = self.requested_block_time, None
        self.stop_file_playback()
        if self.recorder.active:
            self.stop_recording()
        if self.native_worker_stop is not None:
            self.native_worker_stop.set()
        if self.native_worker_wakeup is not None:
            self.native_worker_wakeup.set()
        self.close_streams("input_stream", "output_stream", "monitor_stream")
        self.stream = None
        self.asio_frames = None
        self.native_inflight_frames = 0
        self.output_queue = None
        self.monitor_queue = None
        self.native_input_fifo = None
        if self.native_worker is not None and self.native_worker.is_alive():
            self.native_worker.join(timeout=0.5)
        self.native_worker = None
        self.native_worker_stop = None
        self.native_worker_wakeup = None
        self.latest_input_meter = 0.0
        self.latest_output_meter = 0.0
        self.latest_monitor_meter = 0.0
        self._clear_merge_preview(restore_settings=True)
        gc.unfreeze()  # frozen objects are never collected; start_stream freezes afresh
        if was_running:
            self.status(
                "passthrough_stopped" if self.function == "im" else "conversion_stopped"
            )
            self.emit_state()

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def audio_callback(self, indata, frames, times, status):
        """Process one input-audio callback block (waiting while a new voice takes over)."""
        with self.voice_lock:
            return self.convert_block(indata, frames, times, status)

    def convert_block(self, indata, frames, times, status):
        """Process one input-audio callback block."""
        start_time = time.perf_counter()
        settings = self.settings
        indata = _to_mono(indata)
        indata *= np.float32(settings.input_gain)
        # Round loud mic peaks smoothly above -1 dBFS instead of hard flat-top clipping.
        indata = soft_clip(indata, knee=SAFETY_KNEE)
        self.recorder.enqueue("input", indata)
        meter_now = time.perf_counter()
        if meter_now - self.last_input_meter_update >= METER_INTERVAL_SECONDS:
            self.latest_input_meter = peak_meter(indata)
            self.last_input_meter_update = meter_now
        if self.function == "vc" and self.__dict__.get("input_hpf_sos") is not None:
            filtered, self.input_hpf_zi = sosfilt(self.input_hpf_sos, indata.astype(np.float64), zi=self.input_hpf_zi)
            indata = filtered.astype(np.float32)
        denoised = self.ingest_block(indata)
        parallel = bool(denoised and self.function == "vc" and getattr(self, "_last_ingest_parallel", False))
        block = (self.input_wav_denoise if denoised else self.input_wav)[-self.block_frame :]
        # Every block is converted, silence included: the model's own state has to keep running.
        if self.function == "vc":
            if parallel:
                raw_block = self.input_wav[-self.block_frame :]
                clean_block = self.input_wav_denoise[-self.block_frame :]
                gate_block = getattr(self, "_input_gate_gains", None)
                output = self.voice.process(raw_block, clean=clean_block, gate=gate_block)
            else:
                output = self.voice.process(block)
            swap_old = self.__dict__.pop("_swap_old_voice", None)
            if swap_old is not None:
                old_voice, old_gain_ratio = swap_old
                try:
                    if parallel and getattr(old_voice, "parallel_clean_shift", 0) == getattr(self.voice, "parallel_clean_shift", 0):
                        old_out = old_voice.process(raw_block, clean=clean_block, gate=gate_block)
                    else:
                        old_out = old_voice.process(block)
                    n = min(SWAP_FADE_SAMPLES, output.shape[0], old_out.shape[0])
                    if n > 0:
                        t = torch.linspace(0.0, torch.pi, n, device=output.device, dtype=output.dtype)
                        w = 0.5 * (1.0 - torch.cos(t))
                        output = output.clone()
                        output[:n] = (old_out[:n].to(output.device, output.dtype) * old_gain_ratio) * (1.0 - w) + output[:n] * w
                        self._swap_fade_pending = False
                except Exception:
                    pass
                del old_voice
        else:
            self._swap_old_voice = None
            output = block.clone()
        return self.finish_block(output, start_time)

    # ------------------------------------------------------------------
    # Input noise reduction

    def hushwire_status(self):
        """For the UI: "ready", "needs_download", "downloading", "failed" or "unavailable"."""
        if not hushwire.available():
            return "unavailable"
        if hushwire.model_ready(self.settings.hushwire_model):
            return "ready"
        return self.hushwire_download or "needs_download"

    def build_denoiser(self, method):
        """A fresh denoiser and its delay in seconds, or None when it can't run here."""
        if method == "rnnoise":
            if not rnnoise.available():
                return None
            return rnnoise.RNNoise(), RNNOISE_DELAY_SECONDS
        variant = self.settings.hushwire_model
        if method == "hushwire" and hushwire.available() and hushwire.model_ready(variant):
            try:
                denoiser = hushwire.Hushwire(variant)
            except Exception as error:  # a damaged model file, or the runtime refusing it
                printt("Hushwire could not start: %s", error)
                return None
            return denoiser, denoiser.delay_seconds(self.block_frame)
        return None

    def denoiser_key(self, method):
        """Built denoisers are kept per method, and per model for Hushwire, so switching back is instant."""
        return f"hushwire:{self.settings.hushwire_model}" if method == "hushwire" else method

    def parallel_hold(self, delay, voice=None):
        """Samples to hold the raw mic back so this denoiser runs inside the voice's lookahead, or None when it can't.

        The voice's content encoder and pitch tracker hear the raw mic; the rest hears the cleaned one, which has to
        be exactly ``parallel_clean_shift`` frames behind it. RNNoise's delay is that long, so it holds nothing back
        and adds nothing; Hushwire's is 539 samples longer, so it adds those 11 ms instead of its whole 31."""
        if self.function != "vc" or self.samplerate != 48000:
            return None
        if os.environ.get("CAUSALVC_PARALLEL_DENOISE", "1") in ("0", "off", "false"):
            return None
        v = self.voice if voice is None else voice
        shift = int(getattr(v, "parallel_clean_shift", 0))
        hold = round(delay * self.samplerate) - 480 * shift
        return hold if shift > 0 and 0 <= hold <= RAW_HISTORY_SAMPLES else None

    def held_raw(self, indata, hold):
        """The raw mic ``hold`` samples late, as long as ``indata``. Called for every block, so that the audio held
        back is there from the first block a denoiser needs it."""
        history = np.concatenate([self.raw_history, indata])
        self.raw_history = history[-RAW_HISTORY_SAMPLES:].copy()
        end = history.shape[0] - hold
        return history[end - indata.shape[0] : end]

    def refresh_denoiser(self):
        """Use the input denoiser the settings ask for, keeping the reported delay in step."""
        lock = self.__dict__.setdefault("denoise_lock", threading.RLock())
        while True:
            with lock:
                if not self.running or getattr(self, "block_frame", None) is None:
                    return
                method = self.settings.input_denoise_method
                if self.settings.input_denoise:
                    key = self.denoiser_key(method)
                    if key not in self.denoisers:
                        cache = self.denoisers
                        block_frame = self.block_frame
                    else:
                        chosen = self.denoisers[key]
                        key = None
                else:
                    chosen = None
                    key = None
                if key is None:
                    denoiser, delay = chosen or (None, 0.0)
                    hold = self.parallel_hold(delay) if denoiser is not None else None
                    parallel = hold is not None
                    reported_delay = hold / self.samplerate if parallel else delay
                    if denoiser is self.active_denoiser and parallel == self.parallel_denoise_active:
                        return
                    self.delay_time += reported_delay - self.active_denoise_reported_delay
                    self.active_denoiser, self.active_denoise_delay = denoiser, delay
                    self.active_denoise_method = method if denoiser is not None else None
                    self.parallel_denoise_active = parallel
                    self.raw_hold = hold or 0
                    self.active_denoise_reported_delay = reported_delay
                    names = {"rnnoise": "RNNoise", "hushwire": f"Hushwire (Amazon Voice Focus, {self.settings.hushwire_model})"}
                    if denoiser is not None:
                        if parallel:
                            printt("Input noise reduction: %s, %d ms added (the rest of its %d ms runs in the voice's lookahead)",
                                   names[method], round(reported_delay * 1000), round(delay * 1000))
                        else:
                            printt("Input noise reduction: %s, %d ms", names[method], round(delay * 1000))
                    elif self.settings.input_denoise:
                        printt("Input noise reduction: %s is not available, so the input is not denoised", names[method])
                    else:
                        printt("Input noise reduction: off")
                    return
            # Build outside denoise_lock so Hushwire's first-time WASM compile never stalls the audio thread.
            built = self.build_denoiser(method)
            with lock:
                if not self.running or self.denoisers is not cache or self.block_frame != block_frame:
                    return
                if self.denoiser_key(method) == key:
                    self.denoisers.setdefault(key, built)

    def refresh_treble_softener(self):
        """Soften sudden treble in the converted voice when the settings ask for it, keeping the reported delay in step."""
        if not self.running or getattr(self, "block_frame", None) is None:
            return
        wanted = self.settings.soften_treble and self.function == "vc"
        if wanted == (self.treble_softener is not None):
            return
        self.treble_softener = TrebleSoftener() if wanted else None
        self.delay_time += TREBLE_SOFTENER_DELAY if wanted else -TREBLE_SOFTENER_DELAY
        printt("Treble softener: %s", "on, 5 ms" if wanted else "off")

    def refresh_formant_shifter(self):
        """Shift formants on the converted voice when formant_shift is non-zero, keeping reported delay in step."""
        if not self.running or getattr(self, "block_frame", None) is None:
            return
        shift = float(self.settings.formant_shift)
        wanted = abs(shift) >= 1e-4 and self.function == "vc"
        shifter = self.__dict__.get("formant_shifter")  # engines built without __init__ (tests) have none yet
        if wanted:
            if shifter is None:
                self.formant_shifter = FormantShifter(shift, self.samplerate)
                self.delay_time += FORMANT_SHIFTER_DELAY
                printt("Formant shift: %+.1f st (%d ms)", shift, round(FORMANT_SHIFTER_DELAY * 1000))
            else:
                shifter.set_shift(shift)
        elif shifter is not None:
            self.formant_shifter = None
            self.delay_time -= FORMANT_SHIFTER_DELAY
            printt("Formant shift: off")

    def refresh_output_lpf(self):
        """Enable or disable the 13 kHz stopband Chebyshev-II output LPF with a 1-block crossfade."""
        if not self.running or getattr(self, "samplerate", None) is None:
            return
        wanted = bool(self.settings.output_lpf) and self.function == "vc"
        lpf = self.output_lpf
        if lpf is None:
            self.output_lpf = OutputLowPass(self.samplerate, enabled=wanted)
        else:
            lpf.set_enabled(wanted)
        printt("Output low-pass (13 kHz stop, air refilled): %s", "on" if wanted else "off")

    def download_hushwire(self):
        """Accept Hushwire's download notice and fetch its model in the background."""
        if not hushwire.available():
            raise EngineError("hushwire_unavailable", "wasmtime is not installed; reinstall the project.")
        variant = self.settings.hushwire_model
        if hushwire.model_ready(variant) or self.hushwire_download == "downloading":
            return
        hushwire.accept_download()
        self.hushwire_download = "downloading"
        self.emit_state()

        def fetch():
            try:
                path = hushwire.ensure_model(variant)
            except Exception as error:
                self.hushwire_download = "failed"
                printt("Hushwire model download failed: %s", error)
                self.emit("error", {"code": "hushwire_download_failed", "message": str(error)})
            else:
                self.hushwire_download = None
                printt("Hushwire model downloaded: %s", path)
                self.status("hushwire_downloaded")
                with self.denoise_lock:
                    # A denoiser that was missing for want of the model is built now.
                    if self.denoisers.get(f"hushwire:{variant}", False) is None:
                        del self.denoisers[f"hushwire:{variant}"]
                self.refresh_denoiser()
            self.emit_state()

        threading.Thread(target=fetch, name="hushwire-download", daemon=True).start()

    def ingest_block(self, indata):
        """Write one input block into the buffers: denoise first (so adaptive noise profiles never
        reset on gated silence), then smooth noise gate on the cleaned signal.

        Returns whether the denoised buffer holds this block.
        """
        settings = self.settings
        gate = self.__dict__.setdefault("noise_gate", NoiseGate(self.samplerate))
        with self.__dict__.setdefault("denoise_lock", threading.RLock()):
            denoiser = self.active_denoiser
            parallel = bool(denoiser is not None and getattr(self, "parallel_denoise_active", False))
            hold = self.raw_hold if parallel else 0
        raw = self.held_raw(indata, hold)
        self._last_ingest_parallel = parallel
        if denoiser is None:
            gated = gate.process(indata, settings.noise_gate_db)
            self.input_wav[-gated.shape[0] :] = torch.from_numpy(gated).to(self.config.device)
            return False
        # Both denoisers keep a recurrent state, so they see continuous raw audio in order.
        denoised = gate.process(denoiser.process(indata), settings.noise_gate_db)
        self.input_wav_denoise[-self.block_frame :] = torch.from_numpy(denoised).to(self.config.device)
        if parallel:
            self.input_wav[-raw.shape[0] :] = torch.from_numpy(raw).to(self.config.device)
            self._input_gate_gains = torch.from_numpy(gate.last_frame_gains).to(self.config.device)
        return True

    def finish_block(self, output, start_time):
        """Apply output gain and file volume, update meters, queue the block."""
        settings = self.settings
        before_gain = output[: self.block_frame].cpu().numpy()
        if self.__dict__.get("_swap_fade_pending") and before_gain.size > 0:
            n = min(SWAP_FADE_SAMPLES, before_gain.shape[0])
            w = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n, endpoint=False, dtype=np.float32)))
            prev = np.float32(self.__dict__.get("_last_vc_sample", 0.0))
            before_gain = before_gain.copy()
            before_gain[:n] = prev * (1.0 - w) + before_gain[:n] * w
            self._swap_fade_pending = False
        if before_gain.size > 0:
            self._last_vc_sample = float(before_gain[-1])
        softener = self.treble_softener
        if softener is not None:
            before_gain = softener.process(before_gain)
        shifter = self.__dict__.get("formant_shifter")
        if shifter is not None:
            before_gain = shifter.process(before_gain)
        lpf = self.output_lpf
        if lpf is not None:
            before_gain = lpf.process(before_gain)
        self.loudness.process(before_gain)
        # Smooth gain-envelope peak limiter (transparent below -1 dBFS, no low-knee tanh buzz).
        output_limiter = self.__dict__.setdefault("output_limiter", PeakLimiter(self.samplerate))
        gained = before_gain * np.float32(settings.output_gain)
        output_mono = output_limiter.process(gained)
        # The file-player volume is applied after conversion, so each 1% step controls the audible result.
        if self.file_source_active:
            vol = np.float32(np.clip(settings.file_input_volume, 0.0, 1.0))
            output_mono = output_mono * vol
            monitor_src = gained * vol
        else:
            monitor_src = gained
        monitor_active = self.monitor_queue is not None or self.monitor_device_index is not None
        if monitor_active:
            if not getattr(self, "_monitor_was_active", False):
                self.monitor_limiter = PeakLimiter(self.samplerate)
            self._monitor_was_active = True
            monitor_limiter = self.__dict__.setdefault("monitor_limiter", PeakLimiter(self.samplerate))
            monitor_mono = monitor_limiter.process(monitor_src * np.float32(settings.monitor_gain))
            monitor_mono = monitor_mono * self.monitor_mute_gain(monitor_mono.shape[0])
        else:
            self._monitor_was_active = False
            monitor_mono = None
        meter_now = time.perf_counter()
        if meter_now - self.last_output_meter_update >= METER_INTERVAL_SECONDS:
            self.latest_output_meter = peak_meter(output_mono)
            self.latest_monitor_meter = (
                0.0 if (self.monitor_device_index is None or monitor_mono is None) else peak_meter(monitor_mono)
            )
            if self.function == "vc" and hasattr(self, "voice") and hasattr(self.voice, "latest_pitch_hz"):
                in_hz, out_hz = self.voice.latest_pitch_hz()
                self.latest_input_pitch_hz = in_hz
                self.latest_output_pitch_hz = out_hz
            else:
                self.latest_input_pitch_hz = 0.0
                self.latest_output_pitch_hz = 0.0
            self.last_output_meter_update = meter_now
        self.native_inflight_frames = 0
        self.queue_output(self.output_queue, output_mono)
        if monitor_mono is not None:
            self.queue_output(self.monitor_queue, monitor_mono)
        if self.running:
            infer_s = time.perf_counter() - start_time
            self.latest_infer_time = int(infer_s * 1000)
            self.recent_infer_peak_s = max(infer_s, getattr(self, "recent_infer_peak_s", 0.0) * 0.99)
        return output_mono

    def queued_frames(self, target):
        """Frames waiting in an output queue or FIFO."""
        if target is None:
            return 0
        if isinstance(target, AudioFrameFifo):
            return target.available_frames
        return target.qsize() * self.block_frame

    def queue_output(self, target, block):
        """Queue a finished block, or drop it if it is silence over a backlog."""
        if target is None:
            return
        seams = self.__dict__.setdefault("_output_seams", {})
        seam = seams.get(id(target))
        now = time.perf_counter()
        if seam is None or seam[0] is not target:
            fifo = isinstance(target, AudioFrameFifo) and not self.file_source_active
            seam = [target, 0.0, False, OutputReserve(target, self.samplerate, self.block_frame) if fifo else None]
            seams[id(target)] = seam
            ahead = seam[3].first(now) if fifo and target.available_frames == 0 else 0
            if ahead:  # so a late chunk doesn't have to leave a gap to make room for the next one
                self.enqueue_audio_target(target, np.zeros(ahead, dtype=np.float32))
        reserve = seam[3]
        if reserve is not None:
            reserve.update(now, getattr(self, "latest_infer_time", 0) / 1000)
        silent = block.size == 0 or float(np.max(np.abs(block))) < BACKLOG_SILENCE_PEAK
        if not self.file_source_active and silent:
            infer_s = max(self.latest_infer_time / 1000, getattr(self, "recent_infer_peak_s", 0.0))
            margin = max(BACKLOG_MARGIN_SECONDS, 2 * infer_s)
            queued = self.queued_frames(target)
            if isinstance(target, AudioFrameFifo):
                # Input and output share the device's timing, so just before a block is written the queue
                # normally holds less than one device period. Anything over a period plus the margin is a
                # backlog from a stall: drop that much from the front of this silence (one block at most).
                # What the reserve has measured as spare goes too: usually less than that, and after a change
                # of the device's period often most of it.
                cut = queued - int(margin * self.samplerate) - self.read_period(target)
                cut = min(block.shape[0], max(cut, reserve.spare() if reserve is not None else 0))
                if cut < BACKLOG_SMALLEST_CUT:
                    cut = 0
                elif reserve is not None:
                    reserve.dropped(cut)
            else:  # whole blocks: drop one only when enough stays queued to cover it
                cut = block.shape[0] if queued >= self.block_frame + int(margin * self.samplerate) else 0
            if cut > 0:
                self.trimmed_frames += cut
                seam[2] = True
                printt(
                    "Output backlog %.0f ms: dropped %.0f ms of silence to catch up",
                    1000 * queued / self.samplerate,
                    1000 * cut / self.samplerate,
                )
                if cut >= block.shape[0]:
                    return
                block = block[cut:]
        if seam[2] and block.size > 0:
            n = min(BACKLOG_RAMP_SAMPLES, block.shape[0])
            w = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
            block = block.copy()
            block[:n] = np.float32(seam[1]) * (1.0 - w) + block[:n] * w
            seam[2] = False
        if block.size > 0:
            seam[1] = float(block[-1])
        self.enqueue_audio_target(target, block)

    def log_underruns(self):
        """Command thread: report new output underruns every few seconds."""
        new = self.output_underruns - self.logged_underruns
        now = time.monotonic()
        if new <= 0 or now - self.underrun_logged_at < UNDERRUN_LOG_SECONDS:
            return
        self.logged_underruns = self.output_underruns
        self.underrun_logged_at = now
        printt("Output underruns: %d (+%d): the output ran dry, an audible gap", self.output_underruns, new)

    def base_stream_latency(self):
        """Device buffer latency not already counted inside ``queued_ms``."""
        in_stream = getattr(self, "input_stream", None)
        out_stream = getattr(self, "output_stream", None) or getattr(self, "stream", None)
        out_lat = stream_side_latency(out_stream, "output")
        if self.file_source_active:
            return out_lat
        in_lat = stream_side_latency(in_stream, "input")
        if getattr(self, "native_input_fifo", None) is not None:
            return in_lat + out_lat
        block_s = self.block_frame / self.samplerate if getattr(self, "samplerate", 0) else self.settings.block_time
        if isinstance(getattr(self, "output_queue", None), AudioFrameFifo):
            return out_lat + max(in_lat, block_s)
        return max(out_lat, block_s) + max(0.0, in_lat - block_s)

    def compute_initial_delay(self):
        return self.base_stream_latency() + (self.voice.delay_seconds if self.function == "vc" else 0.0)

    def queued_ms(self):
        """Audio waiting between the mic and the output right now, in ms."""
        if not self.running or not self.samplerate:
            return None
        target = self.output_queue
        native_in = self.native_input_fifo is not None
        if target is None:
            frames = 0
        elif isinstance(target, AudioFrameFifo):
            frames = target.available_frames if native_in or self.file_source_active else max(0, target.available_frames - self.block_frame)
        else:
            frames = max(0, target.qsize() - 1) * self.block_frame
        if native_in:
            frames += self.native_input_fifo.available_frames + getattr(self, "native_inflight_frames", 0)
        return round(1000 * frames / self.samplerate)

    @staticmethod
    def enqueue_audio_target(target, block):
        if target is None:
            return
        if isinstance(target, AudioFrameFifo):
            target.write(block)
        else:
            enqueue_latest(target, block.copy())

    # ------------------------------------------------------------------
    # Routing helpers
    # ------------------------------------------------------------------
    def get_automatic_samplerate(self, model_rate):
        """The active audio route's clock; the model itself needs 48 kHz (see prepare_inference)."""
        return self.get_routing_samplerate(preferred_rates=[model_rate])

    def get_routing_samplerate(self, preferred_rates=()):
        """Find a sample rate that every active stream can actually open."""
        input_info = sd.query_devices(device=sd.default.device[0])
        output_info = sd.query_devices(device=sd.default.device[1])

        candidates = []
        # The model's rate first: any other rate fails in prepare_inference
        # anyway, and WASAPI converts to it when the mixer runs at another.
        for rate in (
            *preferred_rates,
            *(() if self.file_source_active else (input_info["default_samplerate"],)),
            output_info["default_samplerate"],
            48000,
            44100,
            40000,
        ):
            rate = int(round(rate))
            if rate > 0 and rate not in candidates:
                candidates.append(rate)

        checks = [
            (sd.check_output_settings, sd.default.device[1], self.output_channels, self.output_api)
        ]
        if not self.file_source_active:
            checks.append(
                (sd.check_input_settings, sd.default.device[0], self.input_channels, self.input_api)
            )
        if self.monitor_device_index is not None:
            checks.append(
                (
                    sd.check_output_settings,
                    self.monitor_device_index,
                    self.stream_channels(
                        self.monitor_device_index, "output", self.monitor_selectors
                    ),
                    self.monitor_api,
                )
            )

        errors = []
        for rate in candidates:
            try:
                for checker, device, channels, api in checks:
                    checker(
                        device=device,
                        channels=channels,
                        dtype="float32",
                        samplerate=rate,
                        **check_options(stream_options(sd, api)),
                    )
            except sd.PortAudioError as error:
                errors.append(f"{rate} Hz: {error}")
                continue
            printt("Selected common sample rate: %s", rate)
            return rate

        raise EngineError(
            "no_common_samplerate",
            "The selected input, output, and monitor devices have no common sample rate. "
            "Set the devices to the same rate (usually 48 kHz or 44.1 kHz).\n"
            + "\n".join(errors[-3:]),
        )

    @staticmethod
    def stream_channels(device, direction, selectors):
        """Channels to open: enough to reach every selected JACK port."""
        if selectors:
            return max(selectors) + 1
        max_key = "max_input_channels" if direction == "input" else "max_output_channels"
        return min(int(sd.query_devices(device=device)[max_key]), 2)

    def get_device_channels(self):
        return self.stream_channels(sd.default.device[0], "input", self.input_selectors)

    def get_output_channels(self):
        return self.stream_channels(sd.default.device[1], "output", self.output_selectors)

    # ------------------------------------------------------------------
    # File input
    # ------------------------------------------------------------------
    def file_select(self, path):
        if not isinstance(path, str) or not os.path.isfile(path):
            raise EngineError("no_audio_file", f"Audio file not found: {path}")
        if not os.path.isfile(self.ffmpeg_path):
            raise EngineError(
                "ffmpeg_missing",
                "FFmpeg was not found. Install ffmpeg and make sure it is on PATH.",
            )
        self.stop_file_playback()
        self.file_input_path = path
        self.status("file_selected", name=os.path.basename(path))
        self.emit_state()

    def file_play(self):
        if not self.file_source_active or not self.file_input_path:
            raise EngineError("no_audio_file", "Select an audio file first.")
        if not os.path.isfile(self.ffmpeg_path):
            raise EngineError("ffmpeg_missing", "FFmpeg was not found.")
        if self.output_stream is None:
            try:
                self.prepare_file_playback_output()
            except EngineError:
                raise
            except Exception as error:
                raise EngineError("audio_start_failed", str(error)) from error
        if self.file_audio_source is None:
            settings = self.settings
            # Blocks of silence fed after the file ends, so the model's delay plays out.
            tail_blocks = max(2, int(0.1 / settings.block_time) + 2)
            try:
                self.file_audio_source = FileAudioSource(
                    self.ffmpeg_path,
                    self.file_input_path,
                    self.samplerate,
                    self.block_frame,
                    self.handle_file_audio_block,
                    tail_blocks=tail_blocks,
                )
            except OSError as error:
                raise EngineError("file_error", str(error)) from error
        self.file_audio_source.play()
        self.status("playing")
        self.emit_state()

    def file_pause(self):
        if self.file_audio_source is not None:
            self.file_audio_source.pause()
        self.status("paused")
        self.emit_state()

    def file_stop(self):
        self.stop_file_playback()
        self.status("playback_stopped")
        self.emit_state()

    def file_seek(self, seconds):
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            raise EngineError("bad_request", "seconds must be a number")
        if self.file_audio_source is not None:
            self.file_audio_source.seek(max(0.0, float(seconds)))

    def prepare_file_playback_output(self):
        """Open an output-only stream to preview a file without converting."""
        self.set_devices()
        self.input_channels = 1
        self.output_channels = self.get_output_channels()
        self.samplerate = self.get_automatic_samplerate(48000)
        self.zc = self.samplerate // 100
        self.asio_frames = None
        self.asio_latency = self.asio_request()
        self.block_frame = max(
            self.zc,
            int(round(self.settings.block_time * self.samplerate / self.zc)) * self.zc,
        )
        self.start_file_stream()

    def handle_file_audio_block(self, block):
        if self.running:
            self.audio_callback(block[:, None], self.block_frame, None, None)
            return
        volume = float(np.clip(self.settings.file_input_volume, 0.0, 1.0))
        block = soft_clip(block * np.float32(volume))
        self.enqueue_audio_target(self.output_queue, block)
        self.enqueue_audio_target(
            self.monitor_queue,
            soft_clip(block * np.float32(self.settings.monitor_gain)) * self.monitor_mute_gain(block.shape[0]),
        )

    def stop_file_playback(self):
        if self.file_audio_source is not None:
            self.file_audio_source.stop()
            self.file_audio_source = None
        self.file_state = (False, False)
        if not self.running and self.output_stream is not None:
            # Close the preview-only output opened by file_play.
            self.close_streams("output_stream", "monitor_stream")
            self.stream = None

    def close_streams(self, *names):
        """Close the named streams once each; a shared ASIO stream is held by
        several roles, and every role holding it is cleared."""
        roles = ("input_stream", "output_stream", "monitor_stream")
        for name in names:
            stream = getattr(self, name, None)
            if stream is None:
                continue
            stream.abort()
            stream.close()
            for role in roles:
                if getattr(self, role, None) is stream:
                    setattr(self, role, None)

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------
    def start_recording(self):
        if not self.running:
            raise EngineError("record_requires_running", "Start conversion before recording.")
        if self.recorder.active:
            return
        folder = self.settings.recording_folder or DEFAULT_RECORDING_FOLDER
        try:
            self.recorder.start(folder, self.samplerate, self.settings.recording_mode)
        except OSError as error:
            raise EngineError("recording_failed", str(error)) from error
        self.status("recording_started")
        self.emit_state()

    def stop_recording(self):
        if not self.recorder.active:
            return []
        self.recorder.stop()
        saved_paths = list(getattr(self.recorder, "last_saved_paths", []))
        if saved_paths:
            self.status("recording_saved", paths=saved_paths)
        self.emit_state()
        return saved_paths
