"""Drive the engine with a CausalVC voice and check the audio path.

The streaming backend converts each block as it arrives, so the engine must
hand it exactly the input blocks, in order, and pass its output through
without a context window or splice.  Skipped when the voice's project
or a CUDA device is not available.
"""

import threading
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from engine.core import RealtimeEngine
from engine.settings import EngineSettings, look_back_seconds
from infer import causalvc_backend
from tools.model_registry import discover_models
from tools.wav_recorder import WavRecorder

RATE = 48000
MODELS = Path(__file__).resolve().parent.parent / "models"


def find_voice():
    for model in discover_models(MODELS):
        if model.is_file:  # a .cvc needs nothing else
            return model
        if causalvc_backend.is_causalvc(model.model_path):
            spec = json.loads(model.model_path.read_text())
            if os.path.isdir(spec.get("project") or causalvc_backend.REPOSITORY):
                return model
    return None


def causalvc_engine(model, block_time, device):
    engine = RealtimeEngine.__new__(RealtimeEngine)
    engine.settings = EngineSettings(block_time=block_time, pitch=0)
    engine.config = SimpleNamespace(device=device)
    engine.function = "vc"
    engine.running = False
    engine.recorder = WavRecorder()
    engine.chunk_tap = None
    engine.monitor_device_index = None
    engine.output_queue = None
    engine.monitor_queue = None
    engine.last_input_meter_update = 0.0
    engine.last_output_meter_update = 0.0
    engine.emit = lambda event, data: None
    engine.load_model(model)
    engine.denoise_lock = threading.RLock()
    engine.hushwire_download = None
    engine.prepare_inference(RATE)
    return engine


@unittest.skipUnless(torch.cuda.is_available() and find_voice(), "needs CUDA and a CausalVC voice")
class CausalVCBackendTest(unittest.TestCase):
    def test_registry_lists_the_voice_without_an_index(self):
        model = find_voice()
        self.assertTrue(str(model.model_path).endswith(causalvc_backend.SUFFIXES))

    def test_block_is_rounded_to_whole_frames(self):
        device = torch.device(f"cuda:{torch.cuda.device_count() - 1}")
        engine = causalvc_engine(find_voice(), block_time=0.05, device=device)
        self.assertEqual(engine.block_frame % causalvc_backend.BLOCK_MULTIPLE, 0)

    def test_engine_output_is_the_backend_output(self):
        device = torch.device(f"cuda:{torch.cuda.device_count() - 1}")
        model = find_voice()
        engine = causalvc_engine(model, block_time=0.04, device=device)
        block = engine.block_frame
        time = np.arange(RATE * 2) / RATE
        # A voiced-like tone with harmonics and a slow level change.
        signal = sum(np.sin(2 * np.pi * 150 * k * time) / k for k in range(1, 9))
        signal = (0.05 * signal * (0.6 + 0.4 * np.sin(2 * np.pi * 1.5 * time))).astype(np.float32)

        outputs = []
        for start in range(0, signal.shape[0] - block + 1, block):
            outputs.append(engine.audio_callback(signal[start : start + block, None].copy(), block, None, None).copy())
        output = np.concatenate(outputs)

        self.assertTrue(np.isfinite(output).all())
        self.assertGreater(float(np.abs(output[RATE:]).max()), 1e-3)
        # Same blocks straight through a second backend at the engine's look-back: identical up to the
        # random noise in the model's excitation, so compare the envelopes.
        direct = causalvc_backend.CausalVC(
            0,
            str(model.model_path),
            device,
            cuda_graphs=engine.settings.cuda_graphs,
            content_look_back=look_back_seconds(engine.settings.content_look_back),
        )
        direct.warm(block)  # as the engine does: with a CUDA graph the stream starts from recorded silence
        reference = torch.cat(
            [
                direct.process(torch.from_numpy(signal[start : start + block]).to(device))
                for start in range(0, signal.shape[0] - block + 1, block)
            ]
        ).cpu().numpy()
        frame = RATE // 100
        envelope = lambda x: np.sqrt((x[: len(x) // frame * frame].reshape(-1, frame) ** 2).mean(1))  # noqa: E731
        got, want = envelope(output[RATE // 2 :]), envelope(reference[RATE // 2 :])
        self.assertGreater(float(np.corrcoef(got, want)[0, 1]), 0.98)

    def test_a_checkpoint_swaps_in_while_another_thread_converts(self):
        device = torch.device(f"cuda:{torch.cuda.device_count() - 1}")
        model = find_voice()
        engine = causalvc_engine(model, block_time=0.04, device=device)
        engine.delay_time = 0.1
        block = engine.block_frame
        noise = (0.05 * np.random.default_rng(0).standard_normal((block, 1))).astype(np.float32)
        old = engine.voice
        stop, failures, converted = threading.Event(), [], [0]

        def audio():
            while not stop.is_set():
                try:
                    output = engine.audio_callback(noise.copy(), block, None, None)
                    if not np.isfinite(output).all():
                        failures.append("not finite")
                    converted[0] += 1
                except Exception as error:  # noqa: BLE001 - the test reports it
                    failures.append(repr(error))
                    return

        thread = threading.Thread(target=audio)
        thread.start()
        try:
            engine.swap_voice(model)  # the same file stands in for another checkpoint
            before = converted[0]
            while converted[0] < before + 5 and thread.is_alive():
                stop.wait(0.01)
        finally:
            stop.set()
            thread.join(timeout=30)
        self.assertEqual(failures, [])
        self.assertIsNot(engine.voice, old)
        self.assertEqual(engine.voice.uses_cuda_graph, old.uses_cuda_graph)

    def test_10ms_block_converts_on_100hz_voice(self):
        device = torch.device(f"cuda:{torch.cuda.device_count() - 1}")
        model = find_voice()
        engine = causalvc_engine(model, block_time=0.01, device=device)
        expected = 480 if engine.voice.block_multiple == 480 else 960
        self.assertEqual(engine.block_frame, expected)
        block = engine.block_frame
        t = np.arange(RATE) / RATE
        signal = (0.05 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
        outputs = [
            engine.audio_callback(signal[s : s + block, None].copy(), block, None, None).copy()
            for s in range(0, len(signal) - block + 1, block)
        ]
        out = np.concatenate(outputs)
        self.assertTrue(np.isfinite(out).all())
        self.assertGreater(float(np.abs(out[RATE // 2 :]).max()), 1e-3)


class WarmTest(unittest.TestCase):
    """warm(record=False) leaves the CUDA graph to record(): a voice swapped in while another converts."""

    def voice(self):
        voice = causalvc_backend.CausalVC.__new__(causalvc_backend.CausalVC)
        calls = []
        voice.vc = SimpleNamespace(
            device="cpu",
            process=lambda block: calls.append(("process", block.shape[0])),
            reset=lambda: calls.append(("reset",)),
            prepare=lambda n: calls.append(("prepare", n)),
        )
        return voice, calls

    def test_warm_records_unless_told_not_to(self):
        voice, calls = self.voice()
        voice.warm(1920)
        self.assertEqual(calls[-2:], [("reset",), ("prepare", 1920)])
        voice, calls = self.voice()
        voice.warm(1920, record=False)
        self.assertNotIn(("prepare", 1920), calls)
        voice.record(1920)
        self.assertEqual(calls[-1], ("prepare", 1920))


if __name__ == "__main__":
    unittest.main()
