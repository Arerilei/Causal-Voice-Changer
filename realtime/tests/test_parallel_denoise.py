"""Tests for denoisers running inside the voice's lookahead: RNNoise adds 0 ms, Hushwire what doesn't fit (11 ms)."""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from engine import core
from tests.test_causalvc_backend import find_voice
from tests.test_cuda_graph import speech_like
from tests.test_engine_pipeline import RATE, passthrough_engine
from tools import hushwire
from tools.noise_gate import NoiseGate


HUSHWIRE_DELAY = hushwire.MODEL_DELAY_FRAMES / RATE
HUSHWIRE_ADDED = (hushwire.MODEL_DELAY_FRAMES - 960) / RATE


class FakeDenoiser:
    """An exact delay line with a denoiser's timing (RNNoise's 960 samples unless told), without its library or model."""

    def __init__(self, delay=960):
        self.buf = np.zeros(delay, dtype=np.float32)
        self.voice_probabilities = np.zeros(0, dtype=np.float32)

    def process(self, block):
        x = np.asarray(block, dtype=np.float32)
        cat = np.concatenate([self.buf, x])
        self.buf = cat[-self.buf.shape[0] :].copy()
        out = cat[: x.shape[0]]
        self.voice_probabilities = np.ones(max(1, x.shape[0] // 480), dtype=np.float32)
        return out


class ParallelDenoiseEngineTest(unittest.TestCase):
    def _vc_engine(self, block_time=0.01, clean_shift=2, delay_seconds=0.03):
        engine = passthrough_engine(block_time=block_time)
        engine.function = "vc"
        engine.running = True
        calls = []

        def fake_process(block, clean=None, gate=None):
            calls.append((block.clone(), None if clean is None else clean.clone(), None if gate is None else gate.clone()))
            return block.clone()

        engine.voice = SimpleNamespace(
            reset_stream_state=lambda: None,
            warm=lambda frames, record=True: None,
            record=lambda frames: None,
            delay_seconds=delay_seconds,
            parallel_clean_shift=clean_shift,
            process=fake_process,
        )
        engine.delay_time = delay_seconds
        engine.build_denoiser = lambda method: (
            (FakeDenoiser(), core.RNNOISE_DELAY_SECONDS)
            if method == "rnnoise"
            else (FakeDenoiser(hushwire.MODEL_DELAY_FRAMES), HUSHWIRE_DELAY)
        )
        return engine, calls

    def test_rnnoise_reports_zero_added_delay_in_parallel_and_falls_back_when_unsupported(self):
        engine, calls = self._vc_engine(clean_shift=2, delay_seconds=0.03)
        engine.settings.input_denoise = True
        engine.settings.input_denoise_method = "rnnoise"
        engine.refresh_denoiser()
        self.assertTrue(engine.parallel_denoise_active)
        self.assertAlmostEqual(engine.delay_time, 0.03, places=6)

        # Process 3 blocks of 400 Hz tone: raw arrives on block 0 (post-HPF), clean arrives 2 blocks (960 samples) later.
        t = np.arange(engine.block_frame * 3, dtype=np.float32) / RATE
        sig = (0.1 * np.sin(2 * np.pi * 400.0 * t)).astype(np.float32)
        for bi in range(3):
            chunk = sig[bi * engine.block_frame : (bi + 1) * engine.block_frame, None].copy()
            engine.audio_callback(chunk, engine.block_frame, None, None)
        self.assertEqual(len(calls), 3)
        raw0, clean0, gate0 = calls[0]
        raw2, clean2, gate2 = calls[2]
        self.assertIsNotNone(clean0)
        self.assertIsNotNone(gate0)
        self.assertEqual(gate0.shape[0], engine.block_frame // 480)
        self.assertGreater(float(raw0.abs().max().item()), 0.05)  # raw carries live audio immediately
        self.assertLess(float(clean0.abs().max().item()), 1e-6)  # 2-frame delayed fake RNNoise starts silent
        self.assertTrue(torch.allclose(clean2, raw0, atol=1e-5))  # block 0's audio arrives on clean path at block 2

        # Switching to Hushwire adds only the part of its delay that is longer than the lookahead's.
        engine.settings.input_denoise_method = "hushwire"
        engine.refresh_denoiser()
        self.assertTrue(engine.parallel_denoise_active)
        self.assertAlmostEqual(engine.delay_time, 0.03 + HUSHWIRE_ADDED, places=6)

        # Turning denoiser off returns delay_time cleanly to base voice delay.
        engine.settings.input_denoise = False
        engine.refresh_denoiser()
        self.assertFalse(engine.parallel_denoise_active)
        self.assertAlmostEqual(engine.delay_time, 0.03, places=6)

    def test_hushwire_hears_the_raw_mic_exactly_two_frames_ahead_of_the_cleaned_one(self):
        noise = (np.random.default_rng(0).standard_normal(RATE) * 0.05).astype(np.float32)
        for block_time in (0.01, 0.02, 0.04):
            with self.subTest(block_time=block_time):
                engine, calls = self._vc_engine(block_time=block_time)
                engine.settings.input_denoise = True
                engine.settings.input_denoise_method = "hushwire"
                engine.refresh_denoiser()
                n = engine.block_frame
                for start in range(0, 24 * 480, n):
                    engine.audio_callback(noise[start : start + n, None].copy(), n, None, None)
                raw = torch.cat([c[0] for c in calls]).numpy()
                clean = torch.cat([c[1] for c in calls]).numpy()
                hold = hushwire.MODEL_DELAY_FRAMES - 960
                self.assertEqual(float(np.abs(raw[:hold]).max()), 0.0)
                self.assertGreater(float(np.abs(raw[hold : hold + 480]).max()), 0.01)
                np.testing.assert_allclose(clean[960:], raw[:-960], atol=1e-6)

    def test_turning_hushwire_on_mid_stream_leaves_no_gap_in_the_raw_mic(self):
        engine, calls = self._vc_engine(block_time=0.01)
        n = engine.block_frame
        noise = (np.random.default_rng(1).standard_normal(12 * n) * 0.05).astype(np.float32)
        for bi in range(12):
            if bi == 6:
                engine.settings.input_denoise = True
                engine.settings.input_denoise_method = "hushwire"
                engine.refresh_denoiser()
            engine.audio_callback(noise[bi * n : (bi + 1) * n, None].copy(), n, None, None)
        heard = torch.cat([c[0] for c in calls[:6]]).numpy()  # undelayed until then
        held = torch.cat([c[0] for c in calls[6:]]).numpy()
        hold = hushwire.MODEL_DELAY_FRAMES - 960
        np.testing.assert_allclose(held[:hold], heard[-hold:], atol=1e-6)
        self.assertGreater(float(np.abs(held[:hold]).max()), 0.01)

    def test_auto_fallback_when_voice_has_insufficient_lookahead_or_env_disabled(self):
        engine, _ = self._vc_engine(clean_shift=0, delay_seconds=0.02)
        engine.settings.input_denoise = True
        engine.settings.input_denoise_method = "rnnoise"
        engine.refresh_denoiser()
        self.assertFalse(engine.parallel_denoise_active)
        self.assertAlmostEqual(engine.delay_time, 0.02 + 0.02, places=6)

        with mock.patch.dict(os.environ, {"CAUSALVC_PARALLEL_DENOISE": "0"}):
            engine2, _ = self._vc_engine(clean_shift=2, delay_seconds=0.03)
            engine2.settings.input_denoise = True
            engine2.settings.input_denoise_method = "rnnoise"
            engine2.refresh_denoiser()
            self.assertFalse(engine2.parallel_denoise_active)
            self.assertAlmostEqual(engine2.delay_time, 0.03 + 0.02, places=6)
            engine2.settings.input_denoise_method = "hushwire"
            engine2.refresh_denoiser()
            self.assertFalse(engine2.parallel_denoise_active)
            self.assertAlmostEqual(engine2.delay_time, 0.03 + HUSHWIRE_DELAY, places=6)

        # Passthrough has no lookahead to hide a delay in.
        engine3, _ = self._vc_engine(clean_shift=2, delay_seconds=0.03)
        engine3.function = "im"
        engine3.settings.input_denoise = True
        engine3.settings.input_denoise_method = "hushwire"
        engine3.refresh_denoiser()
        self.assertFalse(engine3.parallel_denoise_active)
        self.assertAlmostEqual(engine3.delay_time, 0.03 + HUSHWIRE_DELAY, places=6)

    def test_swap_voice_keeps_hushwires_delay_in_step(self):
        engine, _ = self._vc_engine(clean_shift=2, delay_seconds=0.03)
        engine.settings.input_denoise = True
        engine.settings.input_denoise_method = "hushwire"
        engine.refresh_denoiser()
        for shift, delay, expected in ((0, 0.02, 0.02 + HUSHWIRE_DELAY), (2, 0.03, 0.03 + HUSHWIRE_ADDED)):
            voice = SimpleNamespace(block_multiple=480, warm=lambda frames, record=True: None, record=lambda frames: None,
                                    delay_seconds=delay, parallel_clean_shift=shift,
                                    process=lambda block, clean=None, gate=None: block.clone())
            engine.build_voice = lambda model: voice
            self.assertTrue(engine.swap_voice(SimpleNamespace(name="V", model_path=SimpleNamespace(name="V.cvc"))))
            self.assertEqual(engine.parallel_denoise_active, shift == 2)
            self.assertEqual(engine.raw_hold, 539 if shift == 2 else 0)
            self.assertAlmostEqual(engine.delay_time, expected, places=6)

    def test_swap_voice_updates_parallel_flag_and_delay_atomically(self):
        engine, _ = self._vc_engine(clean_shift=2, delay_seconds=0.03)
        engine.settings.input_denoise = True
        engine.settings.input_denoise_method = "rnnoise"
        engine.refresh_denoiser()
        self.assertTrue(engine.parallel_denoise_active)
        self.assertAlmostEqual(engine.delay_time, 0.03, places=6)

        # Swap to a 20 ms voice with no lookahead room for parallel RNNoise (clean_shift=0):
        # delay moves from 30 ms (parallel) to 20 + 20 = 40 ms (serial) and flag turns off.
        new_voice = SimpleNamespace(
            block_multiple=480,
            warm=lambda frames, record=True: None,
            record=lambda frames: None,
            delay_seconds=0.02,
            parallel_clean_shift=0,
            process=lambda block, clean=None, gate=None: block.clone(),
        )
        engine.build_voice = lambda model: new_voice
        ok = engine.swap_voice(SimpleNamespace(name="Fast20ms", model_path=SimpleNamespace(name="Fast20ms.cvc")))
        self.assertTrue(ok)
        self.assertFalse(engine.parallel_denoise_active)
        self.assertAlmostEqual(engine.delay_time, 0.04, places=6)

        # Swap back to a 30 ms voice with clean_shift=2: parallel reactivates, delay drops back to 30 ms.
        back_voice = SimpleNamespace(
            block_multiple=480,
            warm=lambda frames, record=True: None,
            record=lambda frames: None,
            delay_seconds=0.03,
            parallel_clean_shift=2,
            process=lambda block, clean=None, gate=None: block.clone(),
        )
        engine.build_voice = lambda model: back_voice
        ok2 = engine.swap_voice(SimpleNamespace(name="Std30ms", model_path=SimpleNamespace(name="Std30ms.cvc")))
        self.assertTrue(ok2)
        self.assertTrue(engine.parallel_denoise_active)
        self.assertAlmostEqual(engine.delay_time, 0.03, places=6)

    def test_refresh_denoiser_builds_outside_denoise_lock(self):
        import threading

        engine, _ = self._vc_engine(clean_shift=2, delay_seconds=0.03)
        entered = threading.Event()
        release = threading.Event()

        def slow_build(method):
            entered.set()
            release.wait(2.0)
            return FakeDenoiser(hushwire.MODEL_DELAY_FRAMES), HUSHWIRE_DELAY

        engine.build_denoiser = slow_build
        engine.settings.input_denoise = True
        engine.settings.input_denoise_method = "hushwire"
        t = threading.Thread(target=engine.refresh_denoiser)
        t.start()
        try:
            self.assertTrue(entered.wait(1.0))
            # While build_denoiser is running (e.g. Hushwire WASM compile), audio ingest must not block.
            done = threading.Event()

            def run_ingest():
                engine.ingest_block(np.zeros(engine.block_frame, dtype=np.float32))
                done.set()

            audio = threading.Thread(target=run_ingest)
            audio.start()
            self.assertTrue(done.wait(0.5), "ingest_block blocked while build_denoiser was running")
            audio.join(timeout=1.0)
        finally:
            release.set()
            t.join(timeout=2.0)
        self.assertIsNotNone(engine.active_denoiser)
        self.assertEqual(engine.active_denoise_method, "hushwire")
        self.assertAlmostEqual(engine.delay_time, 0.03 + HUSHWIRE_ADDED, places=6)

    def test_noise_gate_exposes_per_frame_gains(self):
        gate = NoiseGate(RATE)
        quiet = np.full(960, 1e-4, dtype=np.float32)  # -80 dBFS
        loud = (0.2 * np.sin(2 * np.pi * 300 * np.arange(960) / RATE)).astype(np.float32)
        gate.process(quiet, -30.0)
        self.assertEqual(gate.last_frame_gains.shape, (2,))
        self.assertTrue(np.all(gate.last_frame_gains < 0.01))
        for _ in range(5):
            gate.process(loud, -30.0)
        self.assertTrue(np.all(gate.last_frame_gains > 0.95))
        gate.process(quiet, -60.0)  # gate off
        self.assertTrue(np.all(gate.last_frame_gains == 1.0))


@unittest.skipUnless(torch.cuda.is_available() and find_voice(), "needs CUDA and a CausalVC voice")
class ParallelDenoiseCudaGraphTest(unittest.TestCase):
    def test_parallel_clean_matches_eager_and_toggles_without_recapture_and_gates_talker(self):
        from causalvc.fast import FastStreamingVC
        from causalvc.voice import load

        device = torch.device(f"cuda:{torch.cuda.device_count() - 1}")
        spec = load(find_voice().model_path)
        vg = FastStreamingVC(spec["decoder"], spec["pitch"], str(device), spec["encoder"], graphs=True)
        ve = FastStreamingVC(spec["decoder"], spec["pitch"], str(device), spec["encoder"], graphs=False)
        if vg.clean_shift == 0:
            self.skipTest("voice base_delay < 3 does not use parallel clean shift")
        for v in (vg, ve):
            v.set_voice(spec["speaker"], semitones=4.0)
        block = 480
        vg.prepare(block)
        ve.prepare(block)
        for _ in range(13):
            ve.process(torch.zeros(32 * 480, device=device))
        for _ in range(3):
            ve.process(torch.zeros(block, device=device))
        initial_graph = vg.graph
        self.assertIsNotNone(initial_graph)

        x = speech_like(0.6).to(device)
        delay_s = vg.clean_shift * 480
        clean_full = torch.cat([torch.zeros(delay_s, device=device), x[:-delay_s]])

        # Mid-stream toggle: first third denoiser OFF, second third parallel ON (gate=1), last third gate=0 (closed).
        n_blocks = x.shape[0] // block
        t1, t2 = n_blocks // 3, 2 * n_blocks // 3
        torch.manual_seed(0)
        outs_g = []
        for bi in range(n_blocks):
            sl = slice(bi * block, (bi + 1) * block)
            if bi < t1:
                outs_g.append(vg.process(x[sl]))
            elif bi < t2:
                outs_g.append(vg.process(x[sl], clean=clean_full[sl], gate=torch.ones(1, device=device)))
            else:
                outs_g.append(vg.process(x[sl], clean=torch.zeros(block, device=device), gate=torch.zeros(1, device=device)))
        self.assertIs(vg.graph, initial_graph)  # zero graph recapture across toggles

        torch.manual_seed(0)
        outs_e = []
        for bi in range(n_blocks):
            sl = slice(bi * block, (bi + 1) * block)
            if bi < t1:
                outs_e.append(ve.process(x[sl]))
            elif bi < t2:
                outs_e.append(ve.process(x[sl], clean=clean_full[sl], gate=torch.ones(1, device=device)))
            else:
                outs_e.append(ve.process(x[sl], clean=torch.zeros(block, device=device), gate=torch.zeros(1, device=device)))

        yg, ye = torch.cat(outs_g).cpu(), torch.cat(outs_e).cpu()
        rms = lambda z: float(z.pow(2).mean().sqrt())  # noqa: E731
        self.assertLess(rms(yg - ye), 1e-3 * rms(ye))

        # After gate closes, background-talker leakage must be silent once pipeline frames drain.
        skip = vg.base_delay - vg.clean_shift + vg.late + 2
        tail_closed = yg[(t2 + skip) * block :]
        self.assertLess(float(tail_closed.abs().max().item()), 1e-5)

    def test_parallel_delayed_clean_aligns_with_single_path_output(self):
        """Feeding clean = raw delayed by clean_shift frames (gate open) must match single-path output,
        catching any 1-frame alignment error between the raw and clean buffers."""
        from causalvc.fast import FastStreamingVC
        from causalvc.voice import load

        device = torch.device(f"cuda:{torch.cuda.device_count() - 1}")
        spec = load(find_voice().model_path)
        v_raw = FastStreamingVC(spec["decoder"], spec["pitch"], str(device), spec["encoder"], graphs=True)
        v_par = FastStreamingVC(spec["decoder"], spec["pitch"], str(device), spec["encoder"], graphs=True)
        if v_par.clean_shift == 0:
            self.skipTest("voice base_delay < 3 does not use parallel clean shift")
        for v in (v_raw, v_par):
            v.set_voice(spec["speaker"], semitones=4.0)
            v.prepare(480)
        x = speech_like(0.8).to(device)
        delay_s = v_par.clean_shift * 480
        clean = torch.cat([torch.zeros(delay_s, device=device), x[:-delay_s]])
        ones = torch.ones(1, device=device)
        torch.manual_seed(0)
        y_raw = torch.cat([v_raw.process(x[i : i + 480]) for i in range(0, len(x), 480)]).cpu()
        torch.manual_seed(0)
        y_par = torch.cat([v_par.process(x[i : i + 480], clean=clean[i : i + 480], gate=ones) for i in range(0, len(x), 480)]).cpu()
        # After initial startup (skip 0.2 s), steady voiced audio must align closely with zero frame shift.
        a, b = y_raw[9600:], y_par[9600:]
        rms = lambda z: float(z.pow(2).mean().sqrt())  # noqa: E731
        self.assertLess(rms(a - b), 0.05 * rms(a))


if __name__ == "__main__":
    unittest.main()
