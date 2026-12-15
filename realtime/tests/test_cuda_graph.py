"""A voice converted through a recorded CUDA graph sounds the same as block by block.

The graph replays one block's kernels with the stream's state updated in place;
the pitch settings live in a tensor the graph reads, so changing them carries
over without recording again. Skipped without CUDA or a CausalVC voice.
"""

import unittest

import numpy as np
import torch

from infer import causalvc_backend
from tests.test_causalvc_backend import find_voice

RATE = 48000


def speech_like(seconds=3.0):
    t = np.arange(int(RATE * seconds)) / RATE
    f0 = 140 + 40 * np.sin(2 * np.pi * 0.7 * t)  # a gliding voice
    phase = 2 * np.pi * np.cumsum(f0) / RATE
    x = sum(np.sin(k * phase) / k for k in range(1, 12)) * (0.6 + 0.4 * np.sin(2 * np.pi * 2.0 * t))
    return torch.from_numpy((0.05 * x).astype(np.float32))


@unittest.skipUnless(torch.cuda.is_available() and find_voice(), "needs CUDA and a CausalVC voice")
class CudaGraphTest(unittest.TestCase):
    def convert(self, graphs, key, change_to=None):
        device = torch.device(f"cuda:{torch.cuda.device_count() - 1}")
        voice = causalvc_backend.CausalVC(key, str(find_voice().model_path), device, cuda_graphs=graphs)
        block = 960 * 2
        voice.warm(block)
        if not graphs:  # the graph runtime starts from four seconds of silence: give this one the same start
            voice.vc.prepare(block)
            for _ in range(13):
                voice.vc.process(torch.zeros(32 * 480, device=device))
            for _ in range(3):
                voice.vc.process(torch.zeros(block, device=device))
        self.assertEqual(voice.uses_cuda_graph, graphs)
        x = speech_like().to(device)
        torch.manual_seed(0)  # the excitation's noise
        out = []
        for i in range(0, x.shape[0] - block + 1, block):
            if change_to is not None and i == x.shape[0] // 2 // block * block:
                voice.change_key(change_to)
            out.append(voice.process(x[i : i + block]))
        return torch.cat(out).cpu()

    def test_graph_output_matches_block_by_block(self):
        a, b = self.convert(True, 0.0), self.convert(False, 0.0)
        self.assertLess(float((a - b).pow(2).mean().sqrt()), 1e-3 * float(b.pow(2).mean().sqrt()))

    def test_pitch_changes_reach_a_recorded_graph(self):
        a, b = self.convert(True, 0.0, change_to=5.0), self.convert(False, 0.0, change_to=5.0)
        self.assertLess(float((a - b).pow(2).mean().sqrt()), 1e-3 * float(b.pow(2).mean().sqrt()))
        same = self.convert(True, 0.0)
        half = a.shape[0] // 2 + RATE // 5
        self.assertGreater(float((a[half:] - same[half:]).abs().max()), 1e-2)  # the change was heard

    def test_the_index_slider_reaches_a_recorded_graph(self):
        """With an index, rate 0 sounds as without one, a set rate matches block by block, and
        moving the slider changes the output without recording again."""
        device = torch.device(f"cuda:{torch.cuda.device_count() - 1}")
        torch.manual_seed(2)
        frames = torch.randn(512, 768)

        def run(graphs, rate, index=True, change_to=None):
            voice = causalvc_backend.CausalVC(0.0, str(find_voice().model_path), device, cuda_graphs=graphs)
            if index:
                voice.vc.set_index(frames)
            voice.change_index_rate(rate)
            voice.warm(1920)
            if not graphs:
                voice.vc.prepare(1920)
                for _ in range(13):
                    voice.vc.process(torch.zeros(32 * 480, device=device))
                for _ in range(3):
                    voice.vc.process(torch.zeros(1920, device=device))
            x = speech_like(2.0).to(device)
            torch.manual_seed(0)
            out = []
            for i in range(0, x.shape[0] - 1919, 1920):
                if change_to is not None and i == x.shape[0] // 2 // 1920 * 1920:
                    voice.change_index_rate(change_to)
                out.append(voice.process(x[i : i + 1920]))
            return torch.cat(out).cpu()

        rms = lambda t: float(t.pow(2).mean().sqrt())  # noqa: E731
        plain = run(True, 0.0, index=False)
        self.assertLess(rms(run(True, 0.0) - plain), 1e-3 * rms(plain))
        graph, eager = run(True, 0.5), run(False, 0.5)
        self.assertLess(rms(graph - eager), 1e-3 * rms(eager))
        self.assertGreater(rms(graph - plain), 1e-2 * rms(plain))
        moved = run(True, 0.0, change_to=0.5)
        half = moved.shape[0] // 2 + RATE // 5
        self.assertGreater(float((moved[half:] - plain[half:]).abs().max()), 1e-2)

    def test_content_look_back_reaches_a_recorded_graph(self):
        """Full look-back sounds as before, a shorter one matches block by block with and without a recorded graph,
        and moving it changes the output without recording again."""
        from engine.settings import CLEANUP_DEFAULT_KEYS, EngineSettings, coerce_setting, look_back_seconds

        self.assertNotIn("content_look_back", CLEANUP_DEFAULT_KEYS)  # not in the apps any more
        self.assertEqual(look_back_seconds(EngineSettings().content_look_back), 0.5)
        self.assertEqual((coerce_setting("content_look_back", 0.0), coerce_setting("content_look_back", 9)), (0.3, 1.8))
        self.assertEqual((look_back_seconds(1.8), look_back_seconds(0.5)), (0.0, 0.5))
        device = torch.device(f"cuda:{torch.cuda.device_count() - 1}")

        def run(graphs, seconds=None, change_to=None):
            extra = {} if seconds is None else {"content_look_back": seconds}
            voice = causalvc_backend.CausalVC(0.0, str(find_voice().model_path), device, cuda_graphs=graphs, **extra)
            voice.warm(1920)
            if not graphs:
                voice.vc.prepare(1920)
                for _ in range(13):
                    voice.vc.process(torch.zeros(32 * 480, device=device))
                for _ in range(3):
                    voice.vc.process(torch.zeros(1920, device=device))
            x = speech_like(4.0).to(device)
            torch.manual_seed(0)
            out = []
            for i in range(0, x.shape[0] - 1919, 1920):
                if change_to is not None and i == x.shape[0] // 2 // 1920 * 1920:
                    voice.change_look_back(change_to)
                out.append(voice.process(x[i : i + 1920]))
            return voice, torch.cat(out).cpu()

        rms = lambda t: float(t.pow(2).mean().sqrt())  # noqa: E731
        voice, full = run(True)
        self.assertEqual(voice.vc.look_back.item(), voice.vc.enc.window)  # unset: nothing masked
        _, short = run(True, 0.3)
        _, eager = run(False, 0.3)
        self.assertLess(rms(short - eager), 1e-3 * rms(eager))
        self.assertGreater(rms(short - full), 1e-3 * rms(full))
        voice, moved = run(True, 0.0, change_to=0.3)
        self.assertIsNotNone(voice.vc.graph)  # still the recorded graph
        half = moved.shape[0] // 2 + RATE // 2
        self.assertGreater(float((moved[half:] - full[half:]).abs().max()), 1e-2)

    def test_vowel_smoothing_reaches_a_recorded_graph(self):
        """Off sounds exactly as before, on matches block by block, and switching it changes the
        output without recording again."""
        from engine.settings import CLEANUP_DEFAULT_KEYS, EngineSettings

        self.assertIn("vowel_smoothing", CLEANUP_DEFAULT_KEYS)
        self.assertTrue(EngineSettings().vowel_smoothing)
        device = torch.device(f"cuda:{torch.cuda.device_count() - 1}")

        def run(graphs, on=None, change_to=None):
            voice = causalvc_backend.CausalVC(0.0, str(find_voice().model_path), device, cuda_graphs=graphs, vowel_smoothing=on)
            voice.warm(1920)
            if not graphs:
                voice.vc.prepare(1920)
                for _ in range(13):
                    voice.vc.process(torch.zeros(32 * 480, device=device))
                for _ in range(3):
                    voice.vc.process(torch.zeros(1920, device=device))
            x = speech_like(2.0).to(device)
            torch.manual_seed(0)
            out = []
            for i in range(0, x.shape[0] - 1919, 1920):
                if change_to is not None and i == x.shape[0] // 2 // 1920 * 1920:
                    voice.change_vowel_smoothing(change_to)
                out.append(voice.process(x[i : i + 1920]))
            return voice, torch.cat(out).cpu()

        rms = lambda t: float(t.pow(2).mean().sqrt())  # noqa: E731
        default_voice, default = run(True)
        _, off = run(True, on=default_voice.default_smoothing)
        self.assertLess(rms(default - off), 1e-3 * rms(off))  # unset: on
        _, plain = run(True, on=False)
        _, graph = run(True, on=True)
        _, eager = run(False, on=True)
        self.assertLess(rms(graph - eager), 1e-3 * rms(eager))
        self.assertGreater(rms(graph - plain), 1e-3 * rms(plain))
        _, moved = run(True, on=False, change_to=True)
        half = moved.shape[0] // 2 + RATE // 5
        self.assertLess(rms(moved[: moved.shape[0] // 2] - plain[: moved.shape[0] // 2]), 1e-3 * rms(plain))
        self.assertGreater(float((moved[half:] - plain[half:]).abs().max()), 1e-3)

    def test_reset_starts_the_stream_again(self):
        device = torch.device(f"cuda:{torch.cuda.device_count() - 1}")
        voice = causalvc_backend.CausalVC(0.0, str(find_voice().model_path), device, cuda_graphs=True)
        voice.warm(1920)
        x = speech_like(1.0).to(device)
        runs = []
        for _ in range(2):
            voice.reset_stream_state()
            torch.manual_seed(0)
            runs.append(torch.cat([voice.process(x[i : i + 1920]) for i in range(0, x.shape[0] - 1919, 1920)]).cpu())
        self.assertLess(float((runs[0] - runs[1]).abs().max()), 1e-4)

    def test_expressive_and_tone_decoder_records_cuda_graph(self):
        import tempfile
        from pathlib import Path
        from causalvc.decoder.model import Decoder
        from causalvc.fast import FastStreamingVC
        from causalvc.voice import load, open_part

        device = torch.device(f"cuda:{torch.cuda.device_count() - 1}")
        spec = load(find_voice().model_path)
        ck = torch.load(open_part(spec["decoder"]), map_location="cpu")
        cfg = {**ck["cfg"], "tone": 2, "expressive": True}
        dec = Decoder(len(ck["speakers"]), **cfg)
        own = dec.state_dict()
        for k, v in ck["generator"].items():
            if k in own and own[k].shape == v.shape:
                own[k].copy_(v)
        dec.load_state_dict(own)
        with torch.no_grad():
            dec.tone.weight.fill_(0.02)
            dec.tone.bias.fill_(0.1)
            dec.f0_proj.weight.fill_(0.02)
            dec.reg_cond.weight.fill_(0.02)
        with tempfile.TemporaryDirectory() as tmp:
            dec_path = str(Path(tmp) / "decoder.pt")
            torch.save({"generator": dec.state_dict(), "cfg": cfg, "speakers": ck["speakers"], "step": 1}, dec_path)
            x = speech_like(1.5).to(device)
            graph_vc = FastStreamingVC(dec_path, spec["pitch"], str(device), spec["encoder"], graphs=True)
            graph_vc.set_voice(spec["speaker"], semitones=4.0)
            graph_vc.prepare(960)
            self.assertIsNotNone(graph_vc.graph)
            eager_vc = FastStreamingVC(dec_path, spec["pitch"], str(device), spec["encoder"], graphs=False)
            eager_vc.set_voice(spec["speaker"], semitones=4.0)
            for _ in range(13):
                eager_vc.process(torch.zeros(32 * 480, device=device))
            for _ in range(3):
                eager_vc.process(torch.zeros(960, device=device))
            torch.manual_seed(0)
            yg = torch.cat([graph_vc.process(x[i : i + 960]) for i in range(0, len(x), 960)]).cpu()
            torch.manual_seed(0)
            ye = torch.cat([eager_vc.process(x[i : i + 960]) for i in range(0, len(x), 960)]).cpu()
            self.assertLess(float((yg - ye).pow(2).mean().sqrt()), 1e-3 * float(ye.pow(2).mean().sqrt()))

    def test_v5_antialiased_snake_decoder_matches_whole_and_records_10ms_cuda_graph(self):
        self.check_v5_stream(aa_filter=1)

    def test_aa_filter_3_decoder_matches_whole_and_records_10ms_cuda_graph(self):
        # Stronger filters, and the pre-upsampler Snakes oversampled: their filter history crosses blocks.
        self.check_v5_stream(aa_filter=3)

    def test_aper_fine_crossfade_decoder_streams_and_records_10ms_cuda_graph(self):
        # dec-s15 config: aa_filter=3 + 5 fine breath bands + causal_aper + crossfade wired into 10 ms CUDA graphs.
        import tempfile
        from pathlib import Path
        from causalvc.decoder.model import Decoder, Source
        from causalvc.fast import FastStreamingVC
        from causalvc.stream import StreamingVC
        from causalvc.voice import load

        device = torch.device(f"cuda:{torch.cuda.device_count() - 1}")
        spec = load(find_voice().model_path)
        cfg = {
            "channels": 128,
            "dim": 96,
            "rates": [12, 10, 2, 2],
            "antialias": True,
            "snake": True,
            "bands": 4,
            "glide": "next",
            "lookahead": 0,
            "mel_cond": False,
            "exc": "bandlimit",
            "smooth_in": "p",
            "content_hz": 100,
            "tone": 2,
            "expressive": True,
            "aa_filter": 3,
            "aper": 5,
            "breath_edges": list(Source.FINE_BREATH_EDGES),
            "causal_aper": True,
            "crossfade": True,
        }
        torch.manual_seed(9)
        dec = Decoder(1, **cfg).eval()
        with torch.no_grad():
            dec.tone.weight.normal_(0.0, 0.02)
            dec.f0_proj.weight.normal_(0.0, 0.02)
            dec.reg_cond.weight.normal_(0.0, 0.02)
            dec.source.depth.fill_(0.7)
            for mod in dec.modules():
                if hasattr(mod, "a") and hasattr(mod, "b"):
                    mod.a.uniform_(-0.3, 0.3)
                    mod.b.uniform_(-0.3, 0.3)

        with tempfile.TemporaryDirectory() as tmp:
            dec_path = str(Path(tmp) / "decoder.pt")
            torch.save({"generator": dec.state_dict(), "cfg": cfg, "speakers": [spec["speaker"]], "step": 1}, dec_path)

            x = speech_like(1.0).to(device)
            graph_vc = FastStreamingVC(dec_path, spec["pitch"], str(device), None, graphs=True)
            graph_vc.set_voice(spec["speaker"], semitones=4.0)
            torch.manual_seed(1)
            graph_vc.prepare(480)
            self.assertIsNotNone(graph_vc.graph)
            self.assertIsNotNone(graph_vc.breath_white)

            ref_vc = FastStreamingVC(dec_path, spec["pitch"], str(device), None, graphs=False)
            ref_vc.set_voice(spec["speaker"], semitones=4.0)
            torch.manual_seed(1)
            for _ in range(13):
                ref_vc.process(torch.zeros(32 * 480, device=device))
            for _ in range(3):
                ref_vc.process(torch.zeros(480, device=device))
            torch.manual_seed(0)
            yg = torch.cat([graph_vc.process(x[i : i + 480]) for i in range(0, len(x), 480)]).cpu()
            torch.manual_seed(0)
            ye = torch.cat([ref_vc.process(x[i : i + 480]) for i in range(0, len(x), 480)]).cpu()
            self.assertLess(float((yg - ye).abs().max().item()), 1e-4)

            # StreamingVC also runs cleanly with aper + crossfade + causal FIR breath at 10 ms blocks.
            slow_vc = StreamingVC(dec_path, spec["pitch"], str(device), None)
            slow_vc.set_voice(spec["speaker"], semitones=4.0)
            ys = torch.cat([slow_vc.process(x[i : i + 480]) for i in range(0, 12 * 480, 480)]).cpu()
            self.assertEqual(ys.shape, (12 * 480,))
            self.assertTrue(torch.isfinite(ys).all())

    def check_v5_stream(self, aa_filter):
        import tempfile
        from pathlib import Path
        from causalvc.decoder.model import Decoder
        from causalvc.fast import FastStreamingVC
        from causalvc.voice import load

        device = torch.device(f"cuda:{torch.cuda.device_count() - 1}")
        spec = load(find_voice().model_path)
        cfg = {
            "channels": 128,
            "dim": 96,
            "rates": [12, 10, 2, 2],
            "antialias": True,
            "snake": True,
            "bands": 4,
            "glide": "next",
            "lookahead": 0,
            "mel_cond": False,
            "exc": "bandlimit",
            "smooth_in": "p",
            "content_hz": 100,
            "tone": 2,
            "expressive": True,
            "aa_filter": aa_filter,
        }
        torch.manual_seed(7)
        dec = Decoder(1, **cfg).eval()
        with torch.no_grad():
            dec.tone.weight.normal_(0.0, 0.02)
            dec.f0_proj.weight.normal_(0.0, 0.02)
            dec.reg_cond.weight.normal_(0.0, 0.02)
            for mod in dec.modules():
                if hasattr(mod, "a") and hasattr(mod, "b"):
                    mod.a.uniform_(-0.3, 0.3)
                    mod.b.uniform_(-0.3, 0.3)

        with tempfile.TemporaryDirectory() as tmp:
            dec_path = str(Path(tmp) / "decoder.pt")
            torch.save({"generator": dec.state_dict(), "cfg": cfg, "speakers": [spec["speaker"]], "step": 1}, dec_path)

            # 1) Whole-sequence Decoder.generate vs block-by-block FastStreamingVC._generate at 10 ms (480 samples).
            eager_vc = FastStreamingVC(dec_path, spec["pitch"], str(device), None, graphs=False)
            eager_vc.set_voice(spec["speaker"], semitones=4.0)
            T = 16
            h = torch.randn(1, cfg["dim"], T, device=device)
            g = eager_vc.dec.speaker(eager_vc.spk)
            f0 = torch.full((1, T), 220.0, device=device)
            v = torch.full((1, T), 0.9, device=device)
            reg = eager_vc.dec.register_vec(f0, v)
            eager_vc.dec.source.noise = 0.0
            exc = eager_vc.dec.source(f0, voicing=v)
            # TF32 convolutions round differently for different lengths (~1e-4); in full float32 the
            # blocks must give exactly the whole sequence, so any lost filter history shows.
            tf32 = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
            torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
            try:
                with torch.no_grad():
                    y_whole = eager_vc.dec.generate(h, g, exc, reg=reg)[0, 0]
                    eager_vc.reset()
                    y_blocks = torch.cat(
                        [
                            eager_vc._generate(h[..., t : t + 2], g, exc[..., t * 480 : (t + 2) * 480], reg=reg[:, t : t + 2])
                            for t in range(0, T, 2)
                        ]
                    )
            finally:
                torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = tf32
            self.assertLess(float((y_whole - y_blocks).abs().max().item()), 1e-6)

            # 2) Full 10 ms (480-sample) CUDA Graph recording and replay parity.
            x = speech_like(1.0).to(device)
            graph_vc = FastStreamingVC(dec_path, spec["pitch"], str(device), None, graphs=True)
            graph_vc.set_voice(spec["speaker"], semitones=4.0)
            torch.manual_seed(1)
            graph_vc.prepare(480)
            self.assertIsNotNone(graph_vc.graph)
            ref_vc = FastStreamingVC(dec_path, spec["pitch"], str(device), None, graphs=False)
            ref_vc.set_voice(spec["speaker"], semitones=4.0)
            torch.manual_seed(1)
            for _ in range(13):
                ref_vc.process(torch.zeros(32 * 480, device=device))
            for _ in range(3):
                ref_vc.process(torch.zeros(480, device=device))
            torch.manual_seed(0)
            yg = torch.cat([graph_vc.process(x[i : i + 480]) for i in range(0, len(x), 480)]).cpu()
            torch.manual_seed(0)
            ye = torch.cat([ref_vc.process(x[i : i + 480]) for i in range(0, len(x), 480)]).cpu()
            self.assertLess(float((yg - ye).abs().max().item()), 1e-4)


    def test_gated_hidden_smoothing_streams_like_the_whole_sequence(self):
        # smooth_in "g": FastStreamingVC._features block by block must equal Decoder.features on the whole sequence
        # (the gate's previous frame carried across blocks), and the 10 ms CUDA graph must replay the eager path.
        import tempfile
        from pathlib import Path
        from causalvc.decoder.model import Decoder
        from causalvc.fast import FastStreamingVC
        from causalvc.voice import load

        device = torch.device(f"cuda:{torch.cuda.device_count() - 1}")
        spec = load(find_voice().model_path)
        cfg = {"channels": 128, "dim": 96, "rates": [12, 10, 2, 2], "bands": 4, "glide": "next", "lookahead": 0,
               "mel_cond": False, "exc": "bandlimit", "smooth_in": "pg", "content_hz": 100}
        torch.manual_seed(11)
        dec = Decoder(1, **cfg).eval()
        with tempfile.TemporaryDirectory() as tmp:
            dec_path = str(Path(tmp) / "decoder.pt")
            torch.save({"generator": dec.state_dict(), "cfg": cfg, "speakers": [spec["speaker"]], "step": 1}, dec_path)
            vc = FastStreamingVC(dec_path, spec["pitch"], str(device), None, graphs=False)
            vc.set_voice(spec["speaker"], semitones=0.0)
            T = 24
            torch.manual_seed(2)
            content = torch.randn(T, 768, device=device)
            f0 = torch.where(torch.rand(T, device=device) > 0.25, torch.full((T,), 210.0, device=device), torch.zeros(T, device=device))
            loud = -30.0 + 3.0 * torch.randn(T, device=device)
            g = vc.dec.speaker(vc.spk)
            tf32 = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
            torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
            try:
                with torch.no_grad():
                    whole, _ = vc.dec.features(content[None], f0[None], loud[None], vc.spk, content_hz=100)
                    vc.reset()
                    blocks = torch.cat([vc._features(content[t : t + 2], f0[t : t + 2], loud[t : t + 2], g) for t in range(0, T, 2)], -1)
            finally:
                torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = tf32
            self.assertLess(float((whole - blocks).abs().max().item()), 1e-5)

            x = speech_like(1.0).to(device)
            graph_vc = FastStreamingVC(dec_path, spec["pitch"], str(device), None, graphs=True)
            graph_vc.set_voice(spec["speaker"], semitones=4.0)
            torch.manual_seed(1)
            graph_vc.prepare(480)
            self.assertIsNotNone(graph_vc.graph)
            ref_vc = FastStreamingVC(dec_path, spec["pitch"], str(device), None, graphs=False)
            ref_vc.set_voice(spec["speaker"], semitones=4.0)
            torch.manual_seed(1)
            for _ in range(13):
                ref_vc.process(torch.zeros(32 * 480, device=device))
            for _ in range(3):
                ref_vc.process(torch.zeros(480, device=device))
            torch.manual_seed(0)
            yg = torch.cat([graph_vc.process(x[i : i + 480]) for i in range(0, len(x), 480)]).cpu()
            torch.manual_seed(0)
            ye = torch.cat([ref_vc.process(x[i : i + 480]) for i in range(0, len(x), 480)]).cpu()
            self.assertLess(float((yg - ye).abs().max().item()), 1e-4)

    def test_pitch_ahead_eliminates_late_stall_and_matches_cuda_graph(self):
        import os
        from unittest import mock
        from causalvc.fast import FastStreamingVC
        from causalvc.stream import StreamingVC
        from causalvc.voice import load

        device = torch.device(f"cuda:{torch.cuda.device_count() - 1}")
        spec = load(find_voice().model_path)
        with mock.patch.dict(os.environ, {"CAUSALVC_PITCH_AHEAD": "0"}):
            legacy = FastStreamingVC(spec["decoder"], spec["pitch"], str(device), spec["encoder"], graphs=False)
        vc = FastStreamingVC(spec["decoder"], spec["pitch"], str(device), spec["encoder"], graphs=True)
        eager = FastStreamingVC(spec["decoder"], spec["pitch"], str(device), spec["encoder"], graphs=False)
        slow = StreamingVC(spec["decoder"], spec["pitch"], str(device), spec["encoder"])
        if not (vc.dec.source.glide == "next" and vc.base_delay - 1 >= vc.pitch.lookahead + 1):
            self.skipTest("voice does not activate pitch_ahead")
        self.assertEqual(vc.pitch_ahead, 1)
        self.assertEqual(vc.late, 0)
        self.assertEqual(vc.delay, legacy.delay - 1)
        self.assertEqual(slow.delay, vc.delay)
        for m in (vc, eager):
            m.set_voice(spec["speaker"], semitones=4.0)
        vc.prepare(480)
        self.assertIsNotNone(vc.graph)
        # Mirror prepare(480)'s 4 s silence prewarm on eager so both start with the same encoder cache.
        eager.prepare(480)
        for _ in range(13):
            eager.process(torch.zeros(32 * 480, device=device))
        for _ in range(3):
            eager.process(torch.zeros(480, device=device))
        x = speech_like(0.5).to(device)
        torch.manual_seed(0)
        out_g = torch.cat([vc.process(x[i : i + 480]) for i in range(0, len(x), 480)]).cpu()
        torch.manual_seed(0)
        out_e = torch.cat([eager.process(x[i : i + 480]) for i in range(0, len(x), 480)]).cpu()
        self.assertTrue(torch.isfinite(out_g).all())
        self.assertGreater(float(out_g.abs().max()), 1e-2)
        rms = lambda t: float(t.pow(2).mean().sqrt())  # noqa: E731
        self.assertLess(rms(out_g - out_e), 1e-3 * rms(out_e))
        # copy_frontend_state must not paste encoder caches when the encoder signature differs.
        other = FastStreamingVC(spec["decoder"], spec["pitch"], str(device), spec["encoder"], graphs=False)
        other.prepare(480)
        other._enc_sig = ("different-encoder", 2, 160, 180)
        other.copy_frontend_state(vc)
        self.assertEqual(other.frames, 0)
        for k, v in other.st.items():
            prefix = k[0] if isinstance(k, tuple) else k
            if isinstance(prefix, str) and prefix.startswith("e."):
                self.assertEqual(float(v.abs().max().item()), 0.0)

    def test_multistream_cuda_graph_matches_single_stream_and_eager(self):
        import os
        from unittest import mock
        from causalvc.fast import FastStreamingVC
        from causalvc.voice import load

        device = torch.device(f"cuda:{torch.cuda.device_count() - 1}")
        spec = load(find_voice().model_path)
        with mock.patch.dict(os.environ, {"CAUSALVC_GRAPH_MULTISTREAM": "1"}):
            v_multi = FastStreamingVC(spec["decoder"], spec["pitch"], str(device), spec["encoder"], graphs=True)
            v_multi.set_voice(spec["speaker"], semitones=4.0)
            v_multi.prepare(480)
        with mock.patch.dict(os.environ, {"CAUSALVC_GRAPH_MULTISTREAM": "0"}):
            v_single = FastStreamingVC(spec["decoder"], spec["pitch"], str(device), spec["encoder"], graphs=True)
            v_single.set_voice(spec["speaker"], semitones=4.0)
            v_single.prepare(480)
        v_eager = FastStreamingVC(spec["decoder"], spec["pitch"], str(device), spec["encoder"], graphs=False)
        v_eager.set_voice(spec["speaker"], semitones=4.0)
        v_eager.prepare(480)
        for _ in range(13):
            v_eager.process(torch.zeros(32 * 480, device=device))
        for _ in range(3):
            v_eager.process(torch.zeros(480, device=device))
        self.assertIsNotNone(v_multi.graph)
        self.assertIsNotNone(v_single.graph)
        if getattr(torch.version, "hip", None) is None:
            self.assertTrue(v_multi.graph_multistream)
        self.assertFalse(v_single.graph_multistream)
        x = speech_like(0.5).to(device)
        torch.manual_seed(0)
        y_multi = torch.cat([v_multi.process(x[i : i + 480]) for i in range(0, len(x), 480)]).cpu()
        torch.manual_seed(0)
        y_single = torch.cat([v_single.process(x[i : i + 480]) for i in range(0, len(x), 480)]).cpu()
        torch.manual_seed(0)
        y_eager = torch.cat([v_eager.process(x[i : i + 480]) for i in range(0, len(x), 480)]).cpu()
        rms = lambda t: float(t.pow(2).mean().sqrt())  # noqa: E731
        self.assertLess(rms(y_multi - y_single), 1e-3 * rms(y_single))
        self.assertLess(rms(y_multi - y_eager), 1e-3 * rms(y_eager))


if __name__ == "__main__":
    unittest.main()
