"""The pause -> word training for the content encoder (ADR 0012) leaves the encoder's normal path alone and builds
the inputs and loss weights it means to: the replaced stretch really is replaced, the word after it learns from the
natural crop, the replaced frames from the same replaced input, and crops without a pause learn everything as before."""

import random
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the causalvc package

from causalvc.encoder import pauses as pz  # noqa: E402
from causalvc.encoder.model import StreamingEncoder  # noqa: E402

SR, FRAME = pz.SR, pz.FRAME


def small_encoder():
    torch.manual_seed(0)
    return StreamingEncoder(dim=32, layers=2, heads=4, ffn=64, hop=160, window=40, lookahead=3).eval()


def crops(n=4, seconds=1.5):
    torch.manual_seed(1)
    wav = 0.1 * torch.randn(n, int(seconds * SR))
    onset = torch.full((n,), 8000)  # 0.5 s, on the frame grid
    pause = torch.full((n,), 3200)  # the pause starts at 0.2 s
    return wav, onset, pause


class EncoderPathTest(unittest.TestCase):
    def test_defaults_are_the_old_forward(self):
        m = small_encoder()
        x = 0.1 * torch.randn(2, 16000)
        with torch.no_grad():
            base = m(x)
            self.assertTrue(torch.equal(base, m(x, window=m.window)))
            self.assertTrue(torch.allclose(base, m(x, start=torch.zeros(2, dtype=torch.long)), atol=1e-6))

    def test_shorter_window_changes_only_later_frames(self):
        m = small_encoder()
        x = 0.1 * torch.randn(1, 16000)
        with torch.no_grad():
            full, short = m(x), m(x, window=10)
        self.assertTrue(torch.allclose(full[:, :11], short[:, :11], atol=1e-5))  # nothing older than 10 frames yet
        self.assertFalse(torch.allclose(full[:, 30:], short[:, 30:], atol=1e-3))

    def test_start_hides_what_came_before(self):
        m = small_encoder()
        x = 0.1 * torch.randn(1, 16000)
        y = x.clone()
        y[:, :1600] = 0.1 * torch.randn(1, 1600)  # different audio in the first 0.1 s
        start = torch.tensor([30])  # attention starts well after it, past the convolutions' reach
        with torch.no_grad():
            a, b = m(x, start=start), m(y, start=start)
        self.assertTrue(torch.allclose(a[:, 40:], b[:, 40:], atol=1e-5))
        self.assertTrue(torch.isfinite(a).all())


class PauseStudentTest(unittest.TestCase):
    def run_variant(self, name):
        wav, onset, pause = crops()
        rn = 0.5 * wav
        rng = random.Random(0)
        rng.choices = lambda pop, weights: [pz.VARIANTS.index(name)]  # noqa: ARG005
        rng.random = lambda: 0.99  # no dark tilt
        return wav, onset, pause, pz.pause_student(wav, rn, onset, pause, rng)

    def test_zeros_after_pause(self):
        wav, onset, pause, (out, start, r0, r1, kind) = self.run_variant("zeros after pause")
        self.assertEqual(int(r0[0]), 3200)
        self.assertEqual(int(r1[0]), 8000 - pz.MARGIN)
        self.assertTrue(torch.equal(out[:, :3200], wav[:, :3200]))  # speech before the pause untouched
        self.assertEqual(float(out[:, 3200 + pz.FADE : 8000 - pz.MARGIN - pz.FADE].abs().max()), 0.0)
        self.assertTrue(torch.equal(out[:, 8000 - pz.MARGIN :], wav[:, 8000 - pz.MARGIN :]))  # the word itself
        self.assertEqual(int(start.max()), 0)

    def test_rnnoise_cleans_the_whole_crop(self):
        wav, onset, pause, (out, start, r0, r1, kind) = self.run_variant("rnnoise")
        self.assertTrue(torch.allclose(out, 0.5 * wav))
        self.assertEqual((int(r0[0]), int(r1[0])), (3200, 8000 - pz.MARGIN))

    def test_empty_history_masks_instead(self):
        wav, onset, pause, (out, start, r0, r1, kind) = self.run_variant("empty history")
        s = int(start[0]) * FRAME
        self.assertLessEqual(s, 8000 - pz.MARGIN)
        self.assertEqual(float(out[:, :s].abs().max()), 0.0)

    def test_weights(self):
        wav, onset, pause, (out, start, r0, r1, kind) = self.run_variant("zeros after pause")
        kind[1] = -1  # an ordinary crop
        w_nat, w_self, w_word = pz.pause_weights(150, onset, r0, r1, kind, "cpu")
        f_on = 8000 // FRAME
        self.assertTrue(torch.equal(w_nat[1], torch.ones(150)))
        self.assertEqual(float(w_self[1].sum()), 0.0)
        self.assertEqual(float(w_nat[0, f_on]), 3.0)  # the word's first 150 ms weigh more
        self.assertEqual(float(w_nat[0, f_on + pz.FIRST]), 1.0)
        self.assertEqual(float(w_nat[0, 3200 // FRAME : f_on].sum()), 0.0)  # replaced frames: not the natural target
        self.assertTrue(bool((w_self[0, 3200 // FRAME : (8000 - pz.MARGIN) // FRAME] == 1).all()))
        self.assertEqual(float(w_word[0].sum()), pz.FIRST)


if __name__ == "__main__":
    unittest.main()
