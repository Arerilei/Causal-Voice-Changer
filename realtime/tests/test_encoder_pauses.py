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

    def test_start_is_a_fresh_stream(self):
        """From `start` on, the output is the encoder run on the audio from there (as a reset stream hears it)."""
        m = small_encoder()
        s = 30
        x = 0.1 * torch.randn(2, 16000)
        x[:, : s * FRAME] = 0  # what pause_student does before an empty history
        with torch.no_grad():
            masked = m(x, start=torch.tensor([s, s]))
            fresh = m(x[:, s * FRAME :])
        self.assertTrue(torch.isfinite(masked).all())
        self.assertTrue(torch.allclose(masked[:, s:], fresh, atol=1e-4), float((masked[:, s:] - fresh).abs().max()))

    def test_start_per_crop(self):
        m = small_encoder()
        x = 0.1 * torch.randn(2, 16000)
        x[0, : 20 * FRAME] = 0
        with torch.no_grad():
            both = m(x, start=torch.tensor([20, 0]))
            self.assertTrue(torch.allclose(both[1], m(x[1:])[0], atol=1e-5))  # start 0: the ordinary forward
            self.assertTrue(torch.allclose(both[0, 20:], m(x[:1, 20 * FRAME :])[0], atol=1e-4))


class PauseStudentTest(unittest.TestCase):
    def run_variant(self, name, dark=False):
        wav, onset, pause = crops()
        rn = 0.5 * wav
        rng = random.Random(0)
        rng.choices = lambda pop, weights: [pz.VARIANTS.index(name)]  # noqa: ARG005
        rng.random = lambda: 0.0 if dark else 0.99  # the dark-microphone coin
        return wav, onset, pause, pz.pause_student(wav, rn, onset, pause, rng)

    def test_dark_microphone_leaves_replaced_pauses_silent(self):
        for name in ("zeros after pause", "zeros, whole history"):
            wav, onset, pause, (out, start, r0, r1, kind) = self.run_variant(name, dark=True)
            a = 0 if name == "zeros, whole history" else 3200 + pz.FADE
            self.assertEqual(float(out[:, a : 8000 - pz.MARGIN - pz.FADE].abs().max()), 0.0, name)
            self.assertFalse(torch.allclose(out[:, 8000:], wav[:, 8000:]))  # the word itself is tilted
        wav, onset, pause, (out, start, r0, r1, kind) = self.run_variant("empty history", dark=True)
        s = int(start[0]) * FRAME
        self.assertEqual(float(out[:, :s].abs().max()), 0.0)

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
        ahead = 3
        w_nat, w_self, w_word = pz.pause_weights(150, onset, r0, r1, kind, "cpu", ahead=ahead)
        word = 8000 // FRAME + ahead  # the first step that reads the word's first frame
        self.assertTrue(torch.equal(w_nat[1], torch.ones(150)))
        self.assertEqual(float(w_self[1].sum()), 0.0)
        self.assertEqual(float(w_nat[0, word - 1]), 0.0)  # still the pause's last frames: not the natural target
        self.assertEqual(float(w_nat[0, word]), 3.0)  # the word's first 150 ms weigh more
        self.assertEqual(float(w_nat[0, word + pz.FIRST]), 1.0)
        self.assertEqual(float(w_nat[0, 3200 // FRAME : word].sum()), 0.0)
        self.assertTrue(bool((w_nat[0, : 3200 // FRAME] == 1).all()))  # heard only the audio before the pause
        replaced = w_self[0].nonzero()[:, 0]
        self.assertEqual(int(replaced[0]), 3200 // FRAME)  # from the first step that hears the replaced stretch
        self.assertEqual(int(replaced[-1]), (8000 - pz.MARGIN) // FRAME + ahead - 1)  # to the one that reads its end
        self.assertTrue(bool((w_nat[0] * w_self[0] == 0).all()))
        self.assertEqual(float(w_word[0].sum()), pz.FIRST)


if __name__ == "__main__":
    unittest.main()
