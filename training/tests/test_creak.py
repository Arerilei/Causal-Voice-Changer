"""causalvc.creak: the pitch of creak the teacher lost is filled in from its sides, and nothing else is."""

import math
import unittest

import torch

from causalvc.creak import holes, lost_creak

SR, HOP = 16000, 160


def word(gap="creak", frames=60, at=(25, 35), hz=110.0):
    """A dark 110 Hz vowel with ten frames in its middle where the pitch is lost: (wav [1, N], f0 [1, T])."""
    t = torch.arange(frames * HOP) / SR
    vowel = sum(0.6**k * torch.sin(2 * math.pi * hz * (k + 1) * t) for k in range(8)) * 0.1
    a, b = at[0] * HOP, at[1] * HOP
    torch.manual_seed(0)
    if gap == "creak":  # as dark, half as loud, no regular pitch
        vowel[a:b] = 0.5 * vowel[a:b].flip(0)
    elif gap == "hiss":  # an "s": as loud, bright
        vowel[a:b] = torch.diff(torch.randn(b - a + 1)) * 0.07
    else:
        vowel[a:b] = 0.0
    f0 = torch.full((1, frames), hz)
    f0[0, at[0] : at[1]] = 0.0
    return vowel[None], f0


class LostCreakTest(unittest.TestCase):
    def test_a_dark_gap_inside_a_word_gets_the_pitch_of_its_sides(self):
        wav, f0 = word()
        f0[0, 35:] = 120.0
        got = lost_creak(wav, f0)[0]
        inside = got[27:33]
        self.assertTrue((inside > 109.0).all() and (inside < 121.0).all(), inside)
        self.assertTrue((inside.diff() > 0).all())

    def test_frames_that_have_a_pitch_are_left_alone(self):
        wav, f0 = word()
        self.assertEqual(lost_creak(wav, f0)[0][f0[0] > 0].abs().max().item(), 0.0)

    def test_hiss_and_silence_stay_unvoiced(self):
        for gap in ("hiss", "silence"):
            got = lost_creak(*word(gap))[0]
            self.assertEqual(got[27:33].abs().max().item(), 0.0, gap)

    def test_a_long_gap_is_not_creak(self):
        got = lost_creak(*word(frames=100, at=(30, 70)))[0]
        self.assertEqual(got[45:55].abs().max().item(), 0.0)


class HolesTest(unittest.TestCase):
    def test_holes_are_marked_where_the_sound_was_taken_out(self):
        wav, _ = word("creak", frames=200, at=(90, 100))
        out, mask = holes(wav.repeat(8, 1), 1.0)
        self.assertTrue(mask.any())
        mask = mask[:, : out.shape[1] // HOP]
        quiet = out.reshape(8, -1, HOP).abs().amax(-1)
        self.assertLess(quiet[mask].mean().item(), 0.5 * quiet[~mask].mean().item())


if __name__ == "__main__":
    unittest.main()
