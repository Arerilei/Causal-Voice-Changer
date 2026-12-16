"""Creak repair (causalvc.fast): the pitch is carried through fry, forgotten in quiet and hiss, and nothing changes while it is off."""

import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from causalvc import fast
from engine.settings import CLEANUP_DEFAULT_KEYS, EngineSettings

SURE, NONE = 0.9, 0.0


def stream(on=True):
    vc = types.SimpleNamespace(cr=None, creak_repair=torch.tensor(1.0 if on else 0.0))
    vc.step = lambda *a: fast.FastStreamingVC._repair_creak(vc, *a)
    return vc


def spectrum(kind, m):
    """[m, F] power: "voice" is dark and loud, "hiss" as loud but bright, "quiet" next to nothing."""
    spec = torch.full((m, fast._OG_NFFT // 2 + 1), 1e-7)
    if kind == "voice":
        spec[:, 13:128] = 1.0
    if kind == "hiss":
        spec[:, 384:1024] = 1.0
    return spec


def salience(share, m):
    """Guesses spread evenly over the bins, adding up to `share` of a clean voice's."""
    return torch.full((m, 360), share * fast.CREAK_SUM_FULL / 360)


def run(vc, parts, block=1):
    """parts: (kind, frames, pitch, voicing, share of the salience). Returns (f0, voicing) over all of them."""
    spec = torch.cat([spectrum(k, n) for k, n, *_ in parts])
    sal = torch.cat([salience(p[4], p[1]) for p in parts])
    f0 = torch.cat([torch.full((p[1],), float(p[2])) for p in parts])
    v = torch.cat([torch.full((p[1],), float(p[3])) for p in parts])
    out = [vc.step(sal[i : i + block], spec[i : i + block], f0[i : i + block], v[i : i + block]) for i in range(0, len(f0), block)]
    return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])


class CreakRepairTest(unittest.TestCase):
    VOICE, GAP = ("voice", 20, 110.0, SURE, 1.0), ("voice", 6, 0.0, NONE, 0.0)

    def test_a_gap_in_dark_loud_sound_keeps_the_pitch(self):
        f0, v = run(stream(), [self.VOICE, self.GAP, self.VOICE])
        self.assertTrue(torch.allclose(f0, torch.full_like(f0, 110.0), atol=0.01))
        self.assertGreater(v[20:26].min().item(), 0.8)

    def room(self, *before):
        """A fan (dark, 20 dB under the voice) with a word in it: the pitch in the 10 frames after the word."""
        vc, fan = stream(), spectrum("voice", 1) * 0.01
        for kind, n in before:
            for _ in range(n):
                vc.step(salience(0, 1), fan if kind == "fan" else fan * 0.0, torch.zeros(1), torch.zeros(1))
        for _ in range(20):
            vc.step(salience(1.0, 1), spectrum("voice", 1) + fan, torch.full((1,), 110.0), torch.full((1,), SURE))
        return torch.cat([vc.step(salience(0, 1), fan, torch.zeros(1), torch.zeros(1))[0] for _ in range(10)])

    def test_steady_noise_after_a_word_gets_no_pitch(self):
        self.assertEqual(self.room(("fan", 50)).max().item(), 0.0)

    def test_digital_silence_does_not_count_as_the_room(self):
        # the engine warms up on zeros, and a muted microphone sends them
        self.assertEqual(self.room(("zeros", 50), ("fan", 5)).max().item(), 0.0)

    def test_a_gate_that_opens_soon_stops_counting_as_the_room(self):
        # a closed gate leaves a hiss far under the fan; two seconds later the fan is the room
        vc, hush = stream(), spectrum("voice", 1) * 1e-5
        for _ in range(50):
            vc.step(salience(0, 1), hush, torch.zeros(1), torch.zeros(1))
        before = vc.cr[4].item()
        for _ in range(200):
            vc.step(salience(0, 1), spectrum("voice", 1) * 0.01, torch.zeros(1), torch.zeros(1))
        self.assertGreater(vc.cr[4].item() - before, 29.0)

    def test_creak_at_the_end_of_a_long_note_is_still_carried(self):
        # ten seconds of a held note, then creak 10 dB under it
        vc = stream()
        for _ in range(20):
            vc.step(salience(0, 1), spectrum("quiet", 1), torch.zeros(1), torch.zeros(1))
        for _ in range(1000):
            vc.step(salience(1.0, 1), spectrum("voice", 1), torch.full((1,), 110.0), torch.full((1,), SURE))
        creak = torch.cat([vc.step(salience(0, 1), spectrum("voice", 1) * 0.1, torch.zeros(1), torch.zeros(1))[0] for _ in range(6)])
        self.assertTrue((creak > 0).all())

    def test_a_stop_closing_stays_unvoiced(self):
        # 80 ms of a p, t or k: 20 dB down at once, dark, the tracker half hearing a voice in it; the vowel after it is untouched
        vc = stream()
        for _ in range(20):
            vc.step(salience(1.0, 1), spectrum("voice", 1), torch.full((1,), 110.0), torch.full((1,), SURE))
        for f in (0.0, 110.0):
            got = [vc.step(salience(1.0, 1), spectrum("voice", 1) * 0.01, torch.full((1,), f), torch.full((1,), 0.1)) for _ in range(4)]
            self.assertLess(max(v.item() for _, v in got), fast.CREAK_SURE)
        f0, v = vc.step(salience(1.0, 1), spectrum("voice", 1), torch.full((1,), 120.0), torch.full((1,), SURE))
        self.assertEqual(round(f0.item()), 120)
        self.assertGreaterEqual(v.item(), SURE - 0.01)

    def test_a_long_gap_is_let_go(self):
        f0, v = run(stream(), [self.VOICE, ("voice", 30, 0.0, NONE, 0.0)])
        self.assertTrue((f0[20 : 20 + fast.CREAK_FRAMES] > 0).all())
        self.assertTrue((f0[20 + fast.CREAK_FRAMES :] == 0).all())
        faded = v[20 : 20 + fast.CREAK_FRAMES]
        self.assertTrue((faded.diff() <= 1e-6).all() and faded[-1] < 0.3)

    def test_quiet_and_hiss_are_never_voiced_and_end_the_word(self):
        for kind in ("quiet", "hiss"):
            f0, v = run(stream(), [self.VOICE, (kind, 4, 0.0, NONE, 0.3), self.GAP])
            self.assertTrue((f0[20:] == 0).all() and (v[20:] == 0).all(), kind)

    def test_a_dip_between_two_pulses_does_not_end_the_word(self):
        dip = ("quiet", fast.CREAK_QUIET - 1, 0.0, NONE, 0.0)
        f0, _ = run(stream(), [self.VOICE, dip, ("voice", 3, 0.0, NONE, 0.0)])
        self.assertTrue((f0[20 : 20 + dip[1]] == 0).all())  # the dip itself stays unvoiced
        self.assertTrue((f0[-3:] > 0).all())

    def test_spread_guesses_count_as_voice_only_where_it_is_dark(self):
        _, dark = run(stream(), [("voice", 5, 90.0, 0.1, 0.5)])
        _, bright = run(stream(), [("hiss", 5, 90.0, 0.1, 0.5)])
        self.assertGreater(dark.min().item(), 0.99)
        self.assertTrue(torch.allclose(bright, torch.full_like(bright, 0.1)))

    def test_off_changes_nothing_and_switching_on_works_mid_word(self):
        vc = stream(on=False)
        f0, v = run(vc, [self.VOICE, self.GAP])
        self.assertTrue((f0[20:] == 0).all() and (v[20:] == 0).all())
        run(vc, [self.VOICE])
        vc.creak_repair.fill_(1.0)
        self.assertTrue((run(vc, [self.GAP])[0] > 0).all())

    def test_block_length_does_not_matter(self):
        parts = [self.VOICE, self.GAP, ("voice", 10, 70.0, 0.2, 0.2), ("hiss", 4, 0.0, NONE, 0.0), ("voice", 20, 140.0, SURE, 1.0)]
        one, four = run(stream(), parts, 1), run(stream(), parts, 4)
        self.assertTrue(torch.equal(one[0], four[0]) and torch.equal(one[1], four[1]))

    def test_the_apps_switch(self):
        self.assertTrue(EngineSettings().creak_repair)
        self.assertIn("creak_repair", CLEANUP_DEFAULT_KEYS)


if __name__ == "__main__":
    unittest.main()
