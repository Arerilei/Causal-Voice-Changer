"""The octave guard: on a sudden fall of the tracker's strongest pitch, the stream stays on a pitch near the last one
when that is still strongly present (a moment of period doubling), and follows the fall when it is not."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the causalvc package

from causalvc.fast import (  # noqa: E402
    GUARD_MAX,
    _OG_DF,
    _OG_NFFT,
    FastStreamingVC,
    _subharm_spectra,
)

BINS = 360
HIGH, LOW = 200, 140  # 60 bins of 20 cents: an octave apart


def tracker():
    cents = 20 * torch.arange(BINS, dtype=torch.float32) + 1997.3794084376191
    return SimpleNamespace(thr=0.03, cents=F.pad(cents, (4, 4)))


def salience(frames):
    """frames: [{bin: salience}] -> [1, m, BINS], each peak spread over its neighbours."""
    sal = torch.zeros(1, len(frames), BINS)
    for t, peaks in enumerate(frames):
        for b, s in peaks.items():
            for d, w in ((-1, 0.5), (0, 1.0), (1, 0.5)):
                sal[0, t, b + d] = s * w
    return sal


def hz(b):
    return 10.0 * 2.0 ** ((20 * b + 1997.3794084376191) / 1200.0)


def synth_spec(frame_specs):
    """frame_specs: [(f_hz, {harmonic_k: db_rel})] -> power spectrum [m, _OG_NFFT//2+1]."""
    spec = torch.full((len(frame_specs), _OG_NFFT // 2 + 1), 1e-10)
    for t, (f_hz, h_dbs) in enumerate(frame_specs):
        for k, db in h_dbs.items():
            b = int(round(k * f_hz / _OG_DF))
            if 0 <= b < spec.shape[1]:
                spec[t, b] = 10.0 ** (db / 10.0)
    return spec


def guard(frames, state=None, spec=None):
    vc = SimpleNamespace(og=state, _bin_cents=FastStreamingVC._bin_cents)
    f0, v = FastStreamingVC._octave_guard(vc, tracker(), salience(frames), spec)
    return f0[0], v[0], vc.og


class OctaveGuardTest(unittest.TestCase):
    def test_stays_on_the_pitch_while_it_is_still_strong(self):
        f0, _, _ = guard([{HIGH: 0.8}, {LOW: 0.7, HIGH: 0.4}, {LOW: 0.7, HIGH: 0.3}])
        for f in f0:
            self.assertAlmostEqual(float(f), hz(HIGH), delta=hz(HIGH) * 0.01)

    def test_follows_a_fall_when_the_old_pitch_is_gone(self):
        f0, _, _ = guard([{HIGH: 0.8}, {LOW: 0.7, HIGH: 0.1}])
        self.assertAlmostEqual(float(f0[1]), hz(LOW), delta=hz(LOW) * 0.01)

    def test_small_falls_are_left_alone(self):
        f0, _, _ = guard([{HIGH: 0.8}, {HIGH - 30: 0.7, HIGH: 0.6}])  # 6 semitones
        self.assertAlmostEqual(float(f0[1]), hz(HIGH - 30), delta=hz(HIGH) * 0.01)

    def test_voicing_comes_from_the_strongest_peak(self):
        _, v, _ = guard([{HIGH: 0.8}, {LOW: 0.7, HIGH: 0.4}])
        _, v_plain, _ = guard([{HIGH: 0.8}, {LOW: 0.7}])
        self.assertTrue(torch.equal(v, v_plain))

    def test_lets_go_after_its_longest_hold_and_stays_down(self):
        f0, _, _ = guard([{HIGH: 0.8}] + [{LOW: 0.7, HIGH: 0.4}] * (GUARD_MAX + 3))
        held = f0[1 : GUARD_MAX + 1]
        self.assertTrue(torch.allclose(held, torch.full_like(held, hz(HIGH)), rtol=0.01))
        after = f0[GUARD_MAX + 1 :]
        self.assertTrue(torch.allclose(after, torch.full_like(after, hz(LOW)), rtol=0.01))

    def test_carries_across_blocks_and_starts_fresh_after_a_pause(self):
        _, _, state = guard([{HIGH: 0.8}])
        f0, _, state = guard([{LOW: 0.7, HIGH: 0.4}], state)
        self.assertAlmostEqual(float(f0[0]), hz(HIGH), delta=hz(HIGH) * 0.01)
        _, _, state = guard([{}], state)  # unvoiced
        f0, _, _ = guard([{LOW: 0.7, HIGH: 0.4}], state)
        self.assertAlmostEqual(float(f0[0]), hz(LOW), delta=hz(LOW) * 0.01)

    def test_spectral_subharmonic_lifts_even_when_high_salience_is_gone(self):
        # Tracker drops an octave (HIGH -> LOW) and puts zero salience on HIGH, but the spectrum has
        # period-doubling (odd multiples 1f and 3f depressed below even 2f and 4f), including when an F1
        # formant sits on 5f (d5 > 0).
        f_hi, f_lo = hz(HIGH), hz(LOW)
        f_lo_glide = hz(LOW - 2)
        subharm = {1: -12.0, 2: 0.0, 3: -13.0, 4: -10.0, 5: -20.0, 6: -20.0}
        subharm_f1_on_h5 = {1: -13.0, 2: 0.0, 3: -9.6, 4: -10.0, 5: -10.0, 6: -13.0}  # d1=-13, d3=-4.6, d5=+1.5
        spec = synth_spec([(f_hi, {1: 0.0, 2: -4.0}), (f_lo, subharm_f1_on_h5), (f_lo_glide, subharm)])
        f0, _, _ = guard([{HIGH: 0.8}, {LOW: 0.7}, {LOW - 2: 0.7}], spec=spec)
        self.assertAlmostEqual(float(f0[1]), 2.0 * f_lo, delta=f_hi * 0.01)
        self.assertAlmostEqual(float(f0[2]), 2.0 * f_lo_glide, delta=f_hi * 0.01)

    def test_spectral_follows_real_octave_drop_and_highpass_mic(self):
        f_hi, f_lo = hz(HIGH), hz(LOW)
        # Normal low note (all harmonics present) -> follows drop.
        real_low = {1: -2.0, 2: 0.0, 3: -3.0, 4: -6.0, 5: -9.0, 6: -12.0}
        spec = synth_spec([(f_hi, {1: 0.0, 2: -4.0}), (f_lo, real_low)])
        f0, _, _ = guard([{HIGH: 0.8}, {LOW: 0.7}], spec=spec)
        self.assertAlmostEqual(float(f0[1]), f_lo, delta=f_lo * 0.01)

        # High-pass filtered mic (H1 rolled off by -15 dB, but H3 and H5 normal) -> still follows drop.
        hpf_low = {1: -15.0, 2: 0.0, 3: -3.0, 4: -6.0, 5: -9.0, 6: -12.0}
        spec_hpf = synth_spec([(f_hi, {1: 0.0, 2: -4.0}), (f_lo, hpf_low)])
        f0_hpf, _, _ = guard([{HIGH: 0.8}, {LOW: 0.7}], spec=spec_hpf)
        self.assertAlmostEqual(float(f0_hpf[1]), f_lo, delta=f_lo * 0.01)

    def test_spectral_ignores_non_octave_drop_and_respects_cap(self):
        f_hi, f_lo = hz(HIGH), hz(LOW)
        subharm = {1: -12.0, 2: 0.0, 3: -13.0, 4: -10.0, 5: -20.0, 6: -20.0}
        # 8-semitone drop (40 bins): outside the ~1-octave window -> follows the drop.
        spec_8 = synth_spec([(f_hi, {1: 0.0, 2: -4.0}), (hz(HIGH - 40), subharm)])
        f0_8, _, _ = guard([{HIGH: 0.8}, {HIGH - 40: 0.7}], spec=spec_8)
        self.assertAlmostEqual(float(f0_8[1]), hz(HIGH - 40), delta=hz(HIGH - 40) * 0.01)

        # Cap release on sustained subharmonic frames.
        spec_cap = synth_spec([(f_hi, {1: 0.0, 2: -4.0})] + [(f_lo, subharm)] * (GUARD_MAX + 3))
        f0_cap, _, _ = guard([{HIGH: 0.8}] + [{LOW: 0.7}] * (GUARD_MAX + 3), spec=spec_cap)
        self.assertTrue(torch.allclose(f0_cap[1 : GUARD_MAX + 1], torch.full((GUARD_MAX,), 2.0 * f_lo), rtol=0.01))
        self.assertTrue(torch.allclose(f0_cap[GUARD_MAX + 1 :], torch.full((3,), f_lo), rtol=0.01))

    def test_subharm_spectra_handles_streaming_window(self):
        # 1120 + 160 * m samples at 16 kHz, pure 180 Hz tone + weak 90 Hz subharmonic.
        m = 2
        t = torch.arange(1120 + 160 * m, dtype=torch.float32) / 16000.0
        wav = torch.sin(2 * torch.pi * 180.0 * t) + 0.1 * torch.sin(2 * torch.pi * 90.0 * t)
        spec = _subharm_spectra(wav, m, base_delay=4)
        self.assertEqual(tuple(spec.shape), (m, _OG_NFFT // 2 + 1))
        b90, b180 = int(round(90.0 / _OG_DF)), int(round(180.0 / _OG_DF))
        self.assertGreater(float(spec[0, b180]), 50.0 * float(spec[0, b90]))


if __name__ == "__main__":
    unittest.main()
