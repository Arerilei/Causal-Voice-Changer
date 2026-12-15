"""Low-pitched input stability AND fast-speech syllable crispness."""

import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # causalvc package

from causalvc.decoder import model as dec_model  # noqa: E402
from causalvc.decoder.model import FRAME, SR, Decoder, loudness  # noqa: E402
from causalvc import stream  # noqa: E402


class LoudnessStabilityAndClarityTest(unittest.TestCase):
    def test_loudness_preserves_zero_lag_consonant_transients_and_220hz_calibration(self):
        t = torch.arange(SR) / SR
        tone220 = math.sqrt(2.0) * (10 ** (-20.0 / 20.0)) * torch.sin(2 * math.pi * 220.0 * t)
        db_220 = loudness(tone220[None])[0, 4:].median().item()
        self.assertAlmostEqual(db_220, -20.0, delta=0.15)

        burst = torch.zeros(1, 20 * FRAME)
        burst[0, 10 * FRAME :] = tone220[: 10 * FRAME]
        self.assertAlmostEqual(loudness(burst)[0, 10].item(), -20.0, delta=0.5)

        release = burst.flip(-1)
        self.assertAlmostEqual(loudness(release)[0, 10].item(), -100.0, delta=0.2)

        self.assertAlmostEqual(loudness(torch.zeros(1, 4 * FRAME))[0, -1].item(), -100.0, delta=0.1)
        self.assertAlmostEqual(loudness(torch.full((1, 4 * FRAME), 0.25))[0, -1].item(), -100.0, delta=0.1)
        rumble30 = math.sqrt(2.0) * (10 ** (-18.0 / 20.0)) * torch.sin(2 * math.pi * 30.0 * t)
        self.assertLess(loudness(rumble30[None])[0, 4:].median().item(), -24.5)

    def test_pitch_sync_loudness_is_steady_above_100hz_too(self):
        # A 10 ms window holds 1.1 cycles at 110 Hz and flickers between one glottal pulse and two; whole cycles don't.
        t = torch.arange(SR) / SR
        for f0 in (110.0, 150.0, 230.0):
            phase = (f0 * t) % 1.0
            pulses = torch.exp(-phase * 5.5) * torch.sin(2 * math.pi * (8.0 * f0) * t)
            pulses = pulses / pulses.pow(2).mean().sqrt() * (10 ** (-22.0 / 20.0))
            ps = dec_model.pitch_sync_loudness(pulses[None], torch.full((1, 100), f0))[0]
            self.assertLess((ps[8:] - ps[7:-1]).abs().max().item(), 0.25, f"{f0} Hz")
            self.assertAlmostEqual(ps[8:].median().item(), -22.0, delta=0.5)
        raw = loudness(((110.0 * t) % 1.0).mul(-5.5).exp()[None] * torch.sin(2 * math.pi * 880.0 * t)[None])[0]
        self.assertGreater((raw[8:] - raw[7:-1]).abs().max().item(), 1.0)  # the fixed window did flicker

    def test_pitch_sync_loudness_cancels_76hz_strobe_and_82hz_ripple_while_keeping_20ms_flaps_crisp(self):
        self.assertTrue(hasattr(dec_model, "pitch_sync_loudness"), "pitch_sync_loudness is not implemented yet")
        t = torch.arange(SR) / SR

        # 1) 82 Hz harmonic train: steady within < 0.15 dB.
        low82 = sum(torch.sin(2 * math.pi * 82.0 * k * t) / k for k in range(1, 14))
        low82 = low82 / low82.pow(2).mean().sqrt() * (10 ** (-20.0 / 20.0))
        db82 = dec_model.pitch_sync_loudness(low82[None], torch.full((1, 100), 82.0))[0]
        self.assertLess((db82[8:] - db82[7:-1]).abs().max().item(), 0.15)

        # 2) 76 Hz narrow-duty-cycle glottal pulse train (>11 dB raw 10ms strobe): steady within < 0.15 dB!
        phase = (76.0 * t) % 1.0
        glottal76 = torch.exp(-phase * 5.5) * torch.sin(2 * math.pi * (8.0 * 76.0) * t)
        glottal76 = glottal76 / glottal76.pow(2).mean().sqrt() * (10 ** (-22.0 / 20.0))
        raw76 = loudness(glottal76[None])[0]
        self.assertGreater((raw76[8:] - raw76[7:-1]).abs().max().item(), 6.0)
        ps76 = dec_model.pitch_sync_loudness(glottal76[None], torch.full((1, 100), 76.0))[0]
        self.assertLess((ps76[8:] - ps76[7:-1]).abs().max().item(), 0.15)

        # 3) Fast-speech 20 ms voiced consonant flap at 95 Hz (-20 dB vowel -> -28 dB 20 ms flap -> -20 dB vowel):
        # must preserve full >=7 dB consonant dip AND recover to -20 dB with ZERO multi-frame IIR lag!
        tone95 = sum(torch.sin(2 * math.pi * 95.0 * k * t[: 20 * FRAME]) / k for k in range(1, 10))
        tone95 = tone95 / tone95.pow(2).mean().sqrt() * (10 ** (-20.0 / 20.0))
        gain = torch.ones(20 * FRAME)
        gain[8 * FRAME : 10 * FRAME] = 10 ** (-8.0 / 20.0)  # 20 ms voiced flap (frames 8 and 9)
        flap_wav = (tone95 * gain)[None]
        f95 = torch.full((1, 20), 95.0)
        db_flap = dec_model.pitch_sync_loudness(flap_wav, f95)[0]
        self.assertAlmostEqual(db_flap[7].item(), -20.0, delta=0.25)
        self.assertLess(db_flap[9].item(), -27.2)  # full consonant dip preserved!
        self.assertAlmostEqual(db_flap[11].item(), -20.0, delta=0.25)  # immediate vowel recovery, no 80 ms lag!

    def test_nearest_cycle_loudness_stays_beat_free_while_catching_15ms_flaps_at_115_130hz(self):
        t = torch.arange(SR) / SR
        # Still whole glottal cycles: zero strobe across 1-cycle (<150 Hz) and 2+ cycle (150-230 Hz) regimes.
        for f0 in (76.0, 82.0, 110.0, 150.0, 160.0, 230.0):
            phase = (f0 * t) % 1.0
            pulses = torch.exp(-phase * 5.5) * torch.sin(2 * math.pi * (8.0 * f0) * t)
            pulses = pulses / pulses.pow(2).mean().sqrt() * (10 ** (-22.0 / 20.0))
            nr = dec_model.pitch_sync_loudness(pulses[None], torch.full((1, 100), f0), nearest=True)[0]
            self.assertLess((nr[8:] - nr[7:-1]).abs().max().item(), 0.15, f"{f0} Hz")
            self.assertAlmostEqual(nr[8:].median().item(), -22.0, delta=0.5)

        # At 115-130 Hz, default 2-cycle ceil loudness smears a 15 ms -12 dB flap under 3.5 dB on frame 8;
        # nearest-cycle (1 exact cycle = 7.7-8.7 ms) captures the full dip across every 0..9 ms start phase.
        for f0 in (115.0, 130.0):
            sig = sum(torch.sin(2 * math.pi * f0 * k * t[: 20 * FRAME]) / k for k in range(1, 10))
            sig = sig / sig.pow(2).mean().sqrt() * (10 ** (-20.0 / 20.0))
            ff = torch.full((1, 20), f0)
            for off_ms in range(10):
                s0 = int((80 + off_ms) * SR / 1000)
                s1 = s0 + int(15 * SR / 1000)
                gain = torch.ones(20 * FRAME)
                gain[s0:s1] = 10 ** (-12.0 / 20.0)
                fw = (sig * gain)[None]
                ce = dec_model.pitch_sync_loudness(fw, ff, nearest=False)[0]
                nr = dec_model.pitch_sync_loudness(fw, ff, nearest=True)[0]
                if off_ms == 0:
                    self.assertGreater(ce[8].item() - ce[7].item(), -3.5, f"ceil should smear at {f0} Hz")
                    self.assertAlmostEqual(nr[7].item(), -20.0, delta=0.25)
                    self.assertLess(nr[8].item() - nr[7].item(), -10.0, f"{f0} Hz onset")
                    self.assertAlmostEqual(nr[10].item(), -20.0, delta=0.25, msg=f"{f0} Hz recovery")
                # Across every start phase 0..9 ms, nearest-cycle dips > 5 dB and triggers a 2-cycle-confirmed flap step.
                d_nr = (nr[8:12] - nr[7:11]).abs()
                d_ce = (ce[8:12] - ce[7:11]).abs()
                self.assertLess(nr[8:11].min().item() - nr[7].item(), -5.0, f"{f0} Hz off={off_ms}ms")
                self.assertTrue(((d_nr >= 5.0) & (d_ce >= 1.5)).any(), f"{f0} Hz off={off_ms}ms")


class SmoothF0AndToneTest(unittest.TestCase):
    def test_smooth_f0_damps_low_voice_jitter_without_lagging_glides_or_higher_pitches(self):
        jitter = torch.tensor([95.0 * (2.0 ** ((14.0 if i % 2 == 0 else -14.0) / 1200.0)) for i in range(20)])
        smoothed, _ = stream.smooth_f0(jitter)
        raw_step = 1200.0 * (jitter[1:] / jitter[:-1]).log2().abs().median().item()
        sm_step = 1200.0 * (smoothed[6:] / smoothed[5:-1]).log2().abs().median().item()
        self.assertGreater(raw_step, 25.0)
        self.assertLess(sm_step, 14.0)

        glide = torch.tensor([95.0 * (2.0 ** (35.0 * i / 1200.0)) for i in range(12)])
        sm_glide, _ = stream.smooth_f0(glide)
        glide_err = 1200.0 * (sm_glide / glide).log2().abs().max().item()
        self.assertLess(glide_err, 1.0)

        hi_voice = torch.tensor([200.0 * (2.0 ** ((14.0 if i % 2 == 0 else -14.0) / 1200.0)) for i in range(10)])
        sm_hi, _ = stream.smooth_f0(hi_voice)
        self.assertTrue(torch.allclose(sm_hi, hi_voice, atol=1e-4))

        st = torch.zeros(1)
        parts = []
        for i in range(0, len(jitter), 2):
            part, st = stream.smooth_f0(jitter[i : i + 2], st)
            parts.append(part)
        self.assertTrue(torch.allclose(torch.cat(parts), smoothed, atol=1e-5))

    def test_normalize_tone_lifts_dark_chest_mic_and_tone_gate_keeps_quiet_speech_steady(self):
        self.assertAlmostEqual(Decoder.tone_gate(torch.tensor(-48.0)).item(), 1.0, places=4)
        self.assertAlmostEqual(Decoder.tone_gate(torch.tensor(-75.0)).item(), 0.0, places=4)

        tn = torch.tensor([[-23.0, -12.0]] * 80 + [[6.0, 3.0]])
        loud = torch.full((81,), -30.0)
        f0 = torch.tensor([95.0] * 80 + [0.0])
        normed, _ = stream.normalize_tone(tn, loud, f0)
        self.assertGreater(normed[79, 0].item(), -17.5)
        self.assertGreater(normed[79, 1].item(), -8.5)
        self.assertGreater(normed[80, 0].item() - normed[79, 0].item(), 25.0)

    def test_normalize_tone_keeps_soft_moments_dark_and_aims_at_the_voices_own_tone(self):
        # A voice that settles at -20 dB brightness, then turns soft and pure (-30 dB) for 200 ms: the lift
        # corrects the microphone's average, so the dip still reads about 10 dB darker (ADR 0002).
        tn = torch.tensor([[-20.0, -9.0]] * 400 + [[-30.0, -15.0]] * 20 + [[-20.0, -9.0]] * 20)
        loud = torch.full((440,), -30.0)
        f0 = torch.full((440,), 300.0)
        normed, _ = stream.normalize_tone(tn, loud, f0)
        self.assertLess(normed[415, 0].item() - normed[399, 0].item(), -8.5)
        # aiming at the voice's own tone: audio as bright as it was trained on is left as it is
        own, _ = stream.normalize_tone(tn, loud, f0, ref=torch.tensor([-20.0, -9.0]))
        self.assertLess((own[:400] - tn[:400]).abs().max().item(), 1e-4)
        # a quiet frame keeps its own tone (less of the lift), rather than taking the reference's
        quiet = torch.cat([loud[:399], torch.tensor([-50.0])])
        q, _ = stream.normalize_tone(tn[:400] - 6.0, quiet, f0[:400])
        self.assertLess(q[399, 0].item(), q[398, 0].item() - 2.0)

    def test_normalize_tone_darkens_a_bright_mic_as_far_as_it_lifts_a_dark_one(self):
        # A microphone 6 dB brighter than the voice: the lift takes it back down (it used to stop at 2 dB, and
        # a voice that follows its tone input then let the microphone's colour through; ADR 0002).
        ref = torch.tensor([-21.0, -10.8])
        tn = ref + torch.tensor([6.0, 6.0])
        normed, _ = stream.normalize_tone(tn.repeat(400, 1), torch.full((400,), -30.0), torch.full((400,), 200.0), ref=ref)
        self.assertLess((normed[399] - ref).abs().max().item(), 0.5)

    def test_normalize_tone_in_blocks_gives_the_whole_sequence(self):
        torch.manual_seed(0)
        tn = torch.randn(60, 2) * 4 - torch.tensor([20.0, 9.0])
        loud = -30.0 + 10.0 * torch.randn(60)
        f0 = (torch.rand(60) > 0.3).float() * 200.0
        whole, st_whole = stream.normalize_tone(tn, loud, f0)
        parts, st = [], None
        for t in range(0, 60, 2):
            part, st = stream.normalize_tone(tn[t : t + 2], loud[t : t + 2], f0[t : t + 2], st)
            parts.append(part)
        self.assertTrue(torch.allclose(torch.cat(parts), whole, atol=1e-4))
        self.assertTrue(torch.allclose(st, st_whole, atol=1e-4))

    def test_sibilant_devoicing_is_absent_and_tail_bounds_are_asserted(self):
        # Voiced fricatives (/z/, /v/) carry their fundamental below 250 Hz while 2-8 kHz exceeds +6 dB;
        # stream/fast/infer must not strip their voicing based on tone brightness.
        self.assertFalse(hasattr(stream, "suppress_sibilant_voicing"))

        from causalvc import fast

        self.assertTrue(hasattr(fast, "check_tail_capacity"), "fast.check_tail_capacity is not implemented yet")
        fast.check_tail_capacity(5)
        fast.check_tail_capacity(6)
        with self.assertRaises(AssertionError):
            fast.check_tail_capacity(7)


if __name__ == "__main__":
    unittest.main()
