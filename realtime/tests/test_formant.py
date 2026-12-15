import unittest

import numpy as np

from tools.formant import DELAY_SECONDS, HOP, OVERLAP, SAMPLE_RATE, FormantShifter

DELAY = round(DELAY_SECONDS * SAMPLE_RATE)


def formant_vowel(seconds=0.5, f0=150.0, f1=600.0, f2=1800.0):
    """Harmonic voice-like signal with two smooth Gaussian formant peaks at f1 and f2."""
    n = round(seconds * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    audio = np.zeros(n, dtype=np.float64)
    k = 1
    while k * f0 < 8000.0:
        f = k * f0
        env = (
            1.0 * np.exp(-0.5 * ((f - f1) / 140.0) ** 2)
            + 0.7 * np.exp(-0.5 * ((f - f2) / 220.0) ** 2)
            + 0.05
        )
        audio += env * np.sin(2.0 * np.pi * f * t)
        k += 1
    audio /= np.max(np.abs(audio)) + 1e-12
    return (0.25 * audio).astype(np.float32)


def shifted_vowel(shift_st, seconds=0.5, f0=150.0, formants=((600.0, 140.0, 1.0), (1800.0, 220.0, 0.7)), floor=0.05,
                  shape="gauss"):
    """What an ideal formant shift of a harmonic vowel is: the same harmonics, under the envelope read at
    f / 2^(st/12). Gaussian formants as formant_vowel(), or "speech": resonance peaks over a -3 dB/octave tilt.
    Also returns the harmonic numbers and each harmonic's ideal level (dB)."""
    n = round(seconds * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    alpha = 2.0 ** (shift_st / 12.0)
    top = 8000.0 if shape == "gauss" else 16000.0  # a speech-like vowel goes on above the 8 kHz that is scored
    ks = np.arange(1, int(top // f0) + 1)
    if shape == "gauss":
        env = lambda f: sum(g * np.exp(-0.5 * ((f - c) / bw) ** 2) for c, bw, g in formants) + floor  # noqa: E731
    else:
        env = lambda f: (sum(g / (1 + ((f - c) / bw) ** 2) for c, bw, g in formants) + floor) / np.sqrt(f / 100)  # noqa: E731
    amps = env(ks * f0 / alpha)
    audio = (amps[:, None] * np.sin(2.0 * np.pi * ks[:, None] * f0 * t)).sum(0)
    scored = ks * f0 <= 8000.0
    return (0.25 * audio / (np.max(np.abs(audio)) + 1e-12)).astype(np.float32), ks[scored], 20 * np.log10(amps[scored])


def harmonic_levels(audio, f0, ks):
    seg = audio.astype(np.float64)
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    freqs = np.fft.rfftfreq(len(seg), 1.0 / SAMPLE_RATE)
    return np.array([20 * np.log10(spec[np.argmin(np.abs(freqs - k * f0))] + 1e-12) for k in ks])


def stream(audio, shift_st, block=960):
    shifter = FormantShifter(shift_st)
    return np.concatenate([shifter.process(audio[i : i + block]) for i in range(0, len(audio), block)])


def spectral_centroid(audio, lo_hz=200.0, hi_hz=5000.0):
    spec = np.abs(np.fft.rfft(audio.astype(np.float64) * np.hanning(len(audio))))
    freqs = np.fft.rfftfreq(len(audio), 1.0 / SAMPLE_RATE)
    mask = (freqs >= lo_hz) & (freqs <= hi_hz)
    mag = spec[mask]
    return float(np.sum(freqs[mask] * mag) / (np.sum(mag) + 1e-12))


class FormantShifterTest(unittest.TestCase):
    def test_zero_shift_is_exact_delayed_passthrough(self):
        audio = formant_vowel(0.4)
        out = stream(audio, 0.0)
        self.assertEqual(DELAY, OVERLAP)
        self.assertAlmostEqual(DELAY_SECONDS, 0.005, places=6)
        np.testing.assert_allclose(out[DELAY:], audio[:-DELAY], atol=1e-6)
        np.testing.assert_array_equal(out[:DELAY], 0.0)

    def test_positive_and_negative_shift_move_formant_centroid(self):
        # Most of the way to where an ideal shift moves it (even that moves it only ~100 Hz here: the flat floor
        # between and above the formants holds the centroid back).
        audio = formant_vowel(0.5, f0=150.0, f1=600.0, f2=1800.0)
        c_dry = spectral_centroid(stream(audio, 0.0)[DELAY + 4800 :])
        for shift in (+3.0, -3.0):
            ideal = spectral_centroid(shifted_vowel(shift)[0][4800:]) - c_dry
            moved = spectral_centroid(stream(audio, shift)[DELAY + 4800 :]) - c_dry
            self.assertGreater(moved / ideal, 0.6, f"{shift:+} st moved the centroid {moved:.0f} Hz of {ideal:.0f}")

    def test_high_voices_keep_their_harmonics_out_of_the_envelope(self):
        # At F0 600 Hz the pitch period (1.67 ms) is inside the old fixed lifter: harmonics leaked into the
        # envelope and the warp scrambled their levels.
        f0, formants = 600.0, ((800.0, 90.0, 1.0), (1200.0, 110.0, 0.6), (2500.0, 160.0, 0.25))
        dry, ks, dry_db = shifted_vowel(0.0, 0.6, f0, formants, floor=0.01, shape="speech")
        for shift in (+4.0, -4.0):
            _, _, ideal_db = shifted_vowel(shift, 0.6, f0, formants, floor=0.01, shape="speech")
            got = harmonic_levels(stream(dry, shift)[DELAY + 9600 : DELAY + 24000], f0, ks)
            err = got - ideal_db
            rms = float(np.sqrt(np.mean((err - err.mean()) ** 2)))
            self.assertLess(rms, 4.5, f"{shift:+} st: {rms:.1f} dB off an ideal shift")  # the fixed lifter: 5.2 and 6.5

    def test_a_rough_high_voice_keeps_the_short_lifter(self):
        # 560 Hz with 6 Hz vibrato of +-40 Hz, breath noise and every other cycle louder (a cepstral peak at two
        # periods): every hop must keep the lifter below the pitch period. Taking the tallest peak, or going back to
        # the full lifter on a hop where the pitch doesn't show, put 16% of hops on the full-length lifter, which
        # warps the harmonics themselves.
        t = np.arange(round(0.8 * SAMPLE_RATE)) / SAMPLE_RATE
        phase = 2 * np.pi * (560.0 * t - 40.0 / (2 * np.pi * 6.0) * np.cos(2 * np.pi * 6.0 * t))
        audio = sum(np.sin(k * phase) / np.sqrt(k) * (1.0 + 2.0 * np.exp(-((k * 560.0 - 900.0) / 300.0) ** 2))
                    for k in range(1, 28))
        audio = audio * (1 + 0.4 * np.sign(np.sin(phase / 2)))
        audio = audio / np.std(audio) + 0.3 * np.random.default_rng(0).standard_normal(len(t))
        audio = (0.2 * audio / np.max(np.abs(audio))).astype(np.float32)
        shifter, caps = FormantShifter(+3.0), []
        for i in range(0, len(audio), HOP):
            shifter.process(audio[i : i + HOP])
            caps.append(shifter._cap)
        period = SAMPLE_RATE / 600.0  # the shortest period in the vibrato
        self.assertLess(max(caps[8:]), period)

    def test_block_size_does_not_change_output(self):
        audio = formant_vowel(0.4)
        ref = stream(audio, +2.0, block=960)
        np.testing.assert_allclose(ref, stream(audio, +2.0, block=480), atol=1e-6)
        np.testing.assert_allclose(ref, stream(audio, +2.0, block=240), atol=1e-6)
        np.testing.assert_allclose(ref, stream(audio, +2.0, block=1920), atol=1e-6)
        np.testing.assert_allclose(ref, stream(audio, +2.0, block=HOP), atol=1e-6)

    def test_live_slew_is_block_size_invariant(self):
        audio = formant_vowel(0.4)

        def run_slew(block):
            shifter = FormantShifter(-2.0)
            out = []
            for start in range(0, len(audio), block):
                if start == 4800:
                    shifter.set_shift(+3.0)
                elif start == 9600:
                    shifter.set_shift(0.0)
                out.append(shifter.process(audio[start : start + block]))
            return np.concatenate(out)

        ref = run_slew(480)
        np.testing.assert_allclose(ref, run_slew(HOP), atol=1e-6)
        np.testing.assert_allclose(ref, run_slew(960), atol=1e-6)

    def test_low_and_mid_voices_keep_high_harmonic_snr_and_accuracy(self):
        # Pitches 97, 130, 230 Hz avoid integer divisors of the 600 Hz (80-sample) hop rate so
        # the first three hop-rate sidebands fall outside the +-12 Hz harmonic mask.
        for f0 in (97.0, 130.0, 230.0):
            n = round(0.8 * SAMPLE_RATE)
            t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
            ks = np.arange(1, int(8000.0 // f0) + 1)
            formants = ((600.0, 90.0, 1.0), (1800.0, 140.0, 0.7), (2800.0, 180.0, 0.3))
            amps = np.array([
                (sum(g / (1 + ((k * f0 - c) / bw) ** 2) for c, bw, g in formants) + 0.02) / np.sqrt(k * f0 / 100.0)
                for k in ks
            ])
            sig = (amps[:, None] * np.cos(2.0 * np.pi * ks[:, None] * f0 * t)).sum(0)
            sig = (0.25 * sig / (np.max(np.abs(sig)) + 1e-12)).astype(np.float32)
            out = stream(sig, +4.0, block=480)[DELAY + 9600 : DELAY + 28800].astype(np.float64)
            spec = np.abs(np.fft.rfft(out * np.hanning(len(out)))) ** 2
            freqs = np.fft.rfftfreq(len(out), 1.0 / SAMPLE_RATE)
            df = freqs[1] - freqs[0]
            harm = np.zeros_like(freqs, dtype=bool)
            for k in ks:
                harm |= np.abs(freqs - k * f0) <= max(3.5 * df, 12.0)
            band = (freqs >= 60.0) & (freqs <= 8000.0)
            snr = 10.0 * np.log10(float(spec[band & harm].sum()) / max(float(spec[band & ~harm].sum()), 1e-18))
            self.assertGreater(snr, 33.0, f"F0={f0} Hz harmonic SNR too low: {snr:.1f} dB")

        # Low-voice (97 Hz) ideal-shift harmonic accuracy check (cycle > 6.67 ms synthesis window).
        f0_low, formants = 97.0, ((800.0, 90.0, 1.0), (1200.0, 110.0, 0.6), (2500.0, 160.0, 0.25))
        dry, ks, _ = shifted_vowel(0.0, 0.6, f0_low, formants, floor=0.01, shape="speech")
        for shift in (+4.0, -4.0):
            _, _, ideal_db = shifted_vowel(shift, 0.6, f0_low, formants, floor=0.01, shape="speech")
            got = harmonic_levels(stream(dry, shift)[DELAY + 9600 : DELAY + 24000], f0_low, ks)
            err = got - ideal_db
            rms = float(np.sqrt(np.mean((err - err.mean()) ** 2)))
            self.assertLess(rms, 3.0, f"97 Hz {shift:+} st: {rms:.2f} dB off ideal shift")

    def test_silence_stays_silent(self):
        zeros = np.zeros(960 * 5, dtype=np.float32)
        out = stream(zeros, +3.0)
        np.testing.assert_array_equal(out, 0.0)

    def test_live_shift_update_stays_finite_and_bounded(self):
        audio = formant_vowel(0.4)
        shifter = FormantShifter(0.0)
        chunks = []
        for idx, start in enumerate(range(0, len(audio), 960)):
            if idx == 3:
                shifter.set_shift(+2.5)
            elif idx == 8:
                shifter.set_shift(-2.5)
            chunks.append(shifter.process(audio[start : start + 960]))
        out = np.concatenate(chunks)
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertLess(float(np.max(np.abs(out))), 1.5)

    def test_blocks_must_be_whole_hops(self):
        with self.assertRaises(ValueError):
            FormantShifter(1.0).process(np.zeros(HOP + 1, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
