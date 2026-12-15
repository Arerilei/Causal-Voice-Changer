import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from causalvc import fast
from causalvc.decoder.model import FRAME, PS_LOOKBACK, SR, pitch_sync_loudness

M, D = 2, 3
F0 = 200.0


def tone(n0, n, level=0.1):
    """A 200 Hz vowel (harmonics to 2 kHz) over samples n0 .. n0 + n."""
    t = (torch.arange(n) + n0) / SR
    return level * sum(0.7 ** k * torch.sin(2 * math.pi * F0 * (k + 1) * t) for k in range(10))


class RoughRepairTest(unittest.TestCase):
    """Vowel, then a stretch that is rough to the periodicity measure; frame f's voicing is f, so a repaired frame
    shows an earlier one's number."""

    def run_stream(self, rough_part):
        """rough_part(n0, n) -> samples added on top of the vowel from 0.3 s on; returns (frames, repaired)."""
        torch.manual_seed(0)
        total = int(0.6 * SR)
        x = tone(0, total) + torch.where(torch.arange(total) >= int(0.3 * SR), rough_part(0, total), torch.zeros(total))
        x = x + 1e-4 * torch.randn(total)
        stream = SimpleNamespace(rp=None, _rough_repair=None)
        frames, repaired = [], []
        tail = torch.zeros(fast.TAIL)
        for b in range(total // (M * FRAME)):
            buf = torch.cat([tail, x[b * M * FRAME:(b + 1) * M * FRAME]])
            tail = buf[-fast.TAIL:]
            first = (b + 1) * M - D - M  # frames are final D frames after they come in
            idx = torch.arange(first, first + M, dtype=torch.float32)
            f0 = torch.full((M,), F0)
            _, v = fast.FastStreamingVC._rough_repair(stream, buf, f0, M, D, None, idx.clone(), torch.full((M,), -20.0))
            if first >= 0:
                frames += idx.tolist()
                repaired += (v != idx).tolist()
        return torch.tensor(frames), torch.tensor(repaired)

    def z(self, n0, n):
        """Frication like a z: noise from 4 kHz up, about as loud as the vowel under it."""
        w = torch.randn(n)
        f = torch.fft.rfftfreq(n, 1 / SR)
        return 0.12 * torch.fft.irfft(torch.fft.rfft(w) * (f > 4000), n)

    def fry(self, n0, n):
        """Creak-like roughness: low noise (under 1.5 kHz) that breaks the periodicity without any hiss."""
        w = torch.randn(n)
        f = torch.fft.rfftfreq(n, 1 / SR)
        return 0.25 * torch.fft.irfft(torch.fft.rfft(w) * (f < 1500), n)

    def share(self, frames, repaired, t0=0.32, t1=0.55):
        sel = (frames * FRAME / SR >= t0) & (frames * FRAME / SR < t1)
        return repaired[sel].float().mean().item()

    def test_a_voiced_fricative_is_left_alone_and_fry_is_still_repaired(self):
        z_frames, z_rep = self.run_stream(self.z)
        fry_frames, fry_rep = self.run_stream(self.fry)
        self.assertLess(self.share(z_frames, z_rep), 0.05)
        self.assertGreater(self.share(fry_frames, fry_rep), 0.3)
        with patch.object(fast, "ROUGH_TREBLE_DB", float("inf")):  # without the gate, the z was repaired as well
            z_frames, z_rep = self.run_stream(self.z)
            self.assertGreater(self.share(z_frames, z_rep), 0.3)

    def test_the_treble_ratio_tells_hiss_from_vowels(self):
        n = fast.TAIL + M * FRAME
        centres = torch.tensor([n - 4 * FRAME, n - 3 * FRAME], dtype=torch.float32)
        torch.manual_seed(0)
        vowel = fast.treble_ratio_frames(tone(0, n), centres)
        z = fast.treble_ratio_frames(tone(0, n) + self.z(0, n), centres)
        self.assertTrue((vowel < -25).all(), vowel)
        self.assertTrue((z > -10).all(), z)  # the gate sits at -12

    def test_low_voicing_spikes_are_not_boosted_while_confident_fry_blends_smoothly(self):
        torch.manual_seed(0)
        total = int(0.5 * SR)
        # Clean vowel up to 0.32 s, then strongly aperiodic low-frequency creak so frames 34..38 are definitely rough.
        w = torch.randn(total)
        f = torch.fft.rfftfreq(total, 1 / SR)
        heavy_fry = 0.8 * torch.fft.irfft(torch.fft.rfft(w) * (f < 1500), total)
        x = torch.where(torch.arange(total) >= int(0.32 * SR), 0.3 * tone(0, total) + heavy_fry, tone(0, total))
        x = x + 1e-4 * torch.randn(total)
        stream = SimpleNamespace(rp=None, _rough_repair=None)
        tail = torch.zeros(fast.TAIL)
        out_v, out_t, out_nv = {}, {}, {}
        # Weak spikes (<= 0.22), midpoint (0.37 -> smoothstep 0.5), confident fry (>= 0.52).
        probe_v = {34: 0.09, 35: 0.21, 36: 0.37, 37: 0.55, 38: 0.80}
        for b in range(total // FRAME):
            buf = torch.cat([tail, x[b * FRAME : (b + 1) * FRAME]])
            tail = buf[-fast.TAIL:]
            fidx = (b + 1) - D - 1
            v_cur = torch.tensor([probe_v.get(fidx, 1.0)], dtype=torch.float32)
            v_nxt = torch.tensor([probe_v.get(fidx + 1, 1.0)], dtype=torch.float32)
            tn_cur = torch.tensor([[-12.0 if fidx >= 32 else -24.0, -8.0]], dtype=torch.float32)
            f0 = torch.tensor([F0], dtype=torch.float32)
            loud = torch.tensor([-25.0], dtype=torch.float32)
            tn_o, v_o, nv_o = fast.FastStreamingVC._rough_repair(
                stream,
                buf,
                f0,
                1,
                D,
                tn_cur,
                v_cur,
                loud,
                next_f0=f0,
                next_v=v_nxt,
                loud_fast=loud,
                next_loud=loud,
                next_loud_fast=loud,
            )
            if fidx in probe_v:
                out_v[fidx] = float(v_o[0].item())
                out_t[fidx] = float(tn_o[0, 0].item())
                out_nv[fidx] = float(nv_o[0].item())
        # Weak voicing <= REPAIR_V_LO (0.22) is untouched (no bogus-pitch spike amplification).
        self.assertAlmostEqual(out_v[34], 0.09, places=5)
        self.assertAlmostEqual(out_t[34], -12.0, places=5)
        self.assertAlmostEqual(out_v[35], 0.21, places=5)
        self.assertAlmostEqual(out_nv[34], 0.21, places=5)  # next_v for frame 35 also unboosted!
        # Midpoint (0.37 -> smoothstep w = 0.5) blends halfway toward anchor (1.0 / -24.0).
        self.assertAlmostEqual(out_v[36], 0.685, delta=0.02)
        self.assertAlmostEqual(out_t[36], -18.0, delta=0.2)
        # Confident fry (>= REPAIR_V_HI = 0.52) still gets full repair.
        self.assertAlmostEqual(out_v[37], 1.0, places=5)
        self.assertAlmostEqual(out_t[37], -24.0, places=5)

    def test_period_doubled_creak_at_120hz_is_still_repaired(self):
        # Real 120 Hz alternating-pulse creak (1 : 0.25): 1-cycle loud_fast strobes ~12 dB while 2-cycle loud
        # stays flat; 2-cycle confirmation must keep rough repair active instead of mistaking creak for flaps.
        f_creak = 120.0
        total = int(0.5 * SR)
        t = torch.arange(total) / SR
        cyc = f_creak * t
        phase = cyc % 1.0
        clean_amp = torch.ones_like(phase)
        creak_amp = torch.where((torch.floor(cyc).long() % 2) == 0, torch.ones_like(phase), torch.full_like(phase, 0.25))
        amp = torch.where(torch.arange(total) >= int(0.30 * SR), creak_amp, clean_amp)
        x = amp * torch.exp(-phase * 5.5) * torch.sin(2 * math.pi * (8.0 * f_creak) * t)
        x = x / x[: int(0.25 * SR)].pow(2).mean().sqrt() * 0.1
        stream = SimpleNamespace(rp=None, _rough_repair=None)
        tail = torch.zeros(fast.TAIL)
        repaired_creak = []
        for b in range(total // FRAME):
            buf = torch.cat([tail, x[b * FRAME : (b + 1) * FRAME]])
            tail = buf[-fast.TAIL:]
            fidx = (b + 1) - D - 1
            n = buf.shape[0]
            f0_ext = torch.full((1, 2), f_creak)
            sl = buf[None, n - (D + 1) * FRAME - PS_LOOKBACK : n - (D - 1) * FRAME]
            l_all = pitch_sync_loudness(sl, f0_ext, prepadded=True)[0]
            lf_all = pitch_sync_loudness(sl, f0_ext, prepadded=True, nearest=True)[0]
            v_cur = torch.tensor([0.70 if fidx >= 30 else 1.0], dtype=torch.float32)
            v_nxt = torch.tensor([0.70 if (fidx + 1) >= 30 else 1.0], dtype=torch.float32)
            tn_cur = torch.tensor([[-15.0 if fidx >= 30 else -22.0, -8.0]], dtype=torch.float32)
            _, v_o, _ = fast.FastStreamingVC._rough_repair(
                stream,
                buf,
                f0_ext[0, :1],
                1,
                D,
                tn_cur,
                v_cur,
                l_all[:1],
                next_f0=f0_ext[0, 1:],
                next_v=v_nxt,
                loud_fast=lf_all[:1],
                next_loud=l_all[1:],
                next_loud_fast=lf_all[1:],
            )
            if 31 <= fidx <= 38:
                repaired_creak.append(float(v_o[0].item()) > 0.95)
        self.assertGreaterEqual(sum(repaired_creak), 7, f"expected >=7/8 repaired creak frames, got {repaired_creak}")

    def test_voiced_flap_closure_and_release_are_left_alone_and_block_adjacent_anchoring(self):
        # Real 120 Hz vowel with a 15 ms -14 dB voiced flap at 0.35..0.365 s (computed loud + loud_fast from audio).
        torch.manual_seed(1)
        f_flap = 120.0
        total = int(0.5 * SR)
        t = torch.arange(total) / SR
        x = sum(torch.sin(2 * math.pi * f_flap * k * t) / k for k in range(1, 10))
        x = x / x.pow(2).mean().sqrt() * 0.1
        # 15 ms closure (frames 35 + first half of 36) with light closure noise so periodicity dips.
        s0, s1 = int(0.35 * SR), int(0.365 * SR)
        x = x.clone()
        x[s0:s1] = x[s0:s1] * (10 ** (-14.0 / 20.0)) + 0.005 * torch.randn(s1 - s0)
        stream = SimpleNamespace(rp=None, _rough_repair=None)
        tail = torch.zeros(fast.TAIL)
        flap_tn = {35: -13.0, 36: -3.0, 37: -7.0}  # closure, bright burst, burst-polluted release+1
        res = {}
        for b in range(total // FRAME):
            buf = torch.cat([tail, x[b * FRAME : (b + 1) * FRAME]])
            tail = buf[-fast.TAIL:]
            fidx = (b + 1) - D - 1
            n = buf.shape[0]
            f0_ext = torch.full((1, 2), f_flap)
            sl = buf[None, n - (D + 1) * FRAME - PS_LOOKBACK : n - (D - 1) * FRAME]
            l_all = pitch_sync_loudness(sl, f0_ext, prepadded=True)[0]
            lf_all = pitch_sync_loudness(sl, f0_ext, prepadded=True, nearest=True)[0]
            tn_cur = torch.tensor([[flap_tn.get(fidx, -18.0), -8.0]], dtype=torch.float32)
            v_cur = torch.tensor([0.80 if fidx in (35, 36) else 1.0], dtype=torch.float32)
            v_nxt = torch.tensor([0.80 if (fidx + 1) in (35, 36) else 1.0], dtype=torch.float32)
            tn_o, v_o, _ = fast.FastStreamingVC._rough_repair(
                stream,
                buf,
                f0_ext[0, :1],
                1,
                D,
                tn_cur,
                v_cur,
                l_all[:1],
                next_f0=f0_ext[0, 1:],
                next_v=v_nxt,
                loud_fast=lf_all[:1],
                next_loud=l_all[1:],
                next_loud_fast=lf_all[1:],
            )
            if fidx in (35, 36, 37):
                res[fidx] = (float(v_o[0].item()), float(tn_o[0, 0].item()), float(stream.rp[0][0].item()))
        # Neither closure (35) nor bright release (36) is overwritten with anchor (-18 dB / v=1.0).
        self.assertAlmostEqual(res[35][0], 0.80, places=5)
        self.assertAlmostEqual(res[35][1], -13.0, places=5)
        self.assertAlmostEqual(res[36][0], 0.80, places=5)
        self.assertAlmostEqual(res[36][1], -3.0, places=5)
        # Neither release (36) nor release+1 (37, whose 20 ms tone() overlaps frame 36) overwrites the vowel anchor (-18 dB).
        self.assertAlmostEqual(res[36][2], -18.0, places=5)
        self.assertAlmostEqual(res[37][2], -18.0, places=5)

    def test_block_sizes_m1_m2_m4_agree(self):
        # Same audio (vowel + creak + flap) processed in 1, 2, or 4 frame blocks gives identical outputs.
        torch.manual_seed(2)
        f_sig = 120.0
        total = int(0.64 * SR)
        t = torch.arange(total) / SR
        x = sum(torch.sin(2 * math.pi * f_sig * k * t) / k for k in range(1, 10))
        x = x / x.pow(2).mean().sqrt() * 0.1
        # Creak at 0.25..0.33 s and a 15 ms flap at 0.45..0.465 s
        w = torch.randn(total)
        fr = torch.fft.rfftfreq(total, 1 / SR)
        fry_n = 0.6 * torch.fft.irfft(torch.fft.rfft(w) * (fr < 1500), total)
        x = torch.where((t >= 0.25) & (t < 0.33), 0.3 * x + fry_n, x)
        x = torch.where((t >= 0.45) & (t < 0.465), x * (10 ** (-14.0 / 20.0)), x)

        for use_next_f0 in (True, False):
            outputs = {}
            for m in (1, 2, 4):
                stream = SimpleNamespace(rp=None, _rough_repair=None)
                tail = torch.zeros(fast.TAIL)
                vs, tns = [], []
                for b in range(total // (m * FRAME)):
                    buf = torch.cat([tail, x[b * m * FRAME : (b + 1) * m * FRAME]])
                    tail = buf[-fast.TAIL:]
                    first = (b + 1) * m - D - m
                    n = buf.shape[0]
                    f0_ext = torch.full((1, m + 1), f_sig)
                    sl = buf[None, n - (D + m) * FRAME - PS_LOOKBACK : n - (D - 1) * FRAME]
                    l_all = pitch_sync_loudness(sl, f0_ext, prepadded=True)[0]
                    lf_all = pitch_sync_loudness(sl, f0_ext, prepadded=True, nearest=True)[0]
                    fids = torch.arange(first, first + m)
                    v_cur = torch.where((fids >= 25) & (fids < 33), torch.full((m,), 0.45), torch.ones(m))
                    tn_cur = torch.stack([torch.where(fids >= 25, torch.full((m,), -14.0), torch.full((m,), -22.0)), torch.full((m,), -8.0)], -1)
                    res = fast.FastStreamingVC._rough_repair(
                        stream,
                        buf,
                        f0_ext[0, :m],
                        m,
                        D,
                        tn_cur,
                        v_cur,
                        l_all[:m],
                        next_f0=f0_ext[0, m:] if use_next_f0 else None,
                        next_v=torch.ones(1) if use_next_f0 else None,
                        loud_fast=lf_all[:m],
                        next_loud=l_all[m:],
                        next_loud_fast=lf_all[m:],
                    )
                    for j_i in range(m):
                        if fids[j_i].item() >= 0:
                            tns.append(res[0][j_i : j_i + 1])
                            vs.append(res[1][j_i : j_i + 1])
                outputs[m] = (torch.cat(vs), torch.cat(tns))
            n_min = min(len(outputs[1][0]), len(outputs[2][0]), len(outputs[4][0]))
            for m in (2, 4):
                self.assertTrue(torch.allclose(outputs[1][0][:n_min], outputs[m][0][:n_min], atol=1e-5), f"v mismatch m={m} next={use_next_f0}")
                self.assertTrue(torch.allclose(outputs[1][1][:n_min], outputs[m][1][:n_min], atol=1e-5), f"tn mismatch m={m} next={use_next_f0}")


if __name__ == "__main__":
    unittest.main()
