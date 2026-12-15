"""Gated hidden-frame smoothing (smooth_in "g", causalvc.decoder.model.gate_hidden)."""

import unittest

import torch

from causalvc.decoder.model import HIDDEN_GATE, Decoder, gate_hidden


class GateHiddenTest(unittest.TestCase):
    def test_averages_steady_voiced_frames_and_leaves_the_rest(self):
        torch.manual_seed(0)
        h = torch.randn(1, 4, 6)
        f0 = torch.tensor([[0.0, 200.0, 200.0, 200.0, 200.0, 0.0]])
        loud = torch.tensor([[-30.0, -30.0, -29.0, -20.0, -20.5, -20.0]])
        y = gate_hidden(h, f0, loud)
        self.assertTrue(torch.equal(y[..., 0], h[..., 0]))  # unvoiced
        self.assertTrue(torch.equal(y[..., 1], h[..., 1]))  # voicing onset: the frame before is unvoiced
        a = HIDDEN_GATE
        self.assertTrue(torch.allclose(y[..., 2], (1 - a) * h[..., 2] + a * h[..., 1]))  # steady vowel
        self.assertTrue(torch.equal(y[..., 3], h[..., 3]))  # a 9 dB step (an onset inside voicing)
        self.assertTrue(torch.allclose(y[..., 4], (1 - a) * h[..., 4] + a * h[..., 3]))
        self.assertTrue(torch.equal(y[..., 5], h[..., 5]))  # voicing ends

    def test_blocks_with_the_previous_frame_give_the_whole_sequence(self):
        torch.manual_seed(1)
        h = torch.randn(2, 8, 20)
        f0 = (torch.rand(2, 20) > 0.2).float() * 180.0
        loud = -30.0 + 4.0 * torch.randn(2, 20)
        whole = gate_hidden(h, f0, loud)
        parts, prev = [], (torch.zeros(2, 8, 1), torch.zeros(2, 1), torch.zeros(2, 1))
        for t in range(0, 20, 4):
            parts.append(gate_hidden(h[..., t : t + 4], f0[:, t : t + 4], loud[:, t : t + 4], prev=prev))
            prev = (h[..., t + 3 : t + 4], f0[:, t + 3 : t + 4], loud[:, t + 3 : t + 4])
        self.assertTrue(torch.allclose(torch.cat(parts, -1), whole))

    def test_loud_fast_shuts_the_gate_when_smeared_loudness_hides_a_flap_and_matches_in_blocks(self):
        torch.manual_seed(3)
        h = torch.randn(1, 4, 6)
        f0 = torch.full((1, 6), 115.0)
        # Smeared 2-cycle loudness steps by only -2.9 / +2.95 dB (< 3.0), while nearest-cycle loud_fast steps by -9.5 / +10.6 dB.
        loud = torch.tensor([[-40.0, -40.0, -42.9, -52.1, -49.15, -43.0]])
        loud_fast = torch.tensor([[-40.0, -40.0, -49.5, -57.1, -46.5, -41.2]])
        y = gate_hidden(h, f0, loud, loud_fast=loud_fast)
        a = HIDDEN_GATE
        self.assertTrue(torch.allclose(y[..., 1], (1 - a) * h[..., 1] + a * h[..., 0]))  # steady vowel
        self.assertTrue(torch.equal(y[..., 2], h[..., 2]))  # flap closure: caught by loud_fast
        self.assertTrue(torch.equal(y[..., 3], h[..., 3]))  # flap bottom
        self.assertTrue(torch.equal(y[..., 4], h[..., 4]))  # flap release: caught by loud_fast
        self.assertTrue(torch.equal(y[..., 5], h[..., 5]))  # ramp

        # Alternating-pulse creak at 115 Hz strobes 1-cycle loud_fast by 10 dB while 2-cycle loud stays flat:
        # 2-cycle confirmation (|d_loud| >= HIDDEN_GATE_FAST_CONFIRM_DB) keeps vowel smoothing ON.
        loud_creak = torch.tensor([[-30.0, -30.1, -29.9, -30.0, -30.2, -30.0]])
        fast_creak = torch.tensor([[-26.0, -36.0, -26.0, -36.0, -26.0, -36.0]])
        yc = gate_hidden(h, f0, loud_creak, loud_fast=fast_creak)
        for t_i in range(1, 6):
            self.assertTrue(torch.allclose(yc[..., t_i], (1 - a) * h[..., t_i] + a * h[..., t_i - 1]))

        # Streaming block-by-block with 4-tuple prev matches the whole sequence exactly.
        torch.manual_seed(4)
        h2 = torch.randn(2, 6, 16)
        f2 = (torch.rand(2, 16) > 0.2).float() * 120.0
        l2 = -30.0 + 3.0 * torch.randn(2, 16)
        lf2 = -30.0 + 5.0 * torch.randn(2, 16)
        whole = gate_hidden(h2, f2, l2, loud_fast=lf2)
        parts = []
        prev = (torch.zeros(2, 6, 1), torch.zeros(2, 1), torch.zeros(2, 1), torch.zeros(2, 1))
        for t in range(0, 16, 4):
            parts.append(gate_hidden(h2[..., t : t + 4], f2[:, t : t + 4], l2[:, t : t + 4], prev=prev, loud_fast=lf2[:, t : t + 4]))
            prev = (h2[..., t + 3 : t + 4], f2[:, t + 3 : t + 4], l2[:, t + 3 : t + 4], lf2[:, t + 3 : t + 4])
        self.assertTrue(torch.allclose(torch.cat(parts, -1), whole))

    def test_decoder_applies_it_after_the_blocks(self):
        cfg = dict(channels=32, dim=24, bands=4, glide="next", exc="bandlimit", content_hz=100)
        torch.manual_seed(2)
        plain, gated = Decoder(1, **cfg, smooth_in="p").eval(), Decoder(1, **cfg, smooth_in="pg").eval()
        gated.load_state_dict(plain.state_dict())
        T = 12
        content = torch.randn(1, T, 768)
        f0 = torch.full((1, T), 120.0)
        loud = torch.tensor([[-30.0] * 5 + [-32.8, -42.0, -39.1] + [-30.0] * 4])
        loud_fast = torch.tensor([[-30.0] * 5 + [-39.5, -47.0, -36.5] + [-30.0] * 4])
        spk = torch.zeros(1, dtype=torch.long)
        with torch.no_grad():
            h0, _ = plain.features(content, f0, loud, spk)
            h1, _ = gated.features(content, f0, loud, spk)
            h2, _ = gated.features(content, f0, loud, spk, loud_fast=loud_fast)
        self.assertTrue(torch.allclose(h1, gate_hidden(h0, f0, loud)))
        self.assertTrue(torch.allclose(h2, gate_hidden(h0, f0, loud, loud_fast=loud_fast)))


class HSmoothPenaltyTest(unittest.TestCase):
    def test_flutter_on_steady_vowels_costs_and_scaling_h_does_not_help(self):
        from causalvc.decoder.train import h_smooth_penalty

        T = 40
        f0 = torch.full((1, T), 220.0)
        loud = torch.full((1, T), -25.0)
        ramp = torch.linspace(0, 1, T)[None, None].repeat(1, 8, 1)  # slow movement: no second difference
        self.assertLess(h_smooth_penalty(ramp, f0, loud).item(), 1e-6)
        torch.manual_seed(0)
        flutter = ramp + 0.2 * torch.randn(1, 8, T)
        p = h_smooth_penalty(flutter, f0, loud)
        self.assertGreater(p.item(), 0.1)
        self.assertAlmostEqual(h_smooth_penalty(10.0 * flutter, f0, loud).item(), p.item(), places=4)
        self.assertEqual(h_smooth_penalty(flutter, torch.zeros(1, T), loud).item(), 0.0)  # unvoiced: free
        wild = flutter.clone()
        wild[..., :10] *= 50.0  # swinging h wider outside the held vowel doesn't buy anything
        f0w = f0.clone()
        f0w[:, :10] = 0.0
        self.assertGreaterEqual(h_smooth_penalty(wild, f0w, loud).item(), 0.5 * h_smooth_penalty(flutter, f0w, loud).item())
        jumpy = loud.clone()
        jumpy[:, ::2] -= 6.0  # loudness steps of 6 dB every frame: not a held vowel
        self.assertEqual(h_smooth_penalty(flutter, f0, jumpy).item(), 0.0)


if __name__ == "__main__":
    unittest.main()
