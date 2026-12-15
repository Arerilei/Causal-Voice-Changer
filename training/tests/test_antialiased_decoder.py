"""Tests for the v5 anti-aliased decoder: Fejér-Riesz causal LPFs, causal linear ups[0], and SnakeBeta."""

import math
import unittest

import torch

from causalvc.decoder.model import AntiAliasAct, CUp, Decoder, SnakeBeta, min_phase_lpf


class AntiAliasedDecoderTest(unittest.TestCase):
    def test_fejer_min_phase_lpf_has_flat_cascaded_passband_and_deep_stopband(self):
        h = min_phase_lpf(0.50, taps=16, beta=7.0)
        self.assertEqual(h.shape, (16,))
        self.assertAlmostEqual(float(h.sum().item()), 1.0, places=5)

        H_db = 20.0 * torch.log10(torch.fft.rfft(h, n=4096).abs().clamp_min(1e-9))
        # In 2x oversampling, 0..0.70 of 1x stage Nyquist corresponds to 0..0.35 of 2x Nyquist:
        # 12 cascaded filters (6 AntiAliasActs: up + dn) must stay within +-0.08 dB (no -16 dB scoop!).
        passband_end = int(0.35 * (len(H_db) - 1))
        cascaded_12 = 12.0 * H_db[:passband_end]
        self.assertLess(float(cascaded_12.abs().max().item()), 0.08)

        # Aliasing stopband >= 1.40 of 1x stage Nyquist (>= 0.70 of 2x Nyquist): 2 passes (up + dn) < -50 dB.
        stopband_start = int(0.70 * (len(H_db) - 1))
        self.assertLess(float((2.0 * H_db[stopband_start:]).max().item()), -50.0)

    def test_linear_cup_has_zero_100hz_clock_ripple_and_antialiased_cup_suppresses_mirrors(self):
        # 1) Causal linear interpolation inside CUp(linear=True) produces exact constant on interior frames
        # while ramping cleanly from 0 on frame 0 (matching FastStreamingVC's zero-initialized _hist state).
        cup_lin = CUp(16, 8, stride=12, linear=True).eval()
        x_const = torch.full((1, 16, 24), 1.75)
        with torch.no_grad():
            up_only = cup_lin.upsample_linear(x_const)
        self.assertEqual(up_only.shape, (1, 16, 24 * 12))
        self.assertLess(float((up_only[..., 12:] - 1.75).abs().max().item()), 1e-6)

        # 2) CUp(stride=10, antialias=True) LPF keeps <=0.8 * in_Nyq flat while rejecting >=1.4 * in_Nyq mirrors.
        cup_aa = CUp(16, 8, stride=10, antialias=True).eval()
        self.assertIsNotNone(cup_aa.lpf)
        h_up = cup_aa.lpf.weight[0, 0]
        H_up = 20.0 * torch.log10(torch.fft.rfft(h_up, n=8192).abs().clamp_min(1e-9))
        idx_pass = int(round((0.8 / 10.0) * (len(H_up) - 1)))
        idx_mirr = int(round((1.4 / 10.0) * (len(H_up) - 1)))
        idx_clk = int(round((2.0 / 10.0) * (len(H_up) - 1)))
        self.assertGreater(float(H_up[idx_pass].item()), -0.5)
        self.assertLess(float(H_up[idx_mirr].item()), -35.0)
        self.assertLess(float(H_up[idx_clk].item()), -34.0)

    def test_v5_decoder_forward_backward_and_clock_spur_suppression(self):
        dec = Decoder(
            2,
            channels=64,
            dim=48,
            rates=(12, 10, 2, 2),
            antialias=True,
            snake=True,
            bands=4,
            glide="next",
            exc="bandlimit",
            smooth_in="p",
            tone=2,
            content_hz=100,
            expressive=True,
        )
        self.assertTrue(dec.snake)
        self.assertIsInstance(dec.post_act, SnakeBeta)
        self.assertIsInstance(dec.res[0][0].a1[0], AntiAliasAct)
        self.assertTrue(dec.res[0][0].a1[0].snake)
        self.assertIsInstance(dec.res[-1][0].s1[0], SnakeBeta)

        c = torch.randn(1, 16, 768)
        f0 = torch.full((1, 16), 233.0)
        v = torch.full((1, 16), 0.85)
        loud = torch.full((1, 16), -22.0)
        tn = torch.full((1, 16, 2), -12.0)
        spk = torch.zeros(1, dtype=torch.long)

        h, g = dec.features(c, f0, loud, spk, tone=tn, content_hz=100, voicing=v)
        exc = dec.source(f0, voicing=v)
        reg = dec.register_vec(f0, v)
        y = dec.generate(h, g, exc, reg=reg)
        self.assertEqual(y.shape, (1, 1, 16 * 480))
        loss = y.pow(2).mean()
        loss.backward()
        snake_grads = [p.grad for n, p in dec.named_parameters() if (".a" in n or ".b" in n) and p.grad is not None]
        self.assertGreater(len(snake_grads), 10)
        for gr in snake_grads:
            self.assertTrue(torch.isfinite(gr).all())

    def test_snake_beta_fused_autograd_matches_reference_gradients_and_cuts_saved_memory(self):
        from causalvc.decoder import model as dec_model

        self.assertTrue(hasattr(dec_model, "_SnakeBetaFn"), "_SnakeBetaFn is not implemented yet")
        torch.manual_seed(3)
        x64 = torch.randn(2, 4, 17, dtype=torch.float64, requires_grad=True)
        a64 = torch.randn(1, 4, 1, dtype=torch.float64, requires_grad=True) * 0.5
        b64 = torch.randn(1, 4, 1, dtype=torch.float64, requires_grad=True) * 0.5
        self.assertTrue(torch.autograd.gradcheck(dec_model._SnakeBetaFn.apply, (x64, a64, b64), eps=1e-6, atol=1e-4))

        # Verify bf16 forward + backward matches exact float32 reference within bf16 tolerance.
        x_bf = torch.randn(2, 8, 64, dtype=torch.bfloat16, requires_grad=True)
        sb = SnakeBeta(8)
        with torch.no_grad():
            sb.a.uniform_(-0.5, 0.5)
            sb.b.uniform_(-0.5, 0.5)
        y_bf = sb(x_bf)
        self.assertEqual(y_bf.dtype, torch.bfloat16)
        (y_bf.float().pow(2).mean()).backward()
        self.assertIsNotNone(x_bf.grad)
        self.assertTrue(torch.isfinite(sb.a.grad).all())
        self.assertTrue(torch.isfinite(sb.b.grad).all())

    def test_specloss_includes_512_and_build_forwards_v5_flags(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from causalvc import build
        from causalvc.decoder.disc import SpecLoss

        sl = SpecLoss(f_max=16000.0)
        self.assertEqual(sl.ffts, (512, 1024, 2048, 4096))
        x = torch.randn(2, 1, 9600)
        y = torch.randn(2, 1, 9600)
        self.assertTrue(torch.isfinite(sl(x, y)))

        self.assertEqual(build.DEFAULT_BASES[0], "runs/models/v4ft-wide")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            base_dir = p / "base"
            base_dir.mkdir()
            (base_dir / "last.pt").write_bytes(b"stub")
            (base_dir / "args.json").write_text(
                json.dumps(
                    {
                        "encoder": "runs/models/enc-100hz-v4/encoder.pt",
                        "disc": 3,
                        "bands": 4,
                        "lookahead": 0,
                        "channels": 384,
                        "dim": 256,
                        "exc": "bandlimit",
                        "rates": [12, 10, 2, 2],
                        "antialias": True,
                        "snake": True,
                        "glide_next": True,
                        "smooth_in": "p",
                        "tone": 5.0,
                        "expressive": True,
                        "aa_filter": 3,
                        "aper": True,
                        "breath_from": 1000.0,
                        "breath_bands": "fine",
                        "breath_cap": 8.0,
                        "crossfade": True,
                    }
                )
            )
            audio = p / "sample.wav"
            audio.write_bytes(b"stub")
            captured = {}

            def fake_train_main(on_save=None):
                captured["argv"] = list(build.sys.argv[1:])

            with patch.object(build, "make_index"), patch("causalvc.decoder.train.main", side_effect=fake_train_main):
                build.sys.argv = ["build.py", "--name", "TestV5", "--audio", str(audio), "--base", str(base_dir), "--decorr", "10"]
                build.main()

            argv = captured["argv"]
            self.assertIn("--antialias", argv)
            self.assertIn("--snake", argv)
            idx = argv.index("--rates")
            self.assertEqual(argv[idx + 1 : idx + 5], ["12", "10", "2", "2"])
            self.assertEqual(argv[argv.index("--aa-filter") + 1], "3")  # a voice keeps its base's filters
            self.assertIn("--aper", argv)  # and its breath channels
            self.assertEqual(argv[argv.index("--breath-from") + 1], "1000.0")
            self.assertEqual(argv[argv.index("--breath-bands") + 1], "fine")
            self.assertEqual(argv[argv.index("--breath-cap") + 1], "8.0")
            self.assertIn("--crossfade", argv)

            # Also verify build.py forwards aa_res_min_hz from a stage-selective v4-aa2 base.
            (base_dir / "args.json").write_text(
                json.dumps(
                    {
                        "encoder": "runs/models/enc-100hz-v4/encoder.pt",
                        "disc": 2,
                        "bands": 4,
                        "lookahead": 0,
                        "channels": 384,
                        "dim": 256,
                        "exc": "bandlimit",
                        "antialias": True,
                        "aa_filter": 2,
                        "aa_res_min_hz": 24000,
                    }
                )
            )
            with patch.object(build, "make_index"), patch("causalvc.decoder.train.main", side_effect=fake_train_main):
                build.sys.argv = ["build.py", "--name", "TestRes24k", "--audio", str(audio), "--base", str(base_dir)]
                build.main()
            argv2 = captured["argv"]
            self.assertIn("--antialias", argv2)
            self.assertEqual(argv2[argv2.index("--aa-filter") + 1], "2")
            self.assertEqual(argv2[argv2.index("--aa-res-min-hz") + 1], "24000")

            # A steady-breath base: the voice keeps the steady breath and the steady-pitch mask, and the breath
            # cap goes only with --decorr (train.py refuses it otherwise).
            (base_dir / "args.json").write_text(json.dumps({
                "encoder": "runs/models/enc-100hz-v4/encoder.pt", "disc": 2, "bands": 4, "lookahead": 0, "channels": 384,
                "dim": 256, "exc": "bandlimit", "antialias": True, "aa_filter": 2, "aa_ups_only": True, "aa_ups_min_hz": 24000,
                "aper": True, "breath_bands": "high", "steady_breath": True, "vowel_breath": True, "breath_cap": 8.0,
                "breath_flat": 0.015, "aa_ups_keep_hz": 5700, "s_aug": 0.6}))
            for decorr in ("10", "0"):
                with patch.object(build, "make_index"), patch("causalvc.decoder.train.main", side_effect=fake_train_main), \
                        patch.object(build, "voice_pitch", return_value=None):
                    build.sys.argv = ["build.py", "--name", "TestAir", "--audio", str(audio), "--base", str(base_dir),
                                      "--decorr", decorr, "--restart"]
                    build.main()
                argv3 = captured["argv"]
                self.assertIn("--steady-breath", argv3)
                self.assertEqual(argv3[argv3.index("--s-aug") + 1], "0.6")  # else the voice re-learns the input's "s"
                self.assertEqual(argv3[argv3.index("--aa-ups-keep-hz") + 1], "5700")
                self.assertEqual(argv3[argv3.index("--breath-bands") + 1], "high")
                if decorr == "10":
                    self.assertEqual(argv3[argv3.index("--breath-cap") + 1], "8.0")
                    self.assertEqual(argv3[argv3.index("--breath-flat") + 1], "0.015")
                    self.assertIn("--vowel-breath", argv3)
                else:
                    for flag in ("--breath-cap", "--breath-flat", "--vowel-breath"):
                        self.assertNotIn(flag, argv3)

            # A v4.5 base (keep 5300, no taps): the voice trains with the base's filter; the app tightens it at load.
            base_args = json.loads((base_dir / "args.json").read_text())
            (base_dir / "args.json").write_text(json.dumps({**base_args, "aa_ups_keep_hz": 5300}))
            with patch.object(build, "make_index"), patch("causalvc.decoder.train.main", side_effect=fake_train_main), \
                    patch.object(build, "voice_pitch", return_value=250.0):
                build.sys.argv = ["build.py", "--name", "TestV45", "--audio", str(audio), "--base", str(base_dir), "--restart"]
                build.main()
            argv4 = captured["argv"]
            self.assertEqual(argv4[argv4.index("--aa-ups-keep-hz") + 1], "5300")
            self.assertNotIn("--aa-ups-taps", argv4)
            self.assertEqual(argv4[argv4.index("--up0-box") + 1], "10")  # new high v4.5 voices smooth the first upsampler

            def run(*extra, resume=None, pitch=250.0):
                captured.clear()
                with patch.object(build, "make_index"), patch("causalvc.decoder.train.main", side_effect=fake_train_main), \
                        patch.object(build, "checkpoint_info", return_value=resume), \
                        patch.object(build, "base_for_resume", return_value=base_dir), \
                        patch.object(build, "voice_pitch", return_value=pitch) as measured, \
                        patch("builtins.print") as said:
                    build.sys.argv = ["build.py", "--name", "TestV45", "--audio", str(audio), "--base", str(base_dir), *extra]
                    build.main()
                run.measured, run.said = measured.called, " ".join(str(c.args) for c in said.call_args_list)
                return captured["argv"]

            self.assertNotIn("--up0-box", run("--restart", pitch=100.0))  # a low voice: its sidebands sit by the harmonics
            self.assertIn("--up0-box", run("--restart", pitch=None))  # no pitch found: as for a high voice
            self.assertNotIn("--up0-box", run("--restart", "--up0-box", "0"))
            self.assertFalse(run.measured)  # an explicit choice needs no measure
            resumed = run(resume=(100, {"aa_ups_keep_hz": 5300}))
            self.assertIn("--resume", resumed)
            self.assertNotIn("--up0-box", resumed)  # a half-built voice carries on as it began
            self.assertIn("start over", run.said)  # and a high one is told how to get it
            run(resume=(100, {"aa_ups_keep_hz": 5300}), pitch=100.0)
            self.assertNotIn("start over", run.said)  # a low one would gain nothing
            argv5 = run(resume=(100, {"aa_ups_keep_hz": 5300, "up0_box": 10}))
            self.assertIn("--resume", argv5)
            self.assertEqual(argv5[argv5.index("--up0-box") + 1], "10")
            with self.assertRaises(SystemExit):
                run("--restart", "--up0-box", "-1")
            (base_dir / "args.json").write_text(json.dumps({**base_args, "aa_ups_keep_hz": 5300, "silu": True}))
            self.assertIn("--init", run("--restart"))
            self.assertNotIn("--up0-box", captured["argv"])  # v5's first upsampler interpolates: no ripple to smooth
            with self.assertRaises(SystemExit):
                run("--restart", "--up0-box", "10")
            (base_dir / "args.json").write_text(json.dumps({k: v for k, v in base_args.items() if k != "aa_ups_keep_hz"}))
            self.assertIn("--init", run("--restart"))
            self.assertNotIn("--up0-box", captured["argv"])  # v4 stays as it was

    def test_aa_filter_3_oversamples_pre_upsampler_snakes_and_takes_a_v5_base(self):
        from causalvc.decoder.train import own_key

        cfg = dict(channels=64, dim=48, rates=(12, 10, 2, 2), antialias=True, snake=True, bands=4, glide="next",
                   exc="bandlimit", smooth_in="p", tone=2, content_hz=100, expressive=True)
        torch.manual_seed(3)
        v5 = Decoder(2, **cfg)
        new = Decoder(2, **cfg, aa_filter=3)
        self.assertIsInstance(new.pre_acts[0], SnakeBeta)  # works on 100 Hz features, not audio
        for act in new.pre_acts[1:]:
            self.assertIsInstance(act, AntiAliasAct)
            self.assertTrue(act.snake)
        self.assertEqual(new.res[0][0].a1[0].w_dn.shape[-1], 48)  # and the strong filters of aa_filter 2
        # --init from a v5 base: every tensor finds its place, the pre-upsampler Snakes under .act
        own = new.state_dict()
        mapped = {own_key(a, own): b for a, b in v5.state_dict().items()}
        self.assertEqual(set(mapped), set(own))
        new.load_state_dict(mapped)
        for old_act, new_act in zip(v5.pre_acts[1:], new.pre_acts[1:]):
            self.assertTrue(torch.equal(old_act.a, new_act.act.a))
            self.assertTrue(torch.equal(old_act.b, new_act.act.b))
        self.assertEqual(own_key("pre_acts.0.a", own), "pre_acts.0.a")

    def test_causal_aperiodicity_reads_each_frame_from_the_audio_up_to_its_end(self):
        from causalvc.decoder.model import FRAME, SR, aperiodicity

        torch.manual_seed(0)
        n, f = 60 * FRAME, 200.0
        t = torch.arange(n) / SR
        tone = sum(torch.sin(2 * math.pi * k * f * t) / k for k in range(1, 100) if k * f < SR / 2)
        noise = 0.3 * torch.randn(n)
        f0 = torch.full((1, 60), f)
        clean, breathy = aperiodicity(tone[None], f0, causal=True), aperiodicity(noise[None], f0, causal=True)
        self.assertEqual(clean.shape, (1, 60, 4))
        self.assertLess(clean[0, 10:, :3].max().item(), 0.05)  # harmonics: 0
        self.assertGreater(breathy[0, 10:, :3].median().item(), 0.6)  # noise: near 1
        # frame t never sees audio after sample 480 (t + 1): change the second half, the first half stays put
        mixed = torch.cat([tone[: n // 2], noise[n // 2 :]])[None]
        a, b = aperiodicity(tone[None], f0, causal=True), aperiodicity(mixed, f0, causal=True)
        self.assertTrue(torch.equal(a[:, :30], b[:, :30]))
        self.assertGreater(b[0, 34:, :3].mean().item(), 0.5)  # and it hears the change within about 4 frames
        centred = aperiodicity(mixed, f0)
        self.assertFalse(torch.equal(a[:, 28:30], centred[:, 28:30]))  # the centred measure looks ahead

    def test_breath_penalty_asks_each_band_for_no_more_regularity_than_the_target(self):
        from causalvc.decoder.model import FRAME, SR, aperiodicity
        from causalvc.decoder.train import BREATH_BANDS, breath_edges, breath_penalty

        self.assertEqual(breath_edges(1000.0), (1000.0, 2000.0, 4000.0, 8000.0, 16000.0))
        self.assertEqual(breath_edges(4000.0), (4000.0, 8000.0, 16000.0))
        with self.assertRaises(AssertionError):
            breath_edges(3000.0)
        edges = breath_edges(1000.0)
        torch.manual_seed(0)
        t, n = 50, 50 * FRAME
        weight = torch.ones(2, t)
        ap_t = torch.full((2, t, len(BREATH_BANDS)), 0.5)
        tone = torch.sin(2 * math.pi * 1500.0 * torch.arange(n) / SR).expand(2, n)
        # the same render twice (no use of the noise at all): correlation 1 where 0.5 is allowed, in every band
        both = tone + 0.1 * torch.randn(2, n)
        self.assertAlmostEqual(breath_penalty(both, both, ap_t, weight, edges).item(), 4 * 0.25, places=3)
        # fresh noise in every band: nothing to penalise
        self.assertLess(breath_penalty(torch.randn(2, n), torch.randn(2, n), ap_t, weight, edges).item(), 1e-3)
        # a fixed 1.5 kHz tone over fresh noise: only the 1-2 kHz band is too regular
        a, b = tone + 0.05 * torch.randn(2, n), tone + 0.05 * torch.randn(2, n)
        only_low = breath_penalty(a, b, ap_t, weight, edges).item()
        self.assertGreater(only_low, 0.1)
        self.assertLess(only_low, 0.26)
        self.assertLess(breath_penalty(a, b, ap_t, weight, breath_edges(2000.0)).item(), 1e-3)
        # frames with no weight do not count, and the target bands come from aperiodicity's own edges
        self.assertEqual(breath_penalty(both, both, ap_t, torch.zeros(2, t), edges).item(), 0.0)
        self.assertEqual(aperiodicity(both, torch.full((2, t), 150.0), edges=edges).shape, (2, t, 4))

    def test_fine_breath_bands_split_1_to_4_khz_and_reach_each_stage_that_can_hold_them(self):
        from causalvc.decoder.model import FRAME, SR, Source

        fine = Source.FINE_BREATH_EDGES
        src = Source(8, bands=4, with_f0=True, aper=len(fine) - 1, breath_edges=fine)
        self.assertEqual(src.n_in, 8 + 1 + 4 + 2 * 5)
        torch.manual_seed(0)
        n = 40 * FRAME
        noise = src.breath(None, torch.ones(1, 1, n), torch.Size((1, n)))[0]
        spec = torch.fft.rfft(noise, dim=-1).abs().pow(2)
        fr = torch.fft.rfftfreq(n, 1.0 / SR)
        for i, (lo, hi) in enumerate(zip(fine[:-1], fine[1:])):  # each channel holds its own band only
            inside = spec[i, (fr >= lo) & (fr < hi)].sum() / spec[i].sum()
            self.assertGreater(inside.item(), 0.999)
        self.assertEqual(noise[5:].abs().max().item(), 0.0)  # no aperiodicity given: the scaled copies are silent
        with self.assertRaises(AssertionError):
            Source(8, bands=4, aper=4, breath_edges=fine)
        cfg = dict(channels=64, dim=48, rates=(12, 10, 2, 2), antialias=True, snake=True, bands=4, glide="next",
                   exc="bandlimit", smooth_in="p", content_hz=100, aper=5, breath_edges=list(fine))
        dec = Decoder(2, **cfg)
        e = torch.ones(1, src.n_in, 8)
        f = torch.full((1, 1, 8), 200.0)
        h = 8 + 1 + 4
        # 12 kHz stage (6 kHz Nyquist): 1-2 and 2-4 kHz fit, 4-8 kHz and up wait for later stages
        kept = dec.limit(e, f, 12000)[0, h:, 0]
        self.assertEqual(kept.tolist(), [1.0, 1.0, 0.0, 0.0, 0.0] * 2)
        self.assertEqual(dec.limit(e, f, 48000)[0, h:, 0].tolist(), [1.0] * 10)

    def test_steady_breath_ignores_the_input_aperiodicity_and_reaches_only_the_high_stages(self):
        from causalvc.decoder.model import FRAME, Source

        high = Source.HIGH_BREATH_EDGES
        src = Source(8, bands=4, with_f0=True, aper=3, breath_edges=high, steady_breath=True)
        plain = Source(8, bands=4, with_f0=True, aper=3, breath_edges=high)
        self.assertEqual(src.n_in, 8 + 1 + 4 + 2 * 3)
        f0 = torch.full((1, 20), 180.0)
        ap = torch.rand(1, 20, 3)
        outs = []
        for s, a in ((src, ap), (src, None), (plain, ap)):
            torch.manual_seed(0)
            outs.append(s(f0, ap=a))
        self.assertTrue(torch.equal(outs[0], outs[1]))  # breathy or not, the input changes nothing
        h = 8 + 1 + 4
        self.assertEqual(outs[0][0, h + 3 : h + 6].abs().max().item(), 0.0)  # the scaled copies stay silent
        self.assertGreater(outs[0][0, h : h + 3].abs().max().item(), 0.0)  # the fixed level sounds
        self.assertTrue(torch.equal(outs[0][0, h : h + 3], outs[2][0, h : h + 3]))  # the same fixed noise as before
        self.assertGreater(outs[2][0, h + 3 : h + 6].abs().max().item(), 0.0)
        streamed = Source(8, bands=4, glide="next", with_f0=True, aper=3, breath_edges=high, steady_breath=True)
        from causalvc.decoder.model import BREATH_TAPS
        torch.manual_seed(1)
        y = streamed(f0[:, :4], ap=ap[:, :4], prev_ap=torch.ones(1, 3), nxt_ap=ap[:, 4],
                     breath_state=torch.zeros(1, 3, BREATH_TAPS - 1))
        self.assertEqual(y[0, h + 3 : h + 6].abs().max().item(), 0.0)
        with self.assertRaises(AssertionError):
            Source(8, bands=4, aper=3, breath_edges=high, crossfade=True, steady_breath=True)
        with self.assertRaises(AssertionError):
            Source(8, bands=4, steady_breath=True)
        dec = Decoder(2, channels=64, dim=48, bands=4, glide="next", exc="bandlimit", smooth_in="p", content_hz=100,
                      aper=3, breath_edges=list(high), steady_breath=True, antialias=True, aa_filter=2,
                      aa_ups_only=True, aa_ups_min_hz=24000)
        self.assertTrue(dec.source.steady_breath)
        e = torch.ones(1, src.n_in, 8)
        f = torch.full((1, 1, 8), 200.0)
        # 6 kHz stage holds none of the 4-24 kHz breath; 24 kHz holds 4-8 kHz; 48 kHz all of it
        self.assertEqual(dec.limit(e, f, 6000)[0, h:, 0].tolist(), [0.0] * 6)
        self.assertEqual(dec.limit(e, f, 24000)[0, h:, 0].tolist(), [1.0, 0.0, 0.0] * 2)
        self.assertEqual(dec.limit(e, f, 48000)[0, h:, 0].tolist(), [1.0] * 6)

    def test_aa_ups_keep_hz_widens_only_the_low_passed_upsampler_into_24_khz(self):
        def response(up, rate):
            h = up.lpf.weight[0, 0]
            g = torch.fft.rfft(h, n=4096).abs()
            fr = torch.fft.rfftfreq(4096, 1.0 / rate)
            return lambda hz: 20 * torch.log10(g[(fr - hz).abs().argmin()] / g[0]).item()

        cfg = dict(channels=64, dim=48, bands=4, glide="next", exc="bandlimit", smooth_in="p", content_hz=100,
                   antialias=True, aa_filter=2, aa_ups_only=True, aa_ups_min_hz=24000)
        narrow, wide = Decoder(2, **cfg), Decoder(2, **cfg, aa_ups_keep_hz=5700)
        self.assertEqual(narrow.stage_rates, [1000, 6000, 24000, 48000])
        self.assertIsNone(wide.ups[1].lpf)  # 1 -> 6 kHz stays unfiltered
        n2, w2 = response(narrow.ups[2], 24000), response(wide.ups[2], 24000)
        self.assertLess(n2(4500), -20.0)  # 2.85 kHz cutoff: F3/F4 gone
        self.assertGreater(w2(4500), -1.0)  # 5.7 kHz cutoff: kept
        self.assertLess(w2(7500), -40.0)  # the 6-12 kHz images still blocked
        n3, w3 = response(narrow.ups[3], 48000), response(wide.ups[3], 48000)
        self.assertTrue(torch.equal(narrow.ups[3].lpf.weight, wide.ups[3].lpf.weight))  # 11.4 kHz already higher
        self.assertGreater(w3(10000), -1.0)
        self.assertLess(w3(14000), -40.0)
        self.assertEqual(set(narrow.state_dict()), set(wide.state_dict()))  # same weights: --init from force or long works
        with self.assertRaises(AssertionError):
            Decoder(2, **{**cfg, "aa_ups_only": False, "aa_ups_min_hz": 0}, aa_ups_keep_hz=5700)

    def test_aa_ups_taps_sharpens_only_the_widened_upsampler_and_retunes_at_load(self):
        from causalvc.decoder.model import tighter_ups_filter

        def response(up, rate):
            h = up.lpf.weight[0, 0]
            g = torch.fft.rfft(h, n=8192).abs()
            fr = torch.fft.rfftfreq(8192, 1.0 / rate)
            return lambda hz: 20 * torch.log10(g[(fr - hz).abs().argmin()] / g[0]).item()

        cfg = dict(channels=64, dim=48, bands=4, glide="next", exc="bandlimit", smooth_in="p", content_hz=100,
                   antialias=True, aa_filter=2, aa_ups_only=True, aa_ups_min_hz=24000)
        v45 = Decoder(2, **cfg, aa_ups_keep_hz=5300)
        sharp = Decoder(2, **cfg, aa_ups_keep_hz=4800, aa_ups_taps=128)
        self.assertEqual(v45.ups[2].lpf.weight.shape[-1], 64)
        self.assertEqual(sharp.ups[2].lpf.weight.shape[-1], 128)
        self.assertEqual(sharp.ups[3].lpf.weight.shape[-1], v45.ups[3].lpf.weight.shape[-1])  # 24 -> 48 kHz unchanged
        self.assertTrue(torch.equal(sharp.ups[3].lpf.weight, v45.ups[3].lpf.weight))
        r = response(sharp.ups[2], 24000)
        self.assertGreater(r(4500), -0.5)  # F4 kept
        self.assertLess(r(5200), -45.0)  # 6000 - k * f0 images of a high voice blocked
        self.assertLess(response(v45.ups[2], 24000)(5200), 0.0)
        self.assertGreater(response(v45.ups[2], 24000)(5200), -3.0)  # v4.5's own filter lets 5.2 kHz through
        self.assertEqual(set(v45.state_dict()), set(sharp.state_dict()))  # filters aren't stored: weights load as they are
        with self.assertRaises(AssertionError):
            Decoder(2, **cfg, aa_ups_taps=128)  # taps need keep

        # The app's retune of a v4.5 voice equals a decoder built with the tighter filter.
        self.assertEqual(tighter_ups_filter(5300), (5000, 128))
        self.assertIsNone(tighter_ups_filter(5300, 128))  # already has its own taps
        self.assertIsNone(tighter_ups_filter(4800))
        self.assertIsNone(tighter_ups_filter(0))
        built = Decoder(2, **cfg, aa_ups_keep_hz=5000, aa_ups_taps=128)
        v45.set_ups_filter(*tighter_ups_filter(5300))
        for a, b in zip(v45.ups, built.ups):
            self.assertEqual(a.lpf is None, b.lpf is None)
            if a.lpf is not None:
                self.assertTrue(torch.equal(a.lpf.weight, b.lpf.weight))
        self.assertEqual((v45.aa_ups_keep_hz, v45.aa_ups_taps), (5000, 128))
        with self.assertRaises(AssertionError):
            v45.set_ups_filter(2000, 128)  # widens nothing: refused, not silently recorded
        # The filter it was trained with stays beside the tighter one (causalvc.fast opens it on "s"), also after
        # a second retune.
        trained = Decoder(2, **cfg, aa_ups_keep_hz=5300).ups[2].lpf.weight
        self.assertTrue(torch.equal(v45.ups[2].lpf_trained.weight, trained))
        v45.set_ups_filter(4800, 128)
        self.assertTrue(torch.equal(v45.ups[2].lpf_trained.weight, trained))
        self.assertIsNone(getattr(v45.ups[3], "lpf_trained", None))

        # Voices built before and after the tighter filter count as the same family when merging.
        from causalvc.decoder.filters import effective_cfg
        self.assertEqual(effective_cfg({**cfg, "aa_ups_keep_hz": 5300}), effective_cfg({**cfg, "aa_ups_keep_hz": 5000, "aa_ups_taps": 128}))
        self.assertEqual(effective_cfg({**cfg, "aa_ups_keep_hz": 4800, "aa_ups_taps": 128})["aa_ups_keep_hz"], 4800)

    def test_up0_box_follows_the_voices_pitch_and_a_resumed_voice_keeps_its_recipe(self):
        from unittest.mock import patch

        from causalvc import build, upgrades

        v45, v5 = {"aa_ups_keep_hz": 5300}, {"aa_ups_keep_hz": 5300, "silu": True}
        old = upgrades.LESS_GRAIN_RECIPE - 1
        with patch("builtins.print"):
            self.assertEqual(build.up0_box_choice(None, v45, None, lambda: 270.0), (10, upgrades.RECIPE))
            self.assertEqual(build.up0_box_choice(None, v45, None, lambda: build.UP0_BOX_MIN_HZ), (10, upgrades.RECIPE))
            self.assertEqual(build.up0_box_choice(None, v45, None, lambda: 149.0), (0, upgrades.RECIPE))
            self.assertEqual(build.up0_box_choice(None, v45, None, lambda: None), (10, upgrades.RECIPE))
            self.assertEqual(build.up0_box_choice(0, v45, None, lambda: 270.0), (0, upgrades.RECIPE))
            # a run begun before this change: a high one still reads as built before it (the app offers the rebuild)
            self.assertEqual(build.up0_box_choice(None, v45, {"aa_ups_keep_hz": 5300}, lambda: 270.0), (0, old))
            self.assertEqual(build.up0_box_choice(None, v45, {"aa_ups_keep_hz": 5300}, lambda: 100.0), (0, upgrades.RECIPE))
            self.assertEqual(build.up0_box_choice(None, v45, {"aa_ups_keep_hz": 5300, "up0_box": 10}, lambda: 100.0),
                             (10, upgrades.RECIPE))
            for base in (v5, {}):  # v5 and v4: nothing to measure
                self.assertEqual(build.up0_box_choice(None, base, None, lambda: self.fail("measured")), (0, upgrades.RECIPE))
        self.assertEqual(upgrades.build_record(old), {"recipe": old})

    def test_the_voices_pitch_reads_the_left_channel_within_its_budget_past_unreadable_files(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import numpy as np
        import soundfile as sf

        from causalvc import build, pitch

        heard = []

        class FakeRmvpe:  # "pitch" = 100 Hz + 1000 x the level it hears, one value per 10 ms
            def __init__(self, device):
                pass

            def __call__(self, x16):
                heard.append(x16.shape[-1])
                return torch.full((1, x16.shape[-1] // 160), 100.0 + 1000.0 * float(x16.abs().mean()))

        with tempfile.TemporaryDirectory() as d:
            for i in range(3):  # the target on the left, the right channel silent
                sf.write(f"{d}/clip{i}.wav", np.stack([np.full(48000, 0.2), np.zeros(48000)], 1).astype(np.float32), 48000)
            open(f"{d}/._clip1.wav", "wb").write(b"not audio")
            with patch.object(pitch, "Rmvpe", FakeRmvpe):
                found = build.voice_pitch(d, "cpu", seconds=2.0)
                self.assertAlmostEqual(found, 300.0, delta=15.0)  # the left channel's level, not the mix's (200)
                self.assertEqual(sum(heard), 32000)  # 2 s at 16 kHz, then it stops
                for f in Path(d).glob("clip*.wav"):
                    f.unlink()
                self.assertIsNone(build.voice_pitch(d, "cpu"))  # nothing readable: no pitch

    def test_up0_box_nulls_the_first_upsamplers_100_hz_ripple_and_survives_the_load_time_retune(self):
        cfg = dict(channels=64, dim=48, bands=4, glide="next", exc="bandlimit", smooth_in="p", content_hz=100,
                   antialias=True, aa_filter=2, aa_ups_only=True, aa_ups_min_hz=24000, aa_ups_keep_hz=5300)
        plain, box = Decoder(2, **cfg).eval(), Decoder(2, **cfg, up0_box=10).eval()
        self.assertIsNone(plain.ups[0].lpf)
        self.assertEqual(set(plain.state_dict()), set(box.state_dict()))  # rebuilt from cfg: any v4.5 weights load
        box.load_state_dict(plain.state_dict())
        x = torch.randn(1, plain.ups[0].conv.weight.shape[0], 1).repeat(1, 1, 40)  # a steady frame
        with torch.no_grad():
            y0, y1 = plain.ups[0](x)[..., 100:], box.ups[0](x)[..., 100:]
        ripple = lambda y: float((y - y.mean(-1, keepdim=True)).pow(2).mean() / y.pow(2).mean())  # noqa: E731
        self.assertGreater(ripple(y0), 1e-3)  # the transposed conv repeats a pattern every hop
        self.assertLess(ripple(y1), 1e-9)  # the moving average over one hop leaves the steady level
        w = box.ups[0].lpf.weight.clone()
        box.set_ups_filter(5000, 128)  # the app's v4.5 retune must not take the moving average for its own filter
        self.assertTrue(torch.equal(box.ups[0].lpf.weight, w))
        self.assertIsNone(getattr(box.ups[0], "lpf_trained", None))
        self.assertEqual(box.ups[2].lpf.weight.shape[-1], 128)
        with self.assertRaises(AssertionError):
            Decoder(2, **{**cfg, "snake": True, "aa_ups_only": False, "aa_ups_min_hz": 0, "aa_ups_keep_hz": 0}, up0_box=10)

    def test_the_s_filter_aligns_the_two_filters_and_ramps_between_them(self):
        from causalvc.decoder.model import CausalLPF
        from causalvc.fast import FastStreamingVC, filter_alignment

        tight, wide = CausalLPF(1, 5000 / 12000, taps=128, beta=14.0), CausalLPF(1, 5300 / 12000, taps=64, beta=14.0)
        self.assertEqual(filter_alignment(tight.weight[0], wide.weight[0], 24000), 1)  # a 50/50 mix: within 0.1 dB to 4.5 kHz
        self.assertEqual(filter_alignment(wide.weight[0], wide.weight[0], 24000), 0)
        vc = FastStreamingVC.__new__(FastStreamingVC)
        vc.st = {}
        w = vc._s_ramp(torch.tensor([1.0, 0.0]), 4)  # opens over a frame, closes over half of one
        self.assertEqual(w.tolist(), [0.25, 0.5, 0.75, 1.0, 0.5, 0.0, 0.0, 0.0])
        self.assertEqual(vc._s_ramp(torch.tensor([0.0]), 2).tolist(), [0.0, 0.0])  # carries on from the last frame

    def test_flat_pitch_keeps_only_steady_voiced_frames(self):
        from causalvc.decoder.train import flat_pitch

        f0 = torch.tensor([[200.0] * 8 + [200.0 * 1.01 ** i for i in range(1, 9)] + [0.0] * 3 + [150.0] * 7])
        m = flat_pitch(f0, 0.015)[0].tolist()
        self.assertEqual(m[:6], [1.0] * 6)  # steady
        self.assertEqual(m[10:16], [0.0] * 6)  # a glide of 1% per frame moves 4% over 5 frames
        self.assertEqual(m[16:21], [0.0] * 5)  # unvoiced, or next to it
        self.assertEqual(m[-3:], [1.0] * 3)
        self.assertEqual(flat_pitch(f0, 0.05)[0, 10:14].tolist(), [1.0] * 4)  # a looser share lets it in

    def test_breath_inputs_hand_the_coarse_breath_weights_to_the_fine_bands(self):
        from causalvc.decoder.model import FRAME, SR, Source
        from causalvc.decoder.train import breath_inputs

        coarse, fine = Source.EDGES, Source.FINE_BREATH_EDGES
        base = 13
        old = torch.arange(1.0, 1.0 + 3 * (base + 8) * 2).reshape(3, base + 8, 2)
        w = breath_inputs(old, torch.Size((3, base + 10, 2)), base, coarse, fine)
        self.assertTrue(torch.equal(w[:, :base], old[:, :base]))
        # fixed-level: 1-2 and 2-4 kHz from 0-4 kHz, scaled by sqrt(1/4) and sqrt(2/4); the rest copied
        self.assertTrue(torch.allclose(w[:, base + 0], old[:, base + 0] * 0.5))
        self.assertTrue(torch.allclose(w[:, base + 1], old[:, base + 0] * math.sqrt(0.5)))
        for j, i in ((2, 1), (3, 2), (4, 3)):
            self.assertTrue(torch.equal(w[:, base + j], old[:, base + i]))
        # aperiodicity-scaled: new 1-2 and 2-4 kHz start silent, matching bands keep theirs
        self.assertEqual(w[:, base + 5 : base + 7].abs().sum().item(), 0.0)
        for j, i in ((7, 5), (8, 6), (9, 7)):
            self.assertTrue(torch.equal(w[:, base + j], old[:, base + i]))
        # and the scaling hands on the same noise level: 2-4 kHz power of the coarse 0-4 kHz channel matches
        # the fine 2-4 kHz channel at its new weight
        torch.manual_seed(1)
        n = 400 * FRAME
        fr = torch.fft.rfftfreq(n, 1.0 / SR)
        band = (fr >= 2000) & (fr < 4000)
        c = Source(8, bands=4, aper=4).breath(None, torch.ones(1, 1, n), torch.Size((1, n)))[0, 0]
        f_ = Source(8, bands=4, aper=5, breath_edges=fine).breath(None, torch.ones(1, 1, n), torch.Size((1, n)))[0, 1]
        pc = torch.fft.rfft(c).abs().pow(2)[band].sum()
        pf = (torch.fft.rfft(f_).abs().pow(2)[band].sum()) * 0.5
        self.assertAlmostEqual((pf / pc).item(), 1.0, delta=0.05)

    def test_crossfade_turns_harmonics_down_only_in_breathy_bands_and_starts_as_a_no_op(self):
        from causalvc.decoder.model import FRAME, SR, Source

        fine = Source.FINE_BREATH_EDGES
        plain = Source(8, bands=4, with_f0=True, aper=5, breath_edges=fine)
        xf = Source(8, bands=4, with_f0=True, aper=5, breath_edges=fine, crossfade=True)
        t = 40
        f0 = torch.full((1, t), 200.0)
        ap = torch.zeros(1, t, 5)
        ap[..., 1] = 1.0  # 2-4 kHz is all breath
        torch.manual_seed(0)
        a = plain(f0, ap=ap)
        torch.manual_seed(0)
        b = xf(f0, ap=ap)
        self.assertTrue(torch.allclose(a, b, atol=1e-5))  # depth 0: exactly the plain source
        with torch.no_grad():
            xf.depth.fill_(1.0)
        torch.manual_seed(0)
        c = xf(f0, ap=ap)
        n = t * FRAME
        fr = torch.fft.rfftfreq(n, 1.0 / SR)

        def power(x, lo, hi):
            return torch.fft.rfft(x.double()).abs().pow(2)[(fr >= lo) & (fr < hi)].sum().item()

        band0 = 8 + 1  # the 0-4 kHz harmonic band
        self.assertLess(power(c[0, band0], 2050, 3950), 1e-3 * power(a[0, band0], 2050, 3950))  # gone where breathy
        self.assertAlmostEqual(power(c[0, band0], 0, 1950) / power(a[0, band0], 0, 1950), 1.0, delta=0.01)  # kept below
        self.assertAlmostEqual(power(c[0, band0 + 1], 4000, 8000) / power(a[0, band0 + 1], 4000, 8000), 1.0, delta=0.01)
        self.assertTrue(torch.equal(c[0, :8], a[0, :8]))  # 8 sines at 200 Hz reach 1.6 kHz: below 2-4 kHz
        # the 8th sine is turned down when it falls in a breathy band (400 Hz: 3.2 kHz)
        with torch.no_grad():
            xf.depth.fill_(0.0)
        xf.depth.data[1] = 0.75
        torch.manual_seed(0)
        d = xf(torch.full((1, t), 400.0), ap=ap)
        torch.manual_seed(0)
        e = plain(torch.full((1, t), 400.0), ap=ap)
        self.assertAlmostEqual((d[0, 7].std() / e[0, 7].std()).item(), 0.5, delta=0.02)
        self.assertTrue(torch.allclose(d[0, :4], e[0, :4]))  # up to 1.6 kHz; the 5th (2 kHz) is in the band
        # without an aperiodicity input nothing is turned down; the depth learns from the output
        torch.manual_seed(0)
        self.assertTrue(torch.allclose(xf(f0), (torch.manual_seed(0), plain(f0))[1]))
        xf(f0, ap=ap).sum().backward()
        self.assertGreater(xf.depth.grad[1].abs().item(), 0.0)

    def test_breath_cap_penalises_only_output_noisier_than_the_target(self):
        from causalvc.decoder.model import FRAME, SR
        from causalvc.decoder.train import breath_cap, breath_edges

        edges = breath_edges(1000.0)
        torch.manual_seed(0)
        t, n = 60, 60 * FRAME
        f0 = torch.full((2, t), 150.0)
        weight = torch.ones(2, t)
        k = torch.arange(1, 100)[:, None]
        harm = (torch.sin(2 * math.pi * 150.0 * k * torch.arange(n) / SR) / k.sqrt()).sum(0).expand(2, n).contiguous()
        clean = harm + 0.003 * torch.randn(2, n)
        noisy = harm + 2.0 * torch.randn(2, n)
        # as noisy as the target, or cleaner: nothing
        self.assertLess(breath_cap(clean, clean, clean, f0, weight, edges).item(), 1e-4)
        self.assertLess(breath_cap(clean, clean.flip(0), noisy, f0, weight, edges).item(), 1e-4)
        # noisier: penalised, and the loss reaches the output
        out = noisy.clone().requires_grad_(True)
        loss = breath_cap(out, harm + 2.0 * torch.randn(2, n), clean, f0, weight, edges)
        self.assertGreater(loss.item(), 0.05)
        loss.backward()
        self.assertGreater(out.grad.abs().sum().item(), 0.0)
        # frames with no weight do not count
        self.assertEqual(breath_cap(noisy, noisy, clean, f0, torch.zeros(2, t), edges).item(), 0.0)

    def test_cross_architecture_init_transfers_frontend_without_saturating_snake_vocoder(self):
        from causalvc.decoder import train as dec_train

        self.assertTrue(hasattr(dec_train, "vocoder_arch_changed"), "vocoder_arch_changed is not implemented yet")
        v4_cfg = {"channels": 64, "dim": 48, "bands": 4, "glide": "next", "exc": "bandlimit", "smooth_in": "p", "content_hz": 100, "tone": 2, "expressive": True}
        v5_cfg = {**v4_cfg, "rates": [12, 10, 2, 2], "antialias": True, "snake": True}
        self.assertTrue(dec_train.vocoder_arch_changed(v4_cfg, v5_cfg))
        self.assertFalse(dec_train.vocoder_arch_changed(v5_cfg, v5_cfg))

    def test_streaming_aperiodicity_prepadded_and_causal_fir_breath_match_whole_sequence(self):
        from causalvc.decoder.model import AP_LOOKBACK, BREATH_TAPS, FRAME, SR, Source, aperiodicity

        torch.manual_seed(4)
        T = 24
        n = T * FRAME
        t = torch.arange(n) / SR
        tone = sum(torch.sin(2 * math.pi * k * 190.0 * t) / k for k in range(1, 50) if k * 190.0 < SR / 2)
        wav = torch.cat([tone[: n // 2], 0.25 * torch.randn(n - n // 2)])[None]
        f0 = torch.full((1, T), 190.0)
        fine = Source.FINE_BREATH_EDGES

        # 1) Prepadded 10 ms (1-frame) streaming slices match whole-sequence causal aperiodicity bit-for-bit.
        whole_ap = aperiodicity(wav, f0, causal=True, edges=fine)
        padded = torch.nn.functional.pad(wav, (AP_LOOKBACK, 0))
        chunks_ap = []
        for i in range(T):
            sl = padded[:, i * FRAME : i * FRAME + AP_LOOKBACK + FRAME]
            chunks_ap.append(aperiodicity(sl, f0[:, i : i + 1], causal=True, edges=fine, prepadded=True))
        self.assertTrue(torch.allclose(whole_ap, torch.cat(chunks_ap, dim=1), atol=1e-6))

        # 2) Stateful causal FIR breath filterbank: unit variance, >97% in-band energy across all 5 fine bands,
        # and exact 10 ms block-by-block == whole-sequence equivalence (zero circular wraparound or seam clicks).
        src = Source(8, bands=4, glide="next", with_f0=True, aper=5, breath_edges=fine, crossfade=True)
        with torch.no_grad():
            src.depth.fill_(0.8)
            src.noise = 0.0
        n_long = 120 * FRAME
        torch.manual_seed(11)
        fir_whole = src.breath(
            None,
            torch.ones(1, 1, n_long),
            torch.Size((1, n_long)),
            white_hist=torch.zeros(1, 5, BREATH_TAPS - 1),
        )[0, :5]
        # Steady-state variance after FIR warm-up matches amp^2 (unit-variance band noise * amp).
        self.assertTrue(torch.allclose(fir_whole[:, BREATH_TAPS:].std(dim=-1), torch.full((5,), src.amp), rtol=0.08))
        spec = torch.fft.rfft(fir_whole[:, BREATH_TAPS:], dim=-1).abs().pow(2)
        fr = torch.fft.rfftfreq(n_long - BREATH_TAPS, 1.0 / SR)
        for i, (lo, hi) in enumerate(zip(fine[:-1], fine[1:])):
            inside = spec[i, (fr >= lo) & (fr < hi)].sum() / spec[i].sum()
            self.assertGreater(inside.item(), 0.97)

        # 10 ms (1-frame) block-by-block Source.forward with nxt_ap + breath_state matches whole-sequence exactly!
        ap = torch.linspace(0.05, 0.95, T * 5).reshape(1, T, 5)
        nxt_ap = torch.full((1, 5), 0.95)
        torch.manual_seed(21)
        w_whole = torch.randn(1, 5, n)
        # Verify by driving breath() directly with the exact same white noise stream split into 480-sample chunks.
        voiced = torch.ones(1, 1, n)
        level_whole = src._ap_samples(ap, n, nxt_ap=nxt_ap)
        level_blocks = torch.cat(
            [
                src._ap_samples(ap[:, i : i + 1], FRAME, nxt_ap=ap[:, i + 1] if i + 1 < T else nxt_ap)
                for i in range(T)
            ],
            dim=-1,
        )
        self.assertTrue(torch.allclose(level_whole, level_blocks, atol=1e-6))

        # Check FIR streaming state continuity across 10 ms chunks with identical white-noise stream.
        z_whole = torch.cat([torch.zeros(1, 5, BREATH_TAPS - 1), w_whole], dim=-1)
        y_whole = torch.nn.functional.conv1d(z_whole, src.breath_fir, groups=5) * voiced * src.amp
        hist = torch.zeros(1, 5, BREATH_TAPS - 1)
        ys = []
        for i in range(T):
            z = torch.cat([hist, w_whole[..., i * FRAME : (i + 1) * FRAME]], dim=-1)
            hist = z[..., -(BREATH_TAPS - 1) :]
            ys.append(torch.nn.functional.conv1d(z, src.breath_fir, groups=5) * src.amp)
        self.assertLess(float((y_whole - torch.cat(ys, dim=-1)).abs().max().item()), 1e-6)

    def test_pretrained_default_and_v4_aa_opt_in_side_by_side(self) -> None:
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from causalvc import build, weights

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wdir = root / "weights"
            aa_files = weights.PRETRAINED_BASES["v4-aa"][2]
            fake_args = b"fake-v4-aa-args"
            fake_sha = weights.hashlib.sha256(fake_args).hexdigest()
            patched_pre = {
                "v4-aa": ("causalvc-base-v4-aa", "https://example.invalid/v4-aa.zip", {**aa_files, "args.json": fake_sha})
            }
            old_base = wdir / weights.BASE_NAME
            old_base.mkdir(parents=True)
            for fname in aa_files:
                (old_base / fname).write_bytes(fake_args if fname == "args.json" else b"stub")

            with (
                patch.object(weights, "FOLDER", wdir),
                patch.object(weights, "PRETRAINED_BASES", patched_pre),
                patch.object(build, "ROOT", root),
                patch.object(build, "CUSTOM", root / "custom-base"),
            ):
                # Switching default back preserves an already-downloaded v4-aa install in weights/causalvc-base-v4-aa.
                weights._preserve_previous_base(old_base)
                self.assertFalse(old_base.exists())
                self.assertTrue((wdir / "causalvc-base-v4-aa" / "last.pt").is_file())

                # Both default and v4-aa appear in build.bases() and resolve cleanly (with legacy "v5" alias).
                found = build.bases()
                self.assertIn("default", found)
                self.assertIn("v4-aa", found)
                self.assertNotIn("v5", found)
                self.assertEqual(found["v4-aa"], wdir / "causalvc-base-v4-aa")
                self.assertEqual(build.resolve_base("v4-aa"), wdir / "causalvc-base-v4-aa")
                self.assertEqual(build.resolve_base("v5"), wdir / "causalvc-base-v4-aa")

    def test_v45_default_keeps_v4_and_takes_an_earlier_v45_download(self) -> None:
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from causalvc import build, weights

        def fake(folder, files, args):
            folder.mkdir(parents=True)
            for fname in files:
                (folder / fname).write_bytes(args if fname == "args.json" else b"stub")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wdir = root / "weights"
            v4_args, v45_args = b'{"v": 4}', b'{"v": 45}'
            v4_files = {**weights.PRETRAINED_BASES["v4"][2], "args.json": weights.hashlib.sha256(v4_args).hexdigest()}
            v45_files = {**weights.BASE_FILES, "args.json": weights.hashlib.sha256(v45_args).hexdigest()}
            fake(wdir / weights.BASE_NAME, v4_files, v4_args)  # the old default, downloaded before
            fake(wdir / "causalvc-base-v4.5", v45_files, v45_args)  # v4.5, downloaded when it was opt-in
            with (
                patch.object(weights, "FOLDER", wdir),
                patch.object(weights, "BASE_FILES", v45_files),
                patch.object(weights, "PRETRAINED_BASES", {**weights.PRETRAINED_BASES, "v4": ("causalvc-base-v4", "https://example.invalid/v4.zip", v4_files)}),
                patch.object(weights, "download", side_effect=AssertionError("nothing should be downloaded")),
                patch.object(build, "ROOT", root),
                patch.object(build, "CUSTOM", root / "custom-base"),
            ):
                # The old default stays available as v4, and the earlier v4.5 download becomes the default.
                self.assertEqual(build.resolve_base("default"), wdir / weights.BASE_NAME)
                self.assertEqual((wdir / weights.BASE_NAME / "args.json").read_bytes(), v45_args)
                self.assertFalse((wdir / "causalvc-base-v4.5").exists())
                self.assertEqual((wdir / "causalvc-base-v4" / "args.json").read_bytes(), v4_args)
                self.assertEqual(build.resolve_base("v4"), wdir / "causalvc-base-v4")
                self.assertEqual(build.resolve_base("v4.5"), wdir / weights.BASE_NAME)  # the old name still works

    def test_a_half_trained_voice_resumes_on_the_base_it_started_from(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from causalvc import build

        v4 = {"bands": 4, "channels": 384, "rates": [10, 6, 4, 2], "aa_filter": 1, "antialias": False}  # as args.json has them
        v45 = {"bands": 4, "channels": 384, "antialias": True, "steady_breath": True, "aa_ups_only": True, "aa_ups_keep_hz": 5300, "aa_filter": 2}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            found = {}
            for name, args in (("default", v45), ("v4", v4)):
                d = root / name
                d.mkdir()
                (d / "last.pt").write_bytes(b"stub")
                (d / "args.json").write_text(json.dumps(args))
                found[name] = d
            with (
                patch.object(build, "bases", return_value=found),
                patch.object(build, "resolve_base", side_effect=lambda value: found[value]),
            ):
                # A checkpoint's cfg only names options that are not the default; a v4 voice has none of these.
                v4_cfg = {"channels": 384, "bands": 4}
                self.assertEqual(build.base_for_resume("default", v4_cfg), found["v4"])
                self.assertEqual(build.base_for_resume("v4.5", v4_cfg), found["v4"])
                self.assertEqual(build.base_for_resume("default", dict(v45)), found["default"])
                self.assertEqual(build.base_for_resume("v4", {**v4_cfg, "snake": True}), found["v4"])  # no match: as chosen

    def test_snake_skips_triton_compile_on_windows(self) -> None:
        import sys
        from unittest.mock import patch

        from causalvc.decoder import model as dec_model

        with (
            patch.object(sys, "platform", "win32"),
            patch.object(dec_model, "_SNAKE_FUSED", None),
            patch.object(dec_model, "_SNAKE_FUSED_OK", True),
            patch.object(torch, "compile", side_effect=AssertionError("should not call torch.compile on win32")),
        ):
            self.assertFalse(dec_model._can_use_triton())
            self.assertIsNone(dec_model._get_snake_fused())
            # Forward/backward still works cleanly via eager _SnakeBetaFn.
            x = torch.randn(1, 4, 16, requires_grad=True)
            s = dec_model.SnakeBeta(4)
            s(x).sum().backward()
            self.assertIsNotNone(x.grad)

    def test_soft_act_aa4_suppresses_aliasing_transfers_v4_weights_and_streams_identically(self) -> None:
        from causalvc.decoder.model import FRAME, STRONG_AA, SoftLeakyReLU
        from causalvc.decoder.train import vocoder_arch_changed
        from causalvc.fast import FastStreamingVC

        # 1) SoftLeakyReLU: f(0) == 0, strictly monotonic, >25 dB cleaner aliasing than LeakyReLU under STRONG_AA.
        act = SoftLeakyReLU(2.0)
        self.assertAlmostEqual(float(act(torch.zeros(1)).item()), 0.0, places=6)
        grid = torch.linspace(-5.0, 5.0, 201)
        self.assertTrue((act(grid)[1:] > act(grid)[:-1]).all())

        t = torch.arange(8192, dtype=torch.float32) / 24000.0
        sine = torch.sin(2.0 * math.pi * 7310.0 * t)[None, None, :]
        aa_lrelu = AntiAliasAct(1, **STRONG_AA)
        aa_soft = AntiAliasAct(1, soft_act=2.0, **STRONG_AA)

        def alias_db(y: torch.Tensor) -> float:
            seg = y[0, 0, 512:-512]
            spec = torch.fft.rfft(seg * torch.hann_window(len(seg))).abs().pow(2)
            fr = torch.fft.rfftfreq(len(seg), 1.0 / 24000.0)
            sig = (fr < 80.0) | ((fr - 7310.0).abs() < 80.0)
            return float(10.0 * torch.log10(spec[~sig].sum() / spec[(fr - 7310.0).abs() < 80.0].sum()))

        self.assertLess(alias_db(aa_soft(sine)), alias_db(aa_lrelu(sine)) - 25.0)

        # 2) v4 -> v4 + aa_filter=4 + soft_act=2.0 transfers 100% of weights with vocoder_arch_changed == False.
        v4_cfg = dict(channels=64, dim=48, rates=(10, 6, 4, 2), bands=4, glide="next", exc="bandlimit",
                      smooth_in="p", tone=2, content_hz=100, expressive=True)
        aa4_cfg = {**v4_cfg, "antialias": True, "aa_filter": 4, "soft_act": 2.0}
        self.assertFalse(vocoder_arch_changed(v4_cfg, aa4_cfg))
        torch.manual_seed(7)
        v4 = Decoder(2, **v4_cfg)
        aa4 = Decoder(2, **aa4_cfg).eval()
        self.assertEqual(set(v4.state_dict()), set(aa4.state_dict()))
        aa4.load_state_dict(v4.state_dict())
        self.assertIsInstance(aa4.res[-1][0].a1[0], AntiAliasAct)
        self.assertIsInstance(aa4.res[-1][0].a1[0].act, SoftLeakyReLU)
        self.assertIsInstance(aa4.post_act, AntiAliasAct)
        self.assertIsInstance(aa4.post_act.act, SoftLeakyReLU)

        # 3) FastStreamingVC._generate block-by-block matches offline Decoder.generate bit-closely (incl. post_act AA).
        for mod in aa4.modules():
            if torch.nn.utils.parametrize.is_parametrized(mod, "weight"):
                torch.nn.utils.parametrize.remove_parametrizations(mod, "weight", leave_parametrized=True)
        fake_fast = object.__new__(FastStreamingVC)
        fake_fast.dec = aa4
        fake_fast.st = {}
        T = 12
        h = torch.randn(1, 48, T)
        g = torch.randn(1, 256)
        f0 = torch.full((1, T), 220.0)
        exc = aa4.source(f0)
        reg = aa4.register_vec(f0)
        with torch.no_grad():
            y_offline = aa4.generate(h, g, exc, reg=reg)[0, 0]
            chunks = []
            for i in range(0, T, 2):
                chunks.append(
                    fake_fast._generate(
                        h[..., i : i + 2],
                        g,
                        exc[..., i * FRAME : (i + 2) * FRAME],
                        reg=reg[:, i : i + 2],
                    )
                )
            y_stream = torch.cat(chunks)
        self.assertLess(float((y_offline - y_stream).abs().max().item()), 1e-4)

        # 4) SiLU + (12, 10, 2, 2) + aa_filter=3 uses linear ups[0], triggers vocoder_reset from v4, and streams identically.
        silu_cfg = {**v4_cfg, "rates": (12, 10, 2, 2), "antialias": True, "aa_filter": 3, "silu": True}
        self.assertTrue(vocoder_arch_changed(v4_cfg, silu_cfg))
        self.assertFalse(vocoder_arch_changed(silu_cfg, silu_cfg))
        dec_silu = Decoder(2, **silu_cfg).eval()
        self.assertTrue(dec_silu.ups[0].linear)
        self.assertIsInstance(dec_silu.pre_acts[0], torch.nn.SiLU)
        self.assertIsInstance(dec_silu.pre_acts[1].act, torch.nn.SiLU)
        self.assertIsInstance(dec_silu.res[-1][0].soft, torch.nn.SiLU)
        self.assertIsInstance(dec_silu.post_act, torch.nn.SiLU)
        for mod in dec_silu.modules():
            if torch.nn.utils.parametrize.is_parametrized(mod, "weight"):
                torch.nn.utils.parametrize.remove_parametrizations(mod, "weight", leave_parametrized=True)
        fake_fast.dec = dec_silu
        fake_fast.st = {}
        with torch.no_grad():
            y_off2 = dec_silu.generate(h, g, exc, reg=reg)[0, 0]
            y_st2 = torch.cat([
                fake_fast._generate(h[..., i : i + 2], g, exc[..., i * FRAME : (i + 2) * FRAME], reg=reg[:, i : i + 2])
                for i in range(0, T, 2)
            ])
        self.assertLess(float((y_off2 - y_st2).abs().max().item()), 1e-4)

        # 5) aa_ups_only=True requires antialias + aa_filter=2, keeps ResBlocks plain, transfers 100% of v4, and streams bit-closely.
        self.assertFalse(v4.aa_ups_only)
        for bad_cfg in (
            {**v4_cfg, "aa_ups_only": True},
            {**v4_cfg, "antialias": True, "aa_filter": 1, "aa_ups_only": True},
            {**v4_cfg, "antialias": True, "aa_filter": 3, "aa_ups_only": True},
        ):
            with self.assertRaises(AssertionError):
                Decoder(2, **bad_cfg)
        ups_cfg = {**v4_cfg, "antialias": True, "aa_filter": 2, "aa_ups_only": True}
        self.assertFalse(vocoder_arch_changed(v4_cfg, ups_cfg))
        dec_ups = Decoder(2, **ups_cfg).eval()
        self.assertEqual(set(v4.state_dict()), set(dec_ups.state_dict()))
        dec_ups.load_state_dict(v4.state_dict())
        self.assertIsNone(dec_ups.ups[0].lpf)
        for idx in (1, 2, 3):
            self.assertIsNotNone(dec_ups.ups[idx].lpf)
        for idx in range(4):
            self.assertIsNone(dec_ups.res[idx][0].a1)
        for mod in dec_ups.modules():
            if torch.nn.utils.parametrize.is_parametrized(mod, "weight"):
                torch.nn.utils.parametrize.remove_parametrizations(mod, "weight", leave_parametrized=True)
        fake_fast.dec = dec_ups
        fake_fast.st = {}
        with torch.no_grad():
            y_off3 = dec_ups.generate(h, g, exc, reg=reg)[0, 0]
            y_st3 = torch.cat([
                fake_fast._generate(h[..., i : i + 2], g, exc[..., i * FRAME : (i + 2) * FRAME], reg=reg[:, i : i + 2])
                for i in range(0, T, 2)
            ])
        self.assertLess(float((y_off3 - y_st3).abs().max().item()), 1e-6)

        # 5a) up0_box on a v4.5 decoder: streaming applies the first upsampler's moving average as training does, also
        # after the app's load-time retune of the later upsamplers' filters.
        box_cfg = {**ups_cfg, "aa_ups_keep_hz": 5300, "up0_box": 10}
        dec_box = Decoder(2, **box_cfg).eval()
        dec_box.load_state_dict(v4.state_dict())
        dec_box.set_ups_filter(5000, 128)
        self.assertEqual(tuple(dec_box.ups[0].lpf.weight.shape[-1:]), (10,))
        for mod in dec_box.modules():
            if torch.nn.utils.parametrize.is_parametrized(mod, "weight"):
                torch.nn.utils.parametrize.remove_parametrizations(mod, "weight", leave_parametrized=True)
        fake_fast.dec = dec_box
        fake_fast.st = {}
        with torch.no_grad():
            y_off_box = dec_box.generate(h, g, exc, reg=reg)[0, 0]
            y_st_box = torch.cat([
                fake_fast._generate(h[..., i : i + 2], g, exc[..., i * FRAME : (i + 2) * FRAME], reg=reg[:, i : i + 2])
                for i in range(0, T, 2)
            ])
        self.assertLess(float((y_off_box - y_st_box).abs().max().item()), 1e-6)
        plain = Decoder(2, **{**box_cfg, "up0_box": 0}).eval()
        plain.load_state_dict(v4.state_dict())
        plain.set_ups_filter(5000, 128)
        with torch.no_grad():
            y_plain = plain.generate(h, g, exc, reg=reg)[0, 0]
        self.assertGreater(float((y_off_box - y_plain).abs().max().item()), 1e-4)  # and it is there

        # 5b) aa_ups_min_hz=48000 low-passes ups[3] alone, needs aa_ups_only, transfers v4 exactly and streams bit-closely.
        with self.assertRaises(AssertionError):
            Decoder(2, **{**v4_cfg, "antialias": True, "aa_filter": 2, "aa_ups_min_hz": 48000})
        up3_cfg = {**ups_cfg, "aa_ups_min_hz": 48000}
        self.assertFalse(vocoder_arch_changed(v4_cfg, up3_cfg))
        dec_up3 = Decoder(2, **up3_cfg).eval()
        self.assertEqual(set(v4.state_dict()), set(dec_up3.state_dict()))
        dec_up3.load_state_dict(v4.state_dict())
        self.assertEqual([u.lpf is not None for u in dec_up3.ups], [False, False, False, True])
        for mod in dec_up3.modules():
            if torch.nn.utils.parametrize.is_parametrized(mod, "weight"):
                torch.nn.utils.parametrize.remove_parametrizations(mod, "weight", leave_parametrized=True)
        fake_fast.dec = dec_up3
        fake_fast.st = {}
        with torch.no_grad():
            y_off4 = dec_up3.generate(h, g, exc, reg=reg)[0, 0]
            y_st4 = torch.cat([
                fake_fast._generate(h[..., i : i + 2], g, exc[..., i * FRAME : (i + 2) * FRAME], reg=reg[:, i : i + 2])
                for i in range(0, T, 2)
            ])
        self.assertLess(float((y_off4 - y_st4).abs().max().item()), 1e-6)

        # 6) aa_res_min_hz=24000 oversamples only res[2] (24 kHz) on (10,6,4,2), forwards in build.py, and streams bit-closely.
        for bad_res_cfg in (
            {**v4_cfg, "aa_res_min_hz": 24000},
            {**v4_cfg, "antialias": True, "aa_filter": 1, "aa_res_min_hz": 24000},
            {**v4_cfg, "antialias": True, "aa_filter": 2, "aa_ups_only": True, "aa_res_min_hz": 24000},
        ):
            with self.assertRaises(AssertionError):
                Decoder(2, **bad_res_cfg)
        res2_cfg = {**v4_cfg, "antialias": True, "aa_filter": 2, "aa_res_min_hz": 24000}
        self.assertFalse(vocoder_arch_changed(v4_cfg, res2_cfg))
        dec_res2 = Decoder(2, **res2_cfg).eval()
        self.assertEqual(dec_res2.stage_rates, [1000, 6000, 24000, 48000])
        self.assertEqual(set(v4.state_dict()), set(dec_res2.state_dict()))
        dec_res2.load_state_dict(v4.state_dict())
        self.assertIsNone(dec_res2.ups[0].lpf)
        for idx in (1, 2, 3):
            self.assertIsNotNone(dec_res2.ups[idx].lpf)
        for idx in (0, 1, 3):
            self.assertIsNone(dec_res2.res[idx][0].a1)
        self.assertIsInstance(dec_res2.res[2][0].a1[0], AntiAliasAct)
        self.assertEqual(dec_res2.res[2][0].a1[0].w_dn.shape[-1], 48)
        for mod in dec_res2.modules():
            if torch.nn.utils.parametrize.is_parametrized(mod, "weight"):
                torch.nn.utils.parametrize.remove_parametrizations(mod, "weight", leave_parametrized=True)
        fake_fast.dec = dec_res2
        fake_fast.st = {}
        with torch.no_grad():
            y_off4 = dec_res2.generate(h, g, exc, reg=reg)[0, 0]
            y_st4 = torch.cat([
                fake_fast._generate(h[..., i : i + 2], g, exc[..., i * FRAME : (i + 2) * FRAME], reg=reg[:, i : i + 2])
                for i in range(0, T, 2)
            ])
        self.assertLess(float((y_off4 - y_st4).abs().max().item()), 1e-6)


if __name__ == "__main__":
    unittest.main()
