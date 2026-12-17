"""Merging voices (causalvc.merge) and the engine's merge_models command."""

import io
import json
import zipfile
from pathlib import Path
from unittest import mock

import torch

from causalvc import merge as voice_merge
from engine import core
from tests.test_model_library import ModelFolders
from tools.model_import import voice_files


def decoder_bytes(value, cfg=None, keys=("speaker.weight", "body")):
    weights = {key: torch.full((2, 3), float(value)) for key in keys}
    weights["counter"] = torch.tensor([7])  # not a float: taken from the first voice as it is
    buffer = io.BytesIO()
    torch.save({"generator": weights, "cfg": cfg or {"dim": 3}, "speakers": ["x"], "step": 5}, buffer)
    return buffer.getvalue()


def decoder_in(cvc):
    with zipfile.ZipFile(cvc) as archive:
        return torch.load(io.BytesIO(archive.read("decoder.pt")), map_location="cpu")


class MergeTest(ModelFolders):
    def setUp(self):
        super().setUp()
        (self.root / "Kira").mkdir()
        voice_files.write_cvc(self.root / "Kira" / "Kira-1000s.cvc", "Kira-1000s", "Kira", decoder_bytes(0),
                              json.dumps({"pitch": 3.0}).encode())
        voice_files.write_cvc(self.root / "Noor.cvc", "Noor", "Noor", decoder_bytes(10))
        voice_files.write_cvc(self.root / "Odd.cvc", "Odd", "Odd", decoder_bytes(5, cfg={"dim": 3, "tone": 2}))

    def test_families_group_voices_that_can_be_merged(self):
        kira, noor, odd = (voice_merge.family(self.root / p) for p in ("Kira/Kira-1000s.cvc", "Noor.cvc", "Odd.cvc"))
        self.assertEqual(kira, noor)
        self.assertNotEqual(kira, odd)
        self.assertIsNone(voice_merge.family(self.root / "Alto.cvc"))  # not a real checkpoint
        engine = self.engine()
        families = {m.name: engine.merge_family(m) for m in engine.models}
        self.assertEqual(families["Kira-1000s"], families["Noor"])

    def test_a_merge_is_the_weighted_average_written_as_a_new_voice(self):
        engine = self.engine()
        with mock.patch.object(engine, "update_settings") as select:
            name = engine.merge_models([{"name": "Kira-1000s", "strength": 75}, {"name": "Noor", "strength": 25}],
                                       "Kimi")
        self.assertEqual(name, "Kimi")
        written = self.root / "Kimi" / "Kimi.cvc"
        decoder = decoder_in(written)
        self.assertTrue(torch.allclose(decoder["generator"]["body"], torch.full((2, 3), 2.5)))
        self.assertEqual(decoder["generator"]["counter"].tolist(), [7])
        self.assertEqual(decoder["speakers"], ["Kimi"])
        self.assertEqual(decoder["merged"], [{"name": "Kira-1000s", "share": 0.75}, {"name": "Noor", "share": 0.25}])
        self.assertEqual(voice_files.read_cvc(written)["speaker"], "Kimi")
        self.assertEqual(json.loads(voice_files.settings_in(written))["pitch"], 3.0)  # the first voice's
        self.assertIn("Kimi", engine.models_by_name)
        select.assert_called_with({"model_name": "Kimi"})
        self.assertEqual([p.name for p in (self.root / "Kimi").iterdir()], ["Kimi.cvc"])

    def test_merges_that_cannot_work_are_refused(self):
        engine = self.engine()
        cases = (
            ([{"name": "Kira-1000s", "strength": 50}, {"name": "Odd", "strength": 50}], "New", "merge_incompatible"),
            ([{"name": "Kira-1000s", "strength": 50}, {"name": "Alto", "strength": 50}], "New", "merge_incompatible"),
            ([{"name": "Kira-1000s", "strength": 50}, {"name": "Noor", "strength": 0}], "New", "merge_failed"),
            ([{"name": "Noor", "strength": 50}, {"name": "Noor", "strength": 50}], "New", "merge_failed"),
            ([{"name": "Kira-1000s", "strength": 50}, {"name": "Gone", "strength": 50}], "New", "no_model"),
            ([{"name": "Kira-1000s", "strength": 50}, {"name": "Noor", "strength": 50}], "noor", "model_name_taken"),
            ([{"name": "Kira-1000s", "strength": 50}, {"name": "Noor", "strength": 50}], "a/b", "bad_model_name"),
            ([{"name": "Kira-1000s", "strength": True}], "New", "bad_request"),
        )
        for voices, name, code in cases:
            with self.assertRaises(core.EngineError, msg=(voices, name)) as raised:
                engine.merge_models(voices, name)
            self.assertEqual(raised.exception.code, code, (voices, name))
        self.assertFalse((self.root / "New").exists())

    def test_the_command_line(self):
        out = self.root / "out" / "Both.cvc"
        voice_merge.main([str(out), f"{self.root / 'Kira' / 'Kira-1000s.cvc'}=1", f"{self.root / 'Noor.cvc'}=3"])
        self.assertTrue(torch.allclose(decoder_in(out)["generator"]["body"], torch.full((2, 3), 7.5)))


def _real_decoder_cvc(path, name, seed, tone_ref, index_frames=None):
    from causalvc.decoder.model import Decoder

    torch.manual_seed(seed)
    cfg = {
        "content_dim": 16,
        "dim": 16,
        "spk_dim": 8,
        "blocks": 1,
        "channels": 32,
        "rates": (10, 6, 4, 2),
        "kernels": (3,),
        "harmonics": 2,
        "tone": 2,
    }
    dec = Decoder(1, **cfg)
    with torch.no_grad():
        for p in dec.parameters():
            p.normal_(0.0, 0.2)
    buf = io.BytesIO()
    torch.save({"generator": dec.state_dict(), "cfg": cfg, "speakers": [name], "step": 100, "tone_ref": tone_ref}, buf)
    idx_bytes = None
    if index_frames is not None:
        ibuf = io.BytesIO()
        torch.save({"frames": index_frames}, ibuf)
        idx_bytes = ibuf.getvalue()
    return voice_files.write_cvc(path, name, name, buf.getvalue(), index=idx_bytes)


class LiveMergeSessionTest(ModelFolders):
    def test_session_matches_saved_merge_exactly_for_weight_norm_tone_and_index(self):
        from causalvc import index as voice_index
        from causalvc.decoder.model import Decoder

        idx_a = torch.randn(12, 16).half()
        idx_b = torch.randn(20, 16).half()
        a = _real_decoder_cvc(self.root / "A.cvc", "A", seed=1, tone_ref=[-10.0, -4.0], index_frames=idx_a)
        b = _real_decoder_cvc(self.root / "B.cvc", "B", seed=2, tone_ref=[-18.0, -8.0], index_frames=idx_b)

        session = voice_merge.MergeSession([a, b], device="cpu")
        init_ckpt, init_idx, init_mask, init_active = session.initial_checkpoint([50.0, 50.0])
        self.assertTrue(init_active)
        self.assertEqual(init_idx.shape, (20, 16))

        class FakeVC:
            def __init__(self, ckpt, idx, mask, active):
                self.dec = Decoder(1, **ckpt["cfg"])
                self.dec.load_state_dict(ckpt["generator"])
                self.dec.eval().requires_grad_(False)
                for mod in self.dec.modules():
                    if torch.nn.utils.parametrize.is_parametrized(mod, "weight"):
                        torch.nn.utils.parametrize.remove_parametrizations(mod, "weight", leave_parametrized=True)
                self.tone_ref = torch.tensor(ckpt["tone_ref"], dtype=torch.float32)
                self.index = idx.float().clone()
                self.index_unit = torch.nn.functional.normalize(self.index, dim=-1)
                self.index_mask = mask.clone()
                self._index_active = active

            def update_index_in_place(self, frames, frames_unit, active_len, active=True):
                self._index_active = bool(active)
                if not active or active_len <= 0:
                    return
                self.index[:active_len].copy_(frames)
                self.index_unit[:active_len].copy_(frames_unit)
                self.index_mask[:active_len].fill_(0.0)
                if active_len < self.index_mask.shape[0]:
                    self.index_mask[active_len:].fill_(-1e4)

        vc = FakeVC(init_ckpt, init_idx, init_mask, init_active)
        session.bind(vc)

        # Blend 75/25 and verify bit-exact parity against saved voice_merge.merge()
        staged = session.stage([75.0, 25.0])
        self.assertTrue(session.commit(vc, staged))

        saved = voice_merge.merge([(a, 75.0), (b, 25.0)], self.root / "AB75.cvc", "AB75")
        ref_ckpt = decoder_in(saved)
        ref_dec = Decoder(1, **ref_ckpt["cfg"])
        ref_dec.load_state_dict(ref_ckpt["generator"])
        ref_dec.eval().requires_grad_(False)
        for mod in ref_dec.modules():
            if torch.nn.utils.parametrize.is_parametrized(mod, "weight"):
                torch.nn.utils.parametrize.remove_parametrizations(mod, "weight", leave_parametrized=True)

        for (name, p_live), (_, p_ref) in zip(
            (*vc.dec.named_parameters(), *vc.dec.named_buffers()),
            (*ref_dec.named_parameters(), *ref_dec.named_buffers()),
        ):
            self.assertTrue(torch.allclose(p_live, p_ref, atol=1e-6), f"mismatch in {name}")
        self.assertEqual(vc.tone_ref.tolist(), ref_ckpt["tone_ref"])

        # End-to-end decoder forward pass produces identical audio waveforms
        content = torch.randn(1, 2, 16)
        f0 = torch.tensor([[200.0, 200.0, 200.0, 200.0]])
        loud = torch.full((1, 4), -20.0)
        spk = torch.zeros(1, dtype=torch.long)
        tn = torch.zeros(1, 4, 2)
        torch.manual_seed(99)
        h_live, g_live = vc.dec.features(content, f0, loud, spk, tone=tn)
        exc_live = vc.dec.source(f0)
        wav_live = vc.dec.generate(h_live, g_live, exc_live)
        torch.manual_seed(99)
        h_ref, g_ref = ref_dec.features(content, f0, loud, spk, tone=tn)
        exc_ref = ref_dec.source(f0)
        wav_ref = ref_dec.generate(h_ref, g_ref, exc_ref)
        self.assertTrue(torch.allclose(wav_live, wav_ref, atol=1e-5))

        # Index lookup matches saved merged index exactly (even with fixed padded buffer + mask)
        with zipfile.ZipFile(saved) as archive:
            ref_frames = torch.load(io.BytesIO(archive.read("index.pt")), map_location="cpu")["frames"].float()
        query = torch.randn(4, 16)
        out_live = voice_index.lookup(query, vc.index, vc.index_unit, mask=vc.index_mask)
        out_ref = voice_index.lookup(query, ref_frames, torch.nn.functional.normalize(ref_frames, dim=-1))
        self.assertTrue(torch.allclose(out_live, out_ref, atol=1e-5))

        # Soloing voice A (100/0) matches A's smaller index via mask without resizing tensors
        staged_a = session.stage([100.0, 0.0])
        self.assertTrue(session.commit(vc, staged_a))
        out_solo = voice_index.lookup(query, vc.index, vc.index_unit, mask=vc.index_mask)
        out_a = voice_index.lookup(query, idx_a.float(), torch.nn.functional.normalize(idx_a.float(), dim=-1))
        self.assertTrue(torch.allclose(out_solo, out_a, atol=1e-5))
        self.assertEqual(vc.tone_ref.tolist(), [-10.0, -4.0])

    def test_mixed_indexed_and_unindexed_toggles_active_index(self):
        idx_a = torch.randn(10, 16).half()
        a = _real_decoder_cvc(self.root / "A.cvc", "A", seed=3, tone_ref=[-12.0, -5.0], index_frames=idx_a)
        b = _real_decoder_cvc(self.root / "B.cvc", "B", seed=4, tone_ref=[-16.0, -7.0], index_frames=None)
        session = voice_merge.MergeSession([a, b], device="cpu")
        self.assertTrue(session.has_index)
        _, _, _, active = session.initial_checkpoint([0.0, 100.0])
        self.assertFalse(active)
        _, _, _, active_both = session.initial_checkpoint([40.0, 60.0])
        self.assertTrue(active_both)


class EngineMergePreviewTest(ModelFolders):
    def setUp(self):
        super().setUp()
        (self.root / "Kira").mkdir()
        voice_files.write_cvc(
            self.root / "Kira" / "Kira-1000s.cvc", "Kira-1000s", "Kira", decoder_bytes(0),
            json.dumps({"pitch": 3.0}).encode(),
        )
        voice_files.write_cvc(self.root / "Noor.cvc", "Noor", "Noor", decoder_bytes(10))
        voice_files.write_cvc(self.root / "Sora.cvc", "Sora", "Sora", decoder_bytes(20))
        voice_files.write_cvc(self.root / "Odd.cvc", "Odd", "Odd", decoder_bytes(5, cfg={"dim": 3, "tone": 2}))

    def _fake_voice(self, active_index=False):
        voice = mock.MagicMock()
        voice.block_multiple = 480
        voice.delay_seconds = 0.05
        voice.parallel_clean_shift = 0
        voice.is_antialiased = True
        voice.active_index = active_index
        voice.apply_merge_staged.side_effect = lambda session, staged: staged[1]
        return voice

    def _running_engine(self):
        from types import SimpleNamespace

        engine = self.engine()
        del engine.state  # exercise the real RealtimeEngine.state() method
        engine.config = SimpleNamespace(device="cpu")
        engine.auto_gpu_index = None
        engine.devices = SimpleNamespace(
            resolve=lambda value, kind: value,
            resolve_monitor=lambda value: value,
            to_dict=lambda: {"inputs": [], "outputs": []},
            inputs={},
            outputs={},
        )
        engine.file_audio_source = None
        engine.file_input_path = ""
        engine.ffmpeg_path = ""
        engine.hushwire_download = None
        engine.asio_sizes = {}
        engine.asio_frames = None
        engine.recorder = SimpleNamespace(active=False)
        engine.native_worker_stop = None
        engine.native_worker_wakeup = None
        engine.native_worker = None
        engine.input_stream = None
        engine.output_stream = None
        engine.monitor_stream = None
        engine.settings.model_name = "Noor"
        engine.settings.pitch = 1.0
        engine.voice_settings["Noor"] = {"pitch": 1.0}
        engine.running = True
        engine.function = "vc"
        engine.block_frame = 960
        engine.samplerate = 48000
        engine.delay_time = 0.05
        engine.voice = self._fake_voice()
        engine.refresh_formant_shifter = mock.MagicMock()
        engine.refresh_output_lpf = mock.MagicMock()
        return engine

    def test_live_preview_hot_swaps_updates_in_place_and_restores_on_stop(self):
        engine = self._running_engine()
        preview_voice = self._fake_voice()
        fake_session = mock.MagicMock()
        fake_session.has_index = False
        fake_session.stage.return_value = (0, False)

        with (
            mock.patch.object(voice_merge, "MergeSession", return_value=fake_session) as make_session,
            mock.patch.object(engine, "build_preview_voice", return_value=preview_voice) as build_preview,
            mock.patch.object(engine, "swap_voice", return_value=True) as swap_back,
        ):
            # 1) Enter preview while running -> hot-swaps, adopts first voice's settings (Kira pitch=3.0)
            res = engine.preview_merge([{"name": "Kira-1000s", "strength": 60}, {"name": "Noor", "strength": 40}])
            self.assertEqual(make_session.call_count, 1)
            self.assertEqual(build_preview.call_count, 1)
            self.assertTrue(engine.merge_preview_active)
            self.assertEqual(engine.settings.pitch, 3.0)
            self.assertEqual(res["voices"], [{"name": "Kira-1000s", "strength": 60.0}, {"name": "Noor", "strength": 40.0}])
            self.assertIsNotNone(engine.state()["merge_preview"])

            # 2) Drag slider (including down to 0 for A/B) -> fast in-place path, no rebuild
            engine.preview_merge([{"name": "Kira-1000s", "strength": 100}, {"name": "Noor", "strength": 0}])
            self.assertEqual(make_session.call_count, 1)
            self.assertEqual(build_preview.call_count, 1)
            fake_session.stage.assert_called_once_with([100.0, 0.0])
            preview_voice.apply_merge_staged.assert_called_once()

            # 3) Tweak pitch during preview -> applies live, does NOT overwrite Noor's saved voice settings
            engine.update_settings({"pitch": 5.5})
            self.assertEqual(engine.settings.pitch, 5.5)
            self.assertIsNone(engine.pending_model_settings_name)
            self.assertEqual(engine.voice_settings["Noor"]["pitch"], 1.0)

            # 4) Previewed voices cannot be deleted or renamed while live preview runs
            with self.assertRaises(core.EngineError) as err:
                engine.delete_model("Kira-1000s")
            self.assertEqual(err.exception.code, "model_in_use")

            # 5) Stop preview -> hot-swaps back to Noor with original pitch=1.0 restored
            engine.stop_merge_preview()
            self.assertFalse(engine.merge_preview_active)
            self.assertIsNone(engine.state()["merge_preview"])
            swap_back.assert_called_once()
            self.assertEqual(swap_back.call_args.kwargs["voice_settings"]["pitch"], 1.0)

    def test_saving_merge_while_previewing_carries_preview_settings(self):
        engine = self._running_engine()
        preview_voice = self._fake_voice()
        fake_session = mock.MagicMock()
        fake_session.has_index = False
        with (
            mock.patch.object(voice_merge, "MergeSession", return_value=fake_session),
            mock.patch.object(engine, "build_preview_voice", return_value=preview_voice),
            mock.patch.object(engine, "swap_voice", return_value=True),
        ):
            engine.preview_merge([{"name": "Kira-1000s", "strength": 50}, {"name": "Noor", "strength": 50}])
            engine.update_settings({"pitch": 6.0})
            name = engine.merge_models(
                [{"name": "Kira-1000s", "strength": 50}, {"name": "Noor", "strength": 50}],
                "Auditioned",
            )
        self.assertEqual(name, "Auditioned")
        self.assertFalse(engine.merge_preview_active)
        saved_settings = json.loads(voice_files.settings_in(self.root / "Auditioned" / "Auditioned.cvc"))
        self.assertEqual(saved_settings["pitch"], 6.0)

    def test_invalid_preview_requests_are_refused(self):
        engine = self._running_engine()
        cases = (
            ([{"name": "Kira-1000s", "strength": 50}, {"name": "Odd", "strength": 50}], "merge_incompatible"),
            ([{"name": "Kira-1000s", "strength": 0}, {"name": "Noor", "strength": 0}], "merge_failed"),
            ([{"name": "Noor", "strength": 50}, {"name": "Noor", "strength": 50}], "merge_failed"),
            ([{"name": "Kira-1000s", "strength": -5}, {"name": "Noor", "strength": 50}], "bad_request"),
            ([{"name": "Kira-1000s", "strength": 50}, {"name": "Missing", "strength": 50}], "no_model"),
        )
        for voices, code in cases:
            with self.assertRaises(core.EngineError, msg=voices) as raised:
                engine.preview_merge(voices)
            self.assertEqual(raised.exception.code, code, voices)

    def test_slot_change_reselect_and_stop_lifecycle(self):
        engine = self._running_engine()
        preview_voice = self._fake_voice()
        fake_session = mock.MagicMock()
        fake_session.has_index = False
        with (
            mock.patch.object(voice_merge, "MergeSession", return_value=fake_session),
            mock.patch.object(engine, "build_preview_voice", return_value=preview_voice),
            mock.patch.object(engine, "swap_voice", return_value=True) as swap_back,
        ):
            engine.preview_merge([{"name": "Kira-1000s", "strength": 50}, {"name": "Noor", "strength": 50}])
            engine.update_settings({"pitch": 4.5})
            # Changing a slot's voice rebuilds the session while preserving live preview pitch
            engine.preview_merge([{"name": "Kira-1000s", "strength": 50}, {"name": "Sora", "strength": 50}])
            self.assertEqual(engine.settings.pitch, 4.5)
            # Re-selecting the underlying normal voice ("Noor") exits preview back to it
            engine.update_settings({"model_name": "Noor"})
            self.assertFalse(engine.merge_preview_active)
            swap_back.assert_called_once()
            self.assertEqual(swap_back.call_args.kwargs["voice_settings"]["pitch"], 1.0)

            # Stopping conversion while previewing exits preview and restores normal voice settings
            engine.settings.pitch = 1.0
            engine.preview_merge([{"name": "Kira-1000s", "strength": 50}, {"name": "Noor", "strength": 50}])
            engine.update_settings({"pitch": 7.0})
            engine.stop()
            self.assertFalse(engine.merge_preview_active)
            self.assertEqual(engine.settings.pitch, 1.0)
