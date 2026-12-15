"""What an update or a rebuild would bring a voice (causalvc.upgrades), and the engine's update_voice and
dismiss_upgrade commands."""

import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import torch

from causalvc import merge as voice_merge
from causalvc import upgrades
from engine import core
from tests.test_model_library import ModelFolders
from tools.model_import import voice_files

CURRENT = {"content_hz": 100, "expressive": True, "tone": 2, "exc": "bandlimit"}


def decoder_bytes(cfg=None, tone_ref=None):
    buffer = io.BytesIO()
    torch.save({"generator": {"speaker.weight": torch.zeros(1, 3), "body": torch.ones(2, 3)},
                "cfg": dict(CURRENT if cfg is None else cfg), "speakers": ["x"], "step": 5,
                **({"tone_ref": tone_ref} if tone_ref else {})}, buffer)
    return buffer.getvalue()


class StatusTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        patcher = mock.patch.object(upgrades, "base_arch", return_value=dict(CURRENT))
        patcher.start()
        self.addCleanup(patcher.stop)

    def voice(self, name="Kira", build=None, **kw):
        return voice_files.write_cvc(self.root / f"{name}.cvc", name, "Kira", decoder_bytes(**kw), build=build)

    def test_a_current_voice_gains_nothing(self):
        s = upgrades.status(self.voice(build=upgrades.build_record(), tone_ref=[-20.0, -9.0]))
        self.assertEqual(s, {"level": "none", "tracked": True, "items": []})

    def test_a_voice_without_its_own_tone_can_be_updated(self):
        s = upgrades.status(self.voice(build=upgrades.build_record()))
        self.assertEqual(s["level"], "update")
        self.assertEqual([(i["id"], i["kind"]) for i in s["items"]], [("tone_ref", "update")])
        self.assertTrue(s["items"][0]["en"] and s["items"][0]["ja"])

    def test_an_older_base_asks_for_a_rebuild_and_optional_extras_do_not(self):
        old = upgrades.status(self.voice("Old", cfg={"content_hz": None, "exc": "full", "dim": 256}))
        self.assertEqual(old["level"], "rebuild")
        self.assertFalse(old["tracked"])
        self.assertEqual([i["id"] for i in old["items"]], ["older_base"])  # no tone input: no tone update either
        extras = upgrades.status(self.voice("Extras", cfg={**CURRENT, "antialias": True, "aper": 3},
                                            tone_ref=[-20.0, -9.0], build=upgrades.build_record()))
        self.assertEqual(extras["level"], "none")

    def test_a_v45_voice_built_without_the_first_upsampler_smoothing_is_asked_to_rebuild(self):
        v45 = {**CURRENT, "antialias": True, "aa_filter": 2, "aa_ups_only": True, "aa_ups_keep_hz": 5300}
        for name, build in (("Old", {"recipe": 1}), ("Untracked", None)):
            old = upgrades.status(self.voice(name, cfg=v45, tone_ref=[-20.0, -9.0], build=build))
            self.assertEqual((old["level"], [i["id"] for i in old["items"]]), ("rebuild", ["less_grain"]), name)
        for name, cfg in (("New", {**v45, "up0_box": 10}), ("NewLow", v45), ("V5", {**v45, "snake": True}),
                          ("V5silu", {**v45, "silu": True}), ("V4", {**CURRENT, "antialias": True, "aa_filter": 2}),
                          ("Spec", {**v45, "vocoder": "spec"})):  # (NewLow: built since, low enough to go without it)
            s = upgrades.status(self.voice(name, cfg=cfg, tone_ref=[-20.0, -9.0], build=upgrades.build_record()))
            self.assertEqual(s["level"], "none", name)
        self.assertEqual(upgrades.status(self.voice("OldV5", cfg={**v45, "snake": True}, tone_ref=[-20.0, -9.0],
                                                    build={"recipe": 1}))["level"], "none")
        a = voice_files.write_cvc(self.root / "A.cvc", "A", "A", decoder_bytes(cfg=v45))
        b = voice_files.write_cvc(self.root / "B.cvc", "B", "B", decoder_bytes(cfg={**v45, "up0_box": 10}))
        with self.assertRaises(voice_merge.MergeError):  # weights trained with and without it don't average
            voice_merge.merge([(a, 1.0), (b, 1.0)], self.root / "AB.cvc", "AB")
        c = voice_files.write_cvc(self.root / "C.cvc", "C", "C", decoder_bytes(cfg={**v45, "up0_box": 10}))
        both = voice_merge.merge([(b, 1.0), (c, 1.0)], self.root / "BC.cvc", "BC")  # two new ones merge
        self.assertNotIn("less_grain", [i["id"] for i in upgrades.status(both)["items"]])
        merged_old = voice_merge.merge([(a, 1.0), (a, 1.0)], self.root / "AA.cvc", "AA")
        self.assertNotIn("less_grain", [i["id"] for i in upgrades.status(merged_old)["items"]])  # nothing to rebuild

    def test_rebuild_entries_show_on_voices_made_before_them_only(self):
        now = upgrades.RECIPE
        entry = {"id": "new_base", "recipe": now + 1, "en": "Steadier brightness", "ja": "明るさが安定"}
        old = self.voice("Old", build={"recipe": now}, tone_ref=[-20.0, -9.0])
        untracked = self.voice("Untracked", tone_ref=[-20.0, -9.0])
        new = self.voice("New", build={"recipe": now + 1}, tone_ref=[-20.0, -9.0])
        with mock.patch.object(upgrades, "RECIPE", now + 1), mock.patch.object(upgrades, "REBUILDS", [entry]):
            self.assertEqual([i["id"] for i in upgrades.status(old)["items"]], ["new_base"])
            self.assertEqual(upgrades.status(untracked)["level"], "rebuild")
            self.assertEqual(upgrades.status(new)["level"], "none")
        with mock.patch.object(upgrades, "REBUILDS", [entry]):  # an entry for a recipe this version doesn't build yet
            self.assertEqual(upgrades.status(old)["level"], "none")

    def test_a_file_that_is_not_a_voice_gains_nothing(self):
        bad = self.root / "Bad.cvc"
        bad.write_bytes(b"not a zip")
        self.assertEqual(upgrades.status(bad)["level"], "none")
        legacy = voice_files.write_cvc(self.root / "Legacy.cvc", "Legacy", "Legacy", b"decoder")
        self.assertEqual(upgrades.status(legacy)["level"], "none")

    def test_the_training_audio_is_found_from_a_build_record_that_still_points_at_it(self):
        audio = self.root / "audio"
        audio.mkdir()
        run = self.root / "runs" / "models" / "voice-Kira"
        run.mkdir(parents=True)
        (run / "args.json").write_text(json.dumps({"voice": [f"Kira={audio}"]}))
        self.assertEqual(upgrades.training_audio("Kira", self.root), str(audio))
        self.assertIsNone(upgrades.training_audio("Noor", self.root))
        audio.rmdir()
        self.assertIsNone(upgrades.training_audio("Kira", self.root))

    def test_an_update_backs_up_every_file_then_stamps_them(self):
        paths = [self.voice("Kira-1000s"), self.voice("Kira-2000s")]
        backup = self.root / "backup"

        def stamp(files, audio, device):
            for f in files:
                voice_files.replace_member(f, voice_files.CVC_DECODER, decoder_bytes(tone_ref=[-21.0, -10.0]))
            return [-21.0, -10.0]

        with mock.patch.object(voice_files, "set_tone_ref", side_effect=stamp) as measured:
            self.assertEqual(upgrades.update_voice(paths, "audio", "cpu", backup), ["tone_ref"])
        measured.assert_called_once()
        self.assertEqual(sorted(p.name for p in backup.iterdir()), ["Kira-1000s.cvc", "Kira-2000s.cvc"])
        self.assertEqual(upgrades.status(backup / "Kira-1000s.cvc")["level"], "update")  # the backup is the old file
        self.assertTrue(all(upgrades.status(p)["level"] == "none" or not upgrades.status(p)["items"] for p in paths))
        with mock.patch.object(voice_files, "set_tone_ref") as again:
            self.assertEqual(upgrades.update_voice(paths, "audio", "cpu", backup), [])
        again.assert_not_called()

    def test_without_recordings_the_tone_is_estimated_from_the_newest_checkpoint_and_marked(self):
        paths = [self.voice("Kira-900s"), self.voice("Kira-10000s"), self.voice("Kira-2000s")]
        with mock.patch.object(voice_files, "estimate_tone_ref", return_value=[-19.0, -9.5]) as estimate:
            voice_files.set_tone_ref(paths, None, "cpu")
        self.assertEqual(Path(estimate.call_args.args[0]).name, "Kira-10000s.cvc")
        import zipfile
        for p in paths:
            with zipfile.ZipFile(p) as archive:
                ck = torch.load(io.BytesIO(archive.read("decoder.pt")), map_location="cpu")
            self.assertEqual((ck["tone_ref"], ck["tone_ref_from"]), ([-19.0, -9.5], "estimate"))
        self.assertEqual(upgrades.status(paths[0])["level"], "none")  # an estimate settles the update

    def test_builds_record_their_recipe(self):
        meta = voice_files.read_cvc(self.voice(build=upgrades.build_record()))
        self.assertEqual(meta["build"], {"recipe": upgrades.RECIPE})
        self.assertNotIn("build", voice_files.read_cvc(self.voice("Plain")))

    def test_a_merge_keeps_the_oldest_recipe_and_weights_the_voices_tones(self):
        a = voice_files.write_cvc(self.root / "A.cvc", "A", "A", decoder_bytes(tone_ref=[-20.0, -10.0]), build={"recipe": 3})
        b = voice_files.write_cvc(self.root / "B.cvc", "B", "B", decoder_bytes(tone_ref=[-10.0, -6.0]), build={"recipe": 2})
        made = voice_merge.merge([(a, 3.0), (b, 1.0)], self.root / "AB.cvc", "AB")
        self.assertEqual(voice_files.read_cvc(made)["build"], {"recipe": 2})
        with __import__("zipfile").ZipFile(made) as archive:
            ck = torch.load(io.BytesIO(archive.read("decoder.pt")), map_location="cpu")
        self.assertEqual(ck["tone_ref"], [-17.5, -9.0])
        c = voice_files.write_cvc(self.root / "C.cvc", "C", "C", decoder_bytes())
        made = voice_merge.merge([(a, 1.0), (c, 1.0)], self.root / "AC.cvc", "AC")
        self.assertNotIn("build", voice_files.read_cvc(made))
        with __import__("zipfile").ZipFile(made) as archive:
            self.assertNotIn("tone_ref", torch.load(io.BytesIO(archive.read("decoder.pt")), map_location="cpu"))


class EngineUpgradeTest(ModelFolders):
    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(upgrades, "base_arch", return_value=dict(CURRENT))
        patcher.start()
        self.addCleanup(patcher.stop)
        (self.root / "Kira").mkdir()
        for step in (1000, 2000):
            voice_files.write_cvc(self.root / "Kira" / f"Kira-{step}s.cvc", f"Kira-{step}s", "Kira", decoder_bytes())
        store = mock.patch.object(core, "save_voice_settings")
        store.start()
        self.addCleanup(store.stop)

    def test_state_says_what_each_checkpoint_would_gain_and_whether_it_can_run_here(self):
        engine = self.engine(selected="Bass")
        kira = engine.models_by_name["Kira-1000s"]
        with mock.patch.object(upgrades, "training_audio", return_value=None):
            s = engine.upgrade_status(kira)
        self.assertEqual((s["level"], s["can_update"], s["recordings"], s["dismissed"]), ("update", True, False, False))
        self.assertEqual(engine.upgrade_status(engine.models_by_name["Bass"])["level"], "none")

    def test_dismissing_hides_what_is_listed_now(self):
        engine = self.engine(selected="Bass")
        engine.emit_state = lambda: None
        engine.dismiss_upgrade("kira")
        self.assertEqual(engine.voice_settings["Kira"]["upgrade_dismissed"], ["tone_ref"])
        self.assertTrue(engine.upgrade_status(engine.models_by_name["Kira-2000s"])["dismissed"])

    def test_acknowledging_the_banner_quiets_every_voice_until_something_new_is_listed(self):
        engine = self.engine(selected="Bass")
        engine.emit_state = lambda: None
        engine.acknowledge_upgrades()
        s = engine.upgrade_status(engine.models_by_name["Kira-1000s"])
        self.assertEqual((s["level"], s["seen"], s["dismissed"]), ("update", True, False))  # the badge stays
        self.assertEqual(engine.voice_settings["Kira"]["upgrade_seen"], ["tone_ref"])
        self.assertNotIn("Bass", engine.voice_settings)  # nothing listed: nothing stored
        engine.voice_settings["Kira"]["upgrade_seen"] = ["older_base"]  # listed now: something it hasn't seen
        self.assertFalse(engine.upgrade_status(engine.models_by_name["Kira-1000s"])["seen"])

    def test_update_without_recordings_estimates_and_refuses_the_voice_in_use(self):
        engine = self.engine(selected="Kira-1000s")
        engine.emit_state = lambda: None
        engine.config = mock.Mock(device="cpu")
        given = threading.Event()
        audios = []

        def fake(paths, audio, device, backup):
            audios.append(audio)
            given.set()
            return ["tone_ref"]

        with mock.patch.object(upgrades, "training_audio", return_value=None), \
             mock.patch.object(upgrades, "update_voice", side_effect=fake), \
             mock.patch.object(voice_files, "backup_folder", return_value=self.root / "cache" / "voice-backups"):
            engine.update_voice("Kira")  # no recordings here: estimated from the voice (audio None)
            self.assertTrue(given.wait(5))
        self.assertEqual(audios, [None])
        for _ in range(100):
            if getattr(engine, "voice_update_result", None):
                break
            threading.Event().wait(0.02)
        with mock.patch.object(engine, "reload_models"):
            engine.finish_voice_update()
        with self.assertRaises(core.EngineError) as caught:
            engine.update_voice("Kira", str(self.root / "missing"))
        self.assertEqual(caught.exception.code, "voice_needs_audio")
        engine.running = True
        with self.assertRaises(core.EngineError) as caught:
            engine.update_voice("Kira", str(self.root))
        self.assertEqual(caught.exception.code, "voice_update_in_use")

    def test_update_runs_in_the_background_on_every_checkpoint_then_reloads(self):
        engine = self.engine(selected="Bass")
        engine.emit_state = lambda: None
        engine.config = mock.Mock(device="cpu")
        done = threading.Event()
        calls = []

        def fake(paths, audio, device, backup):
            calls.append(sorted(Path(p).name for p in paths))
            done.set()
            return ["tone_ref"]

        with mock.patch.object(upgrades, "update_voice", side_effect=fake), \
             mock.patch.object(voice_files, "backup_folder", return_value=self.root / "cache" / "voice-backups"):
            engine.update_voice("Kira", str(self.root))
            self.assertTrue(done.wait(5))
            for _ in range(100):
                if getattr(engine, "voice_update_result", None):
                    break
                threading.Event().wait(0.02)
        self.assertEqual(calls, [["Kira-1000s.cvc", "Kira-2000s.cvc"]])
        # still busy, and nothing reported, until tick() takes it up on the command thread
        self.assertEqual(engine.voice_update, "Kira")
        self.assertFalse(any(e[1].get("code") == "voice_updated" for e in engine.events if isinstance(e[1], dict)))
        with self.assertRaises(core.EngineError) as caught:
            engine.load_model(engine.models_by_name["Kira-1000s"])
        self.assertEqual(caught.exception.code, "voice_updating")
        with mock.patch.object(engine, "reload_models") as reload:
            engine.finish_voice_update()
        reload.assert_called_once()
        self.assertIsNone(engine.voice_update)
        self.assertIn(("status", {"code": "voice_updated", "voice": "Kira", "backup": mock.ANY}), engine.events)

    def test_a_voice_needing_a_rebuild_can_still_take_the_quick_update(self):
        voice_files.write_cvc(self.root / "Kira" / "Kira-3000s.cvc", "Kira-3000s", "Kira",
                              decoder_bytes(cfg={"content_hz": None, "tone": 2, "exc": "full"}))
        engine = self.engine(selected="Bass")
        with mock.patch.object(upgrades, "training_audio", return_value="/audio"):
            s = engine.upgrade_status(engine.models_by_name["Kira-3000s"])
        self.assertEqual((s["level"], s["can_update"], s["recordings"]), ("rebuild", True, True))


if __name__ == "__main__":
    unittest.main()
