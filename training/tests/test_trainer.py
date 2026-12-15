"""The training windows' backend (causalvc.trainer): checking the form, the queue, stopping, progress.

    PYTHONPATH=. .venv/bin/python -m unittest discover -s training/tests
"""

import json
import queue
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from causalvc import trainer

ROOT = Path(__file__).resolve().parents[2]


class FakeJob:
    """Stands in for the build process: the test feeds its output."""

    def __init__(self):
        self.lines = queue.Queue()
        self.started = []
        self.stopping = False
        self.alive = False
        self.proc = mock.Mock(returncode=None)
        self.stops = 0

    def running(self):
        return self.alive

    def start(self, **config):
        self.started.append(config)
        self.alive, self.stopping = True, False

    def stop(self):
        self.stops += 1
        self.stopping = True

    def finish(self, code=0):
        self.alive = False
        self.proc.returncode = code
        self.lines.put(None)


class ServiceTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.audio = self.root / "speech"
        self.audio.mkdir()
        for name, path in (("SETTINGS", self.root / "gui.json"), ("QUEUE", self.root / "queue.json"),
                           ("MODELS_DIR", self.root / "models")):
            patcher = mock.patch.object(trainer, name, path)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.events = []
        self.job = FakeJob()
        self.service = trainer.Service(lambda event, data: self.events.append((event, data)), bases=["Mine"], job=self.job)

    def config(self, **changes):
        return {"name": "Kira", "audio": str(self.audio), "batch": 8, "steps": 100, "save_every": 50, "base": "default",
                "device": "cuda:0", "restart": False, "fixes": True, "app_models": "", **changes}

    def state(self):
        return [data for event, data in self.events if event == "state"][-1]

    def errors(self):
        return [data for event, data in self.events if event == "error"]

    def test_update_commands_go_to_the_updater_and_wait_for_builds(self):
        updater = mock.Mock()
        updater.snapshot.return_value = {"state": "available", "version": "v9"}
        service = trainer.Service(lambda event, data: self.events.append((event, data)), bases=[], job=self.job,
                                  updater=updater)
        service.hello()
        self.assertEqual(self.events[0][1]["update"]["version"], "v9")
        service.command("skip_update", {"version": "v9"})
        updater.skip.assert_called_once_with("v9")
        service.command("set_update_check", {"on": False})
        updater.set_check_at_launch.assert_called_once_with(False)
        service.command("get_patch_notes", {})
        updater.load_patch_notes.assert_called_once_with()
        service.command("set_update_check", {"on": "no"})
        self.assertEqual(self.errors()[-1]["code"], "bad_request")
        service.command("start", self.config())
        service.command("install_update", {"pid": 7})
        self.assertEqual(self.errors()[-1]["code"], "busy")
        updater.install.assert_not_called()
        self.job.finish()
        service.pump()
        service.command("install_update", {"pid": 7})
        updater.install.assert_called_once_with(7)

    def test_without_an_updater_update_commands_say_so(self):
        self.service.command("check_update", {})
        self.assertEqual(self.errors()[-1]["code"], "unavailable")

    def test_hello_offers_the_saved_form_and_the_bases(self):
        trainer.save_form(self.config(name="Saved", steps=777))
        self.service.hello()
        event, data = self.events[0]
        self.assertEqual(event, "hello")
        self.assertEqual(data["form"]["name"], "Saved")
        self.assertEqual(data["form"]["steps"], 777)
        self.assertEqual(data["bases"], ["default", "Mine"])
        self.assertEqual(self.state()["phase"], "idle")

    def test_a_damaged_settings_file_falls_back_to_defaults(self):
        (self.root / "gui.json").write_text('{"steps": "lots", "fixes": 1, "name": 5')
        self.assertEqual(trainer.load_form(), trainer.DEFAULT_FORM)
        (self.root / "gui.json").write_text(json.dumps({"steps": True, "fixes": 1, "name": "Ok"}))
        form = trainer.load_form()
        self.assertEqual((form["steps"], form["fixes"], form["name"]), (10000, True, "Ok"))

    def test_noise_training_is_off_unless_asked_and_is_remembered(self):
        self.service.command("start", self.config())
        self.assertFalse(self.job.started[-1]["noise"])
        self.assertFalse(trainer.load_form()["noise"])
        self.service.command("queue", self.config(name="Quiet", noise=True))
        self.assertTrue(self.state()["queue"])
        self.assertTrue(trainer.load_form()["noise"])
        command = []
        with mock.patch.object(trainer.subprocess, "Popen", side_effect=lambda cmd, **_: command.extend(cmd) or mock.MagicMock()), \
                mock.patch.object(trainer.threading, "Thread"):
            trainer.Job().start("Quiet", str(self.audio), 8, 100, 50, "default", "cuda:0", noise=True)
        self.assertEqual(command[command.index("--noise-aug") + 1], "0.6")

    def test_builds_train_in_bfloat16_with_microphone_colour_and_save_averaged_weights(self):
        command = []
        with mock.patch.object(trainer.subprocess, "Popen", side_effect=lambda cmd, **_: command.extend(cmd) or mock.MagicMock()), \
                mock.patch.object(trainer.threading, "Thread"):
            trainer.Job().start("Fast", str(self.audio), 8, 100, 50, "default", "cuda:0")
        self.assertIn("--bf16", command)
        self.assertEqual(command[command.index("--colour-aug") + 1], "0.5")
        self.assertEqual(command[command.index("--ema") + 1], "0.999")

    def test_bad_forms_are_refused_naming_the_field(self):
        for changes, code, field in (
            ({"name": "two words"}, "invalid_name", "name"),
            ({"name": ""}, "invalid_name", "name"),
            ({"audio": str(self.root / "nowhere")}, "missing_audio", "audio"),
            ({"steps": 0}, "invalid_numbers", "steps"),
            ({"batch": "eight"}, "invalid_numbers", "batch"),
            ({"save_every": True}, "invalid_numbers", "save_every"),
        ):
            self.service.command("start", self.config(**changes))
            self.assertEqual((self.errors()[-1]["code"], self.errors()[-1]["field"]), (code, field), changes)
        self.assertEqual(self.job.started, [])

    def test_numbers_typed_as_text_and_unknown_bases_are_accepted(self):
        self.service.command("start", self.config(batch=" 4 ", base="Gone"))
        self.assertEqual(self.job.started[0]["batch"], 4)
        self.assertEqual(self.job.started[0]["base"], "default")
        self.assertEqual(json.loads((self.root / "gui.json").read_text())["batch"], 4)

    def test_a_pasted_path_keeps_working_with_quotes_and_spaces(self):
        self.service.command("start", self.config(audio=f' "{self.audio}" \n'))
        self.assertEqual(self.errors(), [])
        self.assertEqual(self.job.started[0]["audio"], str(self.audio))

    def test_progress_moves_the_phase_and_noise_stays_out_of_the_log(self):
        self.service.command("start", self.config())
        self.assertEqual(self.state()["phase"], "starting")
        for line in ("UserWarning: something", "loading base", "step 10/100 (10%)  elapsed 0:05  remaining 0:45  2.00 it/s"):
            self.job.lines.put(line)
        self.service.pump()
        self.assertEqual([data["text"] for event, data in self.events if event == "log"], ["loading base"])
        self.assertEqual(self.state()["phase"], "training")
        self.assertEqual(self.state()["progress"], {"step": 10, "total": 100, "percent": 10, "elapsed": "0:05",
                                                    "remaining": "0:45", "rate": 2.0})
        self.job.finish(0)
        self.service.pump()
        self.assertEqual((self.state()["phase"], self.state()["exit_code"]), ("finished", 0))

    def test_queued_builds_run_in_order_and_can_be_removed(self):
        self.service.command("queue", self.config(name="A"))  # idle: starts at once
        self.service.command("queue", self.config(name="B"))
        self.service.command("queue", self.config(name="C"))
        self.assertEqual([c["name"] for c in self.state()["queue"]], ["B", "C"])
        queued = [data for event, data in self.events if event == "queued"]
        self.assertEqual(queued, [{"name": "B", "position": 1}, {"name": "C", "position": 2}])  # not A: it started
        self.service.command("start", self.config(name="D"))
        self.assertEqual(self.errors()[-1]["code"], "busy")
        self.service.command("remove", {"index": 0})
        self.service.command("remove", {"index": 5})
        self.assertEqual(self.errors()[-1]["code"], "bad_request")
        self.job.finish(0)
        self.service.pump()
        self.assertEqual([c["name"] for c in self.job.started], ["A", "C"])
        self.assertEqual(self.state()["current"]["name"], "C")
        self.assertEqual(self.state()["queue"], [])

    def test_stopping_saves_first_and_keeps_the_queue_waiting(self):
        self.service.command("queue", self.config(name="A"))
        self.service.command("queue", self.config(name="B"))
        self.service.command("stop", {})
        self.assertEqual(self.state()["phase"], "stopping")
        self.service.command("stop", {})
        self.assertEqual(self.job.stops, 2)  # the second ends it at once (Job.stop)
        self.job.finish(-9)
        self.service.pump()
        self.assertEqual(self.state()["phase"], "stopped")
        self.assertEqual([c["name"] for c in self.job.started], ["A"])
        self.assertEqual([c["name"] for c in self.state()["queue"]], ["B"])

    def test_queued_builds_can_be_reordered(self):
        for name in "ABCD":
            self.service.command("queue", self.config(name=name))  # A runs; B, C, D wait
        self.service.command("move", {"from": 2, "to": 0})
        self.assertEqual([c["name"] for c in self.state()["queue"]], ["D", "B", "C"])
        self.service.command("move", {"from": 0, "to": 2})
        self.assertEqual([c["name"] for c in self.state()["queue"]], ["B", "C", "D"])
        for bad in ({"from": 0, "to": 3}, {"from": True, "to": 0}, {}):
            self.service.command("move", bad)
            self.assertEqual(self.errors()[-1]["code"], "bad_request")

    def test_build_now_saves_the_running_build_and_resumes_it_next(self):
        self.service.command("queue", self.config(name="A", restart=True))
        self.service.command("queue", self.config(name="B"))
        self.service.command("queue", self.config(name="C"))
        self.service.command("build_now", {"index": 1})
        self.assertEqual(self.job.stops, 1)  # saves a checkpoint first, not killed
        self.assertEqual(self.state()["phase"], "stopping")
        self.assertEqual(self.state()["next"], {"name": "C", "steps": 100})
        self.assertEqual([c["name"] for c in self.state()["queue"]], ["A", "B"])
        self.job.finish(-15)
        self.service.pump()
        self.assertEqual(self.job.started[-1]["name"], "C")
        self.assertEqual((self.state()["phase"], self.state()["next"]), ("starting", None))
        self.job.finish(0)
        self.service.pump()
        self.assertEqual(self.job.started[-1]["name"], "A")
        self.assertFalse(self.job.started[-1]["restart"])  # resumes instead of starting over

    def test_build_now_when_idle_starts_at_once(self):
        self.service.command("queue", self.config(name="A"))
        self.service.command("queue", self.config(name="B"))
        self.service.command("stop", {})
        self.job.finish(-15)
        self.service.pump()
        self.service.command("build_now", {"index": 0})
        self.assertEqual([c["name"] for c in self.job.started], ["A", "B"])
        self.assertEqual(self.state()["queue"], [])

    def test_stop_during_a_switch_cancels_it_without_ending_the_build_at_once(self):
        self.service.command("queue", self.config(name="A"))
        self.service.command("queue", self.config(name="B"))
        self.service.command("build_now", {"index": 0})
        self.service.command("stop", {})
        self.assertEqual(self.job.stops, 1)
        self.assertIsNone(self.state()["next"])
        self.assertEqual([c["name"] for c in self.state()["queue"]], ["B", "A"])
        self.job.finish(-15)
        self.service.pump()
        self.assertEqual(self.state()["phase"], "stopped")
        self.assertEqual(len(self.job.started), 1)

    def saved_file(self):
        path = self.root / "queue.json"
        return [(c["name"], c["restart"]) for c in json.loads(path.read_text())] if path.exists() else None

    def reopen(self):
        self.events, self.job = [], FakeJob()
        self.service = trainer.Service(lambda event, data: self.events.append((event, data)), bases=["Mine"], job=self.job)
        self.service.hello()

    def test_the_queue_is_saved_and_offered_again_without_starting(self):
        self.service.command("queue", self.config(name="A", restart=True))
        self.service.command("queue", self.config(name="B", restart=True))
        self.service.command("queue", self.config(name="C"))
        # The running build resumes from its checkpoint; the waiting ones keep their choice to start over.
        self.assertEqual(self.saved_file(), [("A", False), ("B", True), ("C", False)])
        self.service.close()  # the window closes: A saves a checkpoint and stops
        self.reopen()
        self.assertEqual([c["name"] for c in self.state()["saved"]], ["A", "B", "C"])
        self.assertEqual((self.state()["queue"], self.job.started), ([], []))
        self.service.command("queue", self.config(name="D"))  # a new build runs; the saved ones still wait
        self.assertEqual(self.saved_file(), [("D", False), ("A", False), ("B", True), ("C", False)])
        self.service.command("resume_queue", {})
        self.assertEqual([c["name"] for c in self.state()["queue"]], ["A", "B", "C"])
        self.assertEqual(self.state()["saved"], [])
        self.job.finish(0)
        self.service.pump()
        self.assertEqual((self.job.started[-1]["name"], self.job.started[-1]["restart"]), ("A", False))
        self.assertEqual(self.saved_file(), [("A", False), ("B", True), ("C", False)])

    def test_resuming_when_idle_starts_the_first_and_missing_datasets_stay_saved(self):
        gone = self.config(name="Gone", audio=str(self.root / "unmounted"))
        (self.root / "queue.json").write_text(json.dumps([self.config(name="A"), gone, self.config(name="B"), "junk"]))
        self.reopen()
        self.assertEqual([c["name"] for c in self.state()["saved"]], ["A", "Gone", "B"])
        self.service.command("resume_queue", {})
        self.assertEqual([c["name"] for c in self.job.started], ["A"])
        self.assertEqual([c["name"] for c in self.state()["queue"]], ["B"])
        self.assertEqual([c["name"] for c in self.state()["saved"]], ["Gone"])
        self.assertEqual((self.errors()[-1]["code"], self.errors()[-1]["names"]), ("missing_saved", ["Gone"]))
        self.service.command("discard_queue", {})
        self.assertEqual(self.state()["saved"], [])
        self.assertEqual(self.saved_file(), [("A", False), ("B", False)])

    def test_finished_and_stopped_builds_leave_the_saved_queue(self):
        self.service.command("queue", self.config(name="A"))
        self.job.finish(0)
        self.service.pump()
        self.assertIsNone(self.saved_file())  # nothing left to do: no file
        self.service.command("queue", self.config(name="B"))
        self.service.command("queue", self.config(name="C"))
        self.service.command("stop", {})
        self.job.finish(-15)
        self.service.pump()
        self.assertEqual(self.saved_file(), [("C", False)])  # stopped on purpose: B is not resumed

    def test_a_switch_saves_each_build_once(self):
        self.service.command("queue", self.config(name="A"))
        self.service.command("queue", self.config(name="B"))
        self.service.command("build_now", {"index": 0})
        self.assertEqual(self.saved_file(), [("B", False), ("A", False)])
        self.service.command("stop", {})  # cancels the switch: B waits at the front, A is saving
        self.assertEqual(self.saved_file(), [("B", False), ("A", False)])

    def test_a_failed_build_stops_the_queue(self):
        self.service.command("queue", self.config(name="A"))
        self.service.command("queue", self.config(name="B"))
        self.job.finish(1)
        self.service.pump()
        self.assertEqual((self.state()["phase"], self.state()["exit_code"]), ("failed", 1))
        self.assertEqual(len(self.job.started), 1)

    def test_started_builds_are_saved_and_listed_for_resuming(self):
        self.service.command("start", self.config(name="Kira", batch=4, steps=5000, save_every=1000,
                                                  base="Mine", noise=True, colour=False))
        run_dir = self.root / "models" / "voice-Kira"
        self.assertTrue((run_dir / "build.json").is_file())
        (run_dir / "last.pt").write_bytes(b"ck")
        (run_dir / "step.txt").write_text("2500", encoding="utf-8")
        self.job.finish(0)
        self.service.pump()

        runs = [data["runs"] for event, data in self.events if event == "runs"][-1]
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["name"], "Kira")
        self.assertEqual(runs[0]["step"], 2500)
        self.assertTrue(runs[0]["has_checkpoint"])
        self.assertTrue(runs[0]["audio_exists"])
        self.assertEqual(runs[0]["config"]["batch"], 4)
        self.assertEqual(runs[0]["config"]["steps"], 5000)
        self.assertEqual(runs[0]["config"]["save_every"], 1000)
        self.assertEqual(runs[0]["config"]["base"], "Mine")
        self.assertTrue(runs[0]["config"]["noise"])
        self.assertFalse(runs[0]["config"]["colour"])

        self.events.clear()
        self.service.hello()
        self.assertEqual(self.events[0][0], "hello")
        self.assertEqual(self.events[0][1]["runs"][0]["name"], "Kira")

    def test_legacy_runs_recover_config_from_args_and_step_from_voices(self):
        run_dir = self.root / "models" / "voice-Legacy"
        (run_dir / "voices").mkdir(parents=True)
        (run_dir / "last.pt").write_bytes(b"ck")
        (run_dir / "voices" / "Legacy-1000s.cvc").write_bytes(b"v1")
        (run_dir / "voices" / "Legacy-3500s.cvc").write_bytes(b"v2")
        (run_dir / "args.json").write_text(json.dumps({
            "voice": [f"Legacy={self.audio}"],
            "batch": 12,
            "steps": 8000,
            "save_every": 2000,
            "device": "cuda:1",
            "noise_aug": 0.6,
            "colour_aug": 0.0,
        }), encoding="utf-8")
        # Non-voice folders (like a base) are ignored.
        (self.root / "models" / "v4ft-wide").mkdir(parents=True)
        (self.root / "models" / "v4ft-wide" / "last.pt").write_bytes(b"base")

        self.service.command("list_runs", {})
        runs = [data["runs"] for event, data in self.events if event == "runs"][-1]
        self.assertEqual([r["name"] for r in runs], ["Legacy"])
        self.assertEqual(runs[0]["step"], 3500)
        self.assertEqual(runs[0]["config"]["audio"], str(self.audio))
        self.assertEqual(runs[0]["config"]["batch"], 12)
        self.assertEqual(runs[0]["config"]["steps"], 8000)
        self.assertEqual(runs[0]["config"]["save_every"], 2000)
        self.assertEqual(runs[0]["config"]["device"], "cuda:1")
        self.assertTrue(runs[0]["config"]["noise"])
        self.assertFalse(runs[0]["config"]["colour"])

    def test_delete_run_removes_idle_training_and_refuses_active_or_invalid(self):
        self.service.command("queue", self.config(name="Active"))
        self.service.command("queue", self.config(name="Queued"))
        queued_dir = self.root / "models" / "voice-Queued"
        queued_dir.mkdir(parents=True, exist_ok=True)
        (queued_dir / "last.pt").write_bytes(b"ck")

        self.service.command("delete_run", {"name": "Active"})
        self.assertEqual(self.errors()[-1]["code"], "run_busy")
        self.service.command("delete_run", {"name": "Queued"})
        self.assertEqual(self.errors()[-1]["code"], "run_busy")
        self.service.command("delete_run", {"name": "../escape"})
        self.assertEqual(self.errors()[-1]["code"], "invalid_name")
        self.service.command("delete_run", {"name": "Missing"})
        self.assertEqual(self.errors()[-1]["code"], "missing_run")

        # Stop Active and remove Queued, then delete both.
        self.service.command("remove", {"index": 0})
        self.service.command("delete_run", {"name": "Queued"})
        self.assertFalse(queued_dir.exists())
        self.job.finish(0)
        self.service.pump()
        self.service.command("delete_run", {"name": "Active"})
        self.assertFalse((self.root / "models" / "voice-Active").exists())
        runs = [data["runs"] for event, data in self.events if event == "runs"][-1]
        self.assertEqual(runs, [])

    def test_delete_runs_clears_multiple_and_skips_busy(self):
        for name in ("One", "Two", "Three"):
            d = self.root / "models" / f"voice-{name}"
            d.mkdir(parents=True)
            (d / "last.pt").write_bytes(b"ck")
        self.service.command("start", self.config(name="One"))

        self.service.command("delete_runs", {"names": []})
        self.assertEqual(self.errors()[-1]["code"], "bad_request")
        self.service.command("delete_runs", {"names": ["Two", "../bad"]})
        self.assertEqual(self.errors()[-1]["code"], "invalid_name")
        self.assertTrue((self.root / "models" / "voice-Two").exists())

        # Deleting a mix of idle and busy runs removes the idle ones and reports the busy one.
        self.service.command("delete_runs", {"names": ["One", "Two", "Three", "Two"]})
        self.assertEqual(self.errors()[-1]["code"], "run_busy")
        self.assertTrue((self.root / "models" / "voice-One").exists())
        self.assertFalse((self.root / "models" / "voice-Two").exists())
        self.assertFalse((self.root / "models" / "voice-Three").exists())
        runs = [data["runs"] for event, data in self.events if event == "runs"][-1]
        self.assertEqual([r["name"] for r in runs], ["One"])


class CloseTest(unittest.TestCase):
    def test_closing_the_window_saves_a_checkpoint_instead_of_killing(self):
        job = FakeJob()
        job.alive = True
        job.proc.wait = mock.Mock()
        with mock.patch.object(trainer, "QUEUE", Path(tempfile.mkdtemp()) / "queue.json"):
            service = trainer.Service(lambda *_: None, bases=[], job=job)
        service.close()
        self.assertEqual(job.stops, 1)
        job.proc.wait.assert_called_once()
        job.proc.kill.assert_not_called()


class ProcessTest(unittest.TestCase):
    def test_the_service_speaks_json_lines_and_exits_when_its_window_closes(self):
        folder = tempfile.mkdtemp()
        code = (
            "import sys; from pathlib import Path; from causalvc import trainer, update\n"
            f"trainer.SETTINGS = Path({folder!r}) / 'gui.json'; trainer.QUEUE = Path({folder!r}) / 'queue.json'; trainer.MODELS_DIR = Path({folder!r}) / 'models'\n"
            "trainer.torch_gpus = lambda: [{'id': 'cuda:0', 'label': 'Test GPU'}]\n"
            "update.Updater.launch = lambda self: None\n"
            "sys.stdout.reconfigure(encoding='utf-8'); trainer.main()\n"
        )
        commands = json.dumps({"cmd": "start", "args": {"name": "bad name"}}) + "\nnot json\n"
        result = subprocess.run([sys.executable, "-c", code], input=commands, capture_output=True, text=True,
                                timeout=60, cwd=ROOT, env={"PYTHONPATH": str(ROOT), "PATH": ""})
        events = [json.loads(line) for line in result.stdout.splitlines()]
        names = [event["event"] for event in events]
        self.assertEqual(names[:2], ["hello", "state"])
        self.assertIn({"event": "gpus", "data": {"gpus": [{"id": "cuda:0", "label": "Test GPU"}]}}, events)
        self.assertIn("invalid_name", [event["data"].get("code") for event in events if event["event"] == "error"])
        self.assertEqual(result.returncode, 0, result.stderr)


class GuiFilterTest(unittest.TestCase):
    def test_filter_runs_by_query_and_status(self):
        from causalvc.gui import filter_runs

        runs = [
            {"name": "Kira-v2-clean", "step": 2500, "has_checkpoint": True, "audio_exists": True, "config": {"steps": 10000}},
            {"name": "Kira-fresh", "step": 0, "has_checkpoint": False, "audio_exists": True, "config": {"steps": 10000}},
            {"name": "Nova-final", "step": 10000, "has_checkpoint": True, "audio_exists": True, "config": {"steps": 10000}},
            {"name": "Old-voice", "step": 4000, "has_checkpoint": True, "audio_exists": False, "config": {"steps": 10000}},
        ]
        self.assertEqual([r["name"] for r in filter_runs(runs, "kira clean")], ["Kira-v2-clean"])
        self.assertEqual([r["name"] for r in filter_runs(runs, "", "In progress")],
                         ["Kira-v2-clean", "Kira-fresh", "Old-voice"])
        self.assertEqual([r["name"] for r in filter_runs(runs, "", "Finished")], ["Nova-final"])
        self.assertEqual([r["name"] for r in filter_runs(runs, "", "Missing recordings")], ["Old-voice"])
        self.assertEqual([r["name"] for r in filter_runs(runs, "old", "Missing recordings")], ["Old-voice"])
        self.assertEqual(filter_runs(runs, "kira", "Finished"), [])


if __name__ == "__main__":
    unittest.main()
