"""A standing output backlog drains by dropping blocks of silence only.

If inference falls behind for a moment, the audio that piled up stays
queued for the rest of the session (input and output run at the same rate),
adding up to several chunks of delay.  Dropping silent blocks while too much
is queued shortens a pause instead, which is inaudible.
"""

import queue
import unittest
from unittest import mock

import numpy as np

from engine import core
from tools.audio_fifo import AudioFrameFifo

RATE = 48000


def engine_with_fifo(block_time=0.14):
    from tests.test_engine_pipeline import passthrough_engine

    engine = passthrough_engine(block_time=block_time)
    engine.output_queue = AudioFrameFifo(1, max_frames=engine.block_frame * 4)
    engine.native_input_fifo = None
    engine.file_audio_source = None
    engine.settings.input_source = "microphone"
    engine.latest_infer_time = 25
    engine.running = True
    return engine


def drain(fifo, frames):
    fifo.read(frames)


class BacklogTrimTest(unittest.TestCase):
    def setUp(self):
        self.engine = engine_with_fifo()
        self.block = self.engine.block_frame
        self.silence = np.zeros(self.block, dtype=np.float32)
        self.speech = (0.1 * np.sin(np.arange(self.block) / 5)).astype(np.float32)

    def limit(self):
        return self.block + int(core.BACKLOG_MARGIN_SECONDS * RATE)

    def test_silence_drains_a_backlog(self):
        fifo = self.engine.output_queue
        fifo.write(np.zeros((self.block * 4, 1), np.float32))  # 560 ms stuck
        for _ in range(6):  # real time: one block in, one block out
            self.engine.queue_output(fifo, self.silence)
            drain(fifo, self.block)
        self.assertLess(fifo.available_frames, self.limit())
        self.assertGreater(self.engine.trimmed_frames, 0)

    def test_speech_is_never_dropped(self):
        fifo = self.engine.output_queue
        fifo.write(np.zeros((self.block * 3, 1), np.float32))
        before = fifo.available_frames
        self.engine.queue_output(fifo, self.speech)
        self.assertEqual(fifo.available_frames, before + self.block)
        self.assertEqual(self.engine.trimmed_frames, 0)

    def test_a_normal_queue_keeps_its_silence(self):
        fifo = self.engine.output_queue
        self.engine.note_read_period(fifo, 480)  # the device reads 10 ms at a time
        fifo.write(np.zeros((480, 1), np.float32))  # usual leftover: up to a period
        self.engine.queue_output(fifo, self.silence)
        self.assertEqual(fifo.available_frames, 480 + self.block)
        self.assertEqual(self.engine.trimmed_frames, 0)

    def test_a_stall_shorter_than_a_block_does_not_stay_as_delay(self):
        engine = engine_with_fifo(block_time=0.04)
        engine.latest_infer_time = 5  # a GPU with Fast replay: BACKLOG_MARGIN_SECONDS sets the margin
        fifo, block, period = engine.output_queue, engine.block_frame, 480
        silence = np.zeros(block, dtype=np.float32)

        def one_block():  # real time: the worker writes a block, then the device reads it in periods
            before = fifo.available_frames
            engine.queue_output(fifo, silence)
            for _ in range(block // period):
                engine.note_read_period(fifo, period)
                fifo.read(period)
            return before

        for _ in range(3):
            self.assertEqual(one_block(), 0)  # steady state: nothing waiting when a block is written
        fifo.write(np.zeros((int(0.05 * RATE), 1), np.float32))  # a 50 ms stall: under a block plus margin
        waits = [one_block() for _ in range(4)]
        limit = int(core.BACKLOG_MARGIN_SECONDS * RATE) + period
        self.assertEqual(waits[0], int(0.05 * RATE))
        self.assertLessEqual(waits[1], limit)  # caught up on the next silence, keeping the margin
        self.assertEqual(waits[-1], waits[1])
        self.assertEqual(engine.trimmed_frames, int(0.05 * RATE) - limit)

    def test_a_partial_trim_keeps_the_rest_of_the_silence_and_then_speech_whole(self):
        fifo = self.engine.output_queue
        self.engine.latest_infer_time = 5
        backlog = int(core.BACKLOG_MARGIN_SECONDS * RATE) + 1000
        fifo.write(np.zeros((backlog, 1), np.float32))
        self.engine.queue_output(fifo, self.silence)
        self.assertEqual(self.engine.trimmed_frames, 1000)
        self.assertEqual(fifo.available_frames, backlog + self.block - 1000)
        before = fifo.available_frames
        self.engine.queue_output(fifo, self.speech)
        self.assertEqual(fifo.available_frames, before + self.block)

    def test_margin_grows_with_slow_inference(self):
        fifo = self.engine.output_queue
        self.engine.latest_infer_time = 80  # margin 2 x 80 ms = 160 ms instead of BACKLOG_MARGIN_SECONDS
        fifo.write(np.zeros((int(0.15 * RATE), 1), np.float32))
        self.engine.queue_output(fifo, self.silence)
        self.assertEqual(self.engine.trimmed_frames, 0)
        fifo.write(np.zeros((int(0.1 * RATE), 1), np.float32))
        self.engine.queue_output(fifo, self.silence)
        self.assertGreater(self.engine.trimmed_frames, 0)
        self.assertEqual(fifo.available_frames - self.engine.block_frame + self.engine.trimmed_frames,
                         int(0.15 * RATE) + self.engine.block_frame + int(0.1 * RATE))

    def test_file_playback_is_left_alone(self):
        fifo = self.engine.output_queue
        self.engine.settings.input_source = "file"
        fifo.write(np.zeros((self.block * 3, 1), np.float32))
        self.engine.queue_output(fifo, self.silence)
        self.assertEqual(self.engine.trimmed_frames, 0)

    def test_alsa_block_queue_is_trimmed_too(self):
        blocks = queue.Queue(maxsize=3)
        for _ in range(3):
            blocks.put(self.silence)
        self.engine.queue_output(blocks, self.silence)
        self.assertEqual(blocks.qsize(), 3)
        self.assertEqual(self.engine.trimmed_frames, self.block)

    def test_queued_ms_counts_input_and_output(self):
        self.engine.native_input_fifo = AudioFrameFifo(1)
        self.engine.native_input_fifo.write(np.zeros((4800, 1), np.float32))
        self.engine.output_queue.write(np.zeros((9600, 1), np.float32))
        self.assertEqual(self.engine.queued_ms(), 300)
        self.engine.running = False
        self.assertIsNone(self.engine.queued_ms())

    def test_neural_silence_floor_drains_backlog_and_whispers_stay(self):
        fifo = self.engine.output_queue
        fifo.write(np.zeros((self.block * 4, 1), np.float32))
        rng = np.random.default_rng(7)
        neural_silence = (rng.uniform(-4e-4, 4e-4, self.block)).astype(np.float32)  # ~ -68 dBFS
        for _ in range(6):
            self.engine.queue_output(fifo, neural_silence)
            drain(fifo, self.block)
        self.assertLess(fifo.available_frames, self.limit())
        self.assertGreater(self.engine.trimmed_frames, 0)

        whisper = (5.6e-3 * np.sin(np.arange(self.block) / 7)).astype(np.float32)  # ~ -45 dBFS
        fifo.write(np.zeros((self.block * 3, 1), np.float32))
        trimmed_before = self.engine.trimmed_frames
        self.engine.queue_output(fifo, whisper)
        self.assertEqual(self.engine.trimmed_frames, trimmed_before)

    def test_dropping_nonzero_silence_ramps_seam_without_click(self):
        fifo = self.engine.output_queue
        prev = np.full(self.block, 4e-4, dtype=np.float32)
        self.engine.queue_output(fifo, prev)
        fifo.write(np.zeros((self.block * 3, 1), np.float32))
        dropped = np.full(self.block, 4e-4, dtype=np.float32)
        self.engine.queue_output(fifo, dropped)  # dropped over backlog
        drain(fifo, self.block * 4)  # drain existing queued audio so next block is kept
        nxt = np.full(self.block, -4e-4, dtype=np.float32)
        self.engine.queue_output(fifo, nxt)
        kept = fifo.read(self.block)[:, 0]
        self.assertAlmostEqual(float(kept[0]), 4e-4, places=6)
        self.assertAlmostEqual(float(kept[core.BACKLOG_RAMP_SAMPLES]), -4e-4, places=6)
        self.assertLess(float(np.max(np.abs(np.diff(kept[: core.BACKLOG_RAMP_SAMPLES + 1])))), 2e-5)

    def test_output_and_monitor_targets_track_trim_seams_independently(self):
        out_fifo = self.engine.output_queue
        mon_fifo = AudioFrameFifo(1, max_frames=self.block * 4)
        out_fifo.write(np.zeros((self.block * 4, 1), np.float32))
        dc = np.full(self.block, 3e-4, dtype=np.float32)
        self.engine.queue_output(out_fifo, dc)  # dropped on out_fifo
        self.engine.queue_output(mon_fifo, dc)  # kept on mon_fifo (no backlog)
        mon_kept = mon_fifo.read(self.block)[:, 0]
        np.testing.assert_allclose(mon_kept, dc)

    def test_lowcut_scratch_hook_is_removed(self):
        self.assertFalse(hasattr(core, "LowCut"))



class UnderrunCounterTest(unittest.TestCase):
    """The output callback counts the times it found too little audio queued."""

    def setUp(self):
        self.engine = engine_with_fifo()
        self.engine.output_flowing = False
        self.engine.output_underruns = 0
        self.engine.output_selectors = []
        self.period = 1024

    def callback(self):
        out = np.zeros((self.period, 2), np.float32)
        self.engine.output_audio_callback(out, self.period, None, None)

    def test_waiting_for_the_first_chunk_is_not_an_underrun(self):
        for _ in range(5):
            self.callback()
        self.assertEqual(self.engine.output_underruns, 0)

    def test_running_dry_after_audio_started_counts(self):
        self.engine.output_queue.write(np.full((1500, 1), 0.1, np.float32))
        self.callback()  # full period
        self.callback()  # 476 left: short
        self.callback()  # empty
        self.assertEqual(self.engine.output_underruns, 2)

    def test_not_counted_once_stopped(self):
        self.engine.output_queue.write(np.full((1024, 1), 0.1, np.float32))
        self.callback()
        self.engine.running = False
        self.callback()
        self.assertEqual(self.engine.output_underruns, 0)



class OutputGapTest(unittest.TestCase):
    """An output that runs dry, or skips ahead past dropped frames, glides instead of clicking."""

    def setUp(self):
        self.engine = engine_with_fifo(block_time=0.02)
        self.engine.output_selectors = None
        self.engine.recorder = type("Recorder", (), {"enqueue": lambda *_: None})()
        self.tone = (0.5 * np.sin(np.arange(48000) * 2 * np.pi * 220 / RATE)).astype(np.float32)

    def play(self, frames):
        outdata = np.zeros((frames, 1), np.float32)
        self.engine.output_audio_callback(outdata, frames, None, None)
        return outdata[:, 0]

    def largest_step(self, played):
        return float(np.max(np.abs(np.diff(played))))

    def test_an_underrun_and_the_recovery_have_no_step(self):
        fifo = self.engine.output_queue
        smooth = float(np.max(np.abs(np.diff(self.tone))))  # the tone's own largest sample step
        fifo.write(self.tone[:960])
        played = [self.play(256) for _ in range(5)]  # the 5th callback finds only 192 frames
        fifo.write(self.tone[2000:2960])  # audio resumes mid-waveform
        played += [self.play(256) for _ in range(3)]
        played = np.concatenate(played)[300:]  # after the stream's own first fade-in
        self.assertGreater(self.engine.output_underruns, 0)
        self.assertLess(self.largest_step(played), 2 * smooth)

    def test_frames_dropped_from_a_full_queue_are_blended_over(self):
        fifo = self.engine.output_queue
        smooth = float(np.max(np.abs(np.diff(self.tone))))
        fifo.write(self.tone[:512])
        played = [self.play(256)]
        fifo.write(self.tone[1000 : 1000 + fifo.max_frames])  # overflows: the oldest frames are dropped
        played += [self.play(256) for _ in range(3)]
        played = np.concatenate(played)[100:]
        self.assertLess(self.largest_step(played), 2 * smooth)


class FitBlockTest(unittest.TestCase):
    """Without Fast GPU replay, a chunk the device can't convert in time is lengthened."""

    def engine(self, seconds_per_block):
        import torch

        engine = engine_with_fifo(block_time=0.02)
        engine.config = type("Config", (), {"device": "cpu"})()
        engine.status = lambda *_, **__: None
        calls = []

        class Voice:
            def process(self, block):
                calls.append(block.shape[0])
                core.time.sleep(seconds_per_block)
                return block

            def reset_stream_state(self):
                pass

            def warm(self, frames):
                calls.append(("warm", frames))

        engine.voice = Voice()
        engine.calls = calls
        engine.input_wav = torch.zeros(2 * engine.block_frame)
        return engine

    def test_a_device_that_keeps_up_keeps_its_chunk(self):
        engine = self.engine(0.002)
        engine.fit_block_to_device(480)
        self.assertEqual(engine.block_frame, 960)
        self.assertAlmostEqual(engine.settings.block_time, 0.02)

    def test_a_slow_device_gets_a_longer_chunk(self):
        engine = self.engine(0.018)  # 18 ms for a 20 ms chunk: needs 30 ms at 60%
        engine.fit_block_to_device(480)
        self.assertGreaterEqual(engine.block_frame, 1440)
        self.assertEqual(engine.block_frame % 960, 0)  # whole 20 ms steps, as the apps offer
        self.assertAlmostEqual(engine.settings.block_time, engine.block_frame / RATE)
        self.assertEqual(engine.input_wav.shape[0], 2 * engine.block_frame)
        self.assertIn(("warm", engine.block_frame), engine.calls)

    def test_a_raised_chunk_is_not_saved_and_ends_with_the_run(self):
        engine = self.engine(0.018)
        engine.fit_block_to_device(480)
        self.assertGreater(engine.settings.block_time, 0.02)  # this run uses (and shows) the raised chunk
        saved = []
        with mock.patch.object(core, "save_settings", lambda settings: saved.append(settings.block_time)):
            engine.save_global_settings()
        self.assertEqual(saved, [0.02])  # the chunk as chosen
        engine.running = False
        with mock.patch.object(engine, "stop_file_playback", side_effect=RuntimeError("stop reached")):
            with self.assertRaises(RuntimeError):
                engine.stop()
        self.assertAlmostEqual(engine.settings.block_time, 0.02)
        self.assertIsNone(engine.requested_block_time)

if __name__ == "__main__":
    unittest.main()
