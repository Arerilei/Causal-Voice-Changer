"""The output starts with enough audio in reserve for a late chunk, and gives back what it doesn't need."""

import unittest
from unittest import mock

import numpy as np

from engine import core
from tests.test_output_backlog import RATE, engine_with_fifo
from tools import audio_fifo, output_reserve

BLOCK = 480


class Clock:
    def __init__(self):
        self.now = 100.0

    def perf_counter(self):
        return self.now

    def monotonic(self):
        return self.now


class OutputReserveTest(unittest.TestCase):
    """The real queue on a made-up clock: a device reading ``period`` frames at a time, 10 ms chunks."""

    def setUp(self):
        self.clock = Clock()
        for module in (core, audio_fifo):
            patch = mock.patch.object(module, "time", self.clock)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.object(core, "printt", lambda *_: None)
        patch.start()
        self.addCleanup(patch.stop)
        self.engine = engine_with_fifo(block_time=0.01)
        self.assertEqual(self.engine.block_frame, BLOCK)
        self.engine.output_selectors = None
        self.engine.recorder = type("Recorder", (), {"enqueue": lambda *_: None})()
        self.engine.latest_infer_time = 4
        self.engine.recent_infer_peak_s = 0.0
        self.engine.output_flowing = False
        self.engine.output_underruns = 0
        self.captured, self.pending, self.free = 0, [], 0.0

    def play(self, seconds, period, talking=True, late=lambda n: 0.0, convert=0.0045):
        """Run the stream on; returns the gaps it had."""
        before = self.engine.output_underruns
        block = np.full(BLOCK, 0.1 if talking else 0.0, np.float32)
        chunks = 0
        for _ in range(int(seconds * RATE / period)):
            callback = self.clock.now
            while self.pending and self.pending[0][0] <= callback:
                self.clock.now, audio = self.pending.pop(0)
                self.engine.queue_output(self.engine.output_queue, audio)
            self.clock.now = callback
            self.engine.output_audio_callback(np.zeros((period, 1), np.float32), period, None, None)
            self.captured += period
            while self.captured >= BLOCK:
                self.captured -= BLOCK
                self.free = max(callback, self.free) + convert + late(chunks)
                self.pending.append((self.free, block))
                chunks += 1
            self.clock.now = callback + period / RATE
        return self.engine.output_underruns - before

    def delay(self):
        """Frames between the input and the output."""
        return self.engine.output_queue.available_frames + self.captured + BLOCK * len(self.pending)

    def test_a_stream_starts_without_gaps(self):
        for period in (64, 128, 240, 256, 480):
            with self.subTest(period=period):
                self.setUp()
                # every 50th chunk takes 2 ms longer
                self.assertEqual(self.play(10, period, late=lambda n: 0.002 * (n % 50 == 49)), 0)
                self.assertLessEqual(self.delay(), 0.0205 * RATE)

    def test_a_freeze_does_not_stay_as_delay(self):
        for period in (64, 128, 256):
            with self.subTest(period=period):
                self.setUp()
                self.play(8, period)
                usual = self.delay()
                self.play(8, period, late=lambda n: 0.02 * (n == 100))
                self.assertGreater(self.delay(), usual + 0.004 * RATE)  # talking: nothing is cut
                self.play(0.5, period, talking=False)
                self.assertLess(abs(self.delay() - usual), period + 0.002 * RATE)
                self.assertEqual(self.play(10, period, late=lambda n: 0.002 * (n % 50 == 49)), 0)

    def test_speech_is_never_cut(self):
        self.play(8, 256)
        self.play(20, 256, late=lambda n: 0.02 * (n == 100))
        self.assertEqual(self.engine.trimmed_frames, 0)

    def test_chunks_that_keep_coming_late_keep_their_reserve(self):
        def late(n):  # every 3 s, more than the reserve covers
            return 0.009 * (n % 300 == 299)

        def talk_and_pause(period):
            return self.play(5, period, late=late) + self.play(0.5, period, talking=False)

        for period in (128, 256, 512):
            with self.subTest(period=period):
                self.setUp()
                for _ in range(16):  # at 512 only one late chunk in four falls where it leaves a gap
                    talk_and_pause(period)
                self.assertEqual(sum(talk_and_pause(period) for _ in range(6)), 0)

    def test_a_changed_device_buffer_settles_at_its_own_delay(self):
        def late(n):
            return 0.002 * (n % 50 == 49)

        for before, after in ((512, 64), (512, 256), (256, 128), (128, 256), (64, 512)):
            with self.subTest(before=before, after=after):
                self.setUp()
                self.play(10, after, late=late)
                usual = self.delay()
                self.setUp()
                self.play(8, before, late=late)
                for _ in range(6):
                    self.play(1.5, after, late=late)
                    self.play(0.3, after, talking=False, late=late)
                self.assertLess(self.delay(), usual + after + 0.002 * RATE)
                self.assertEqual(self.play(10, after, late=late), 0)

    def test_one_odd_read_does_not_give_the_reserve_away(self):
        fifo = self.engine.output_queue
        reserve = output_reserve.OutputReserve(fifo, RATE, BLOCK)
        fifo.write(np.zeros((1000, 1), np.float32))
        spare = []
        for n in range(3000):  # 256 frames at a time, once 512; every chunk comes just after a read
            frames = 512 if n == 1000 else 256
            fifo.write(np.zeros((frames, 1), np.float32))
            fifo.read(frames)
            self.clock.now += 256 / RATE
            reserve.update(self.clock.now - 0.0005)  # 0.5 ms before the next read: a late chunk misses it
            spare.append(reserve.spare())
        self.assertEqual(spare[900], 1000 - 256)
        self.assertLessEqual(max(spare), 1000 - 256)
        self.assertEqual(spare[-1], 1000 - 256)

    def test_a_slow_device_keeps_more(self):
        kept = []
        for seconds in (0.004, 0.06):
            self.setUp()
            fifo = self.engine.output_queue
            reserve = output_reserve.OutputReserve(fifo, RATE, BLOCK)
            fifo.write(np.zeros((1900, 1), np.float32))
            for _ in range(500):
                fifo.read(480)
                self.clock.now += 0.01
                reserve.update(self.clock.now, seconds)
                fifo.write(np.zeros((480, 1), np.float32))
            kept.append(1900 - 480 - reserve.spare())
        self.assertLessEqual(kept[0], 480)
        self.assertGreaterEqual(kept[1], 0.029 * RATE - 480)

    def test_nothing_is_added_before_the_device_reads_or_for_a_file(self):
        fifo = self.engine.output_queue
        self.engine.queue_output(fifo, np.full(BLOCK, 0.1, np.float32))
        self.assertEqual(fifo.available_frames, BLOCK)
        self.setUp()
        self.engine.settings.input_source = "file"
        fifo = self.engine.output_queue
        fifo.read(256)
        self.engine.queue_output(fifo, np.full(BLOCK, 0.1, np.float32))
        self.assertEqual(fifo.available_frames, BLOCK)

    def test_the_first_chunk_is_never_pushed_out_by_the_reserve(self):
        fifo = self.engine.output_queue
        fifo.read(4096)  # a very large device buffer
        self.engine.queue_output(fifo, np.full(BLOCK, 0.1, np.float32))
        self.assertLessEqual(fifo.available_frames, fifo.max_frames)
        self.assertEqual(fifo.take_dropped(), 0)

    def test_readings_do_not_pile_up_when_nobody_takes_them(self):
        fifo = audio_fifo.AudioFrameFifo(1)
        for _ in range(500):
            fifo.write(np.zeros((10, 1), np.float32))
            fifo.read(20)
            fifo.write(np.zeros((20, 1), np.float32))
            fifo.read(20)
        self.assertLessEqual(len(fifo.take_readings()[4]), 64)


class MissedTest(unittest.TestCase):
    def setUp(self):
        self.reserve = output_reserve.OutputReserve(audio_fifo.AudioFrameFifo(1), RATE, BLOCK)

    def missed(self, after, late=0.004):
        return self.reserve._missed(1.0 + after, 1.0, late)

    def test_only_reads_within_the_late_time_count(self):
        self.assertEqual(self.missed(0.0), 0)  # the device has not read yet
        self.reserve._period = 480  # the next reads come at 10 and 20 ms
        self.assertEqual(self.missed(0.005), 0)
        self.assertEqual(self.missed(0.0095), 480)
        self.assertEqual(self.missed(0.0095, late=0.011), 960)

    def test_an_overdue_read_still_counts(self):
        self.reserve._period = 256
        self.assertEqual(self.missed(0.0055), 256)
        self.assertEqual(self.missed(0.02), 256)

    def test_uneven_reads_can_come_at_any_time(self):
        self.reserve._period = 256
        self.reserve._now = [None, 128, 256]
        self.assertEqual(self.missed(0.0), 256)


if __name__ == "__main__":
    unittest.main()
