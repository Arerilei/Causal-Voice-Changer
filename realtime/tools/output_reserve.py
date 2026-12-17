"""How much audio an output queue has to hold, measured while it plays.

The worker writes a chunk whenever one is converted; the device reads its own period on its own clock.
With nothing in reserve, a chunk finished a little late leaves a gap, and the gap stays in the queue as
delay: that is how a stream used to find its reserve, a few small gaps at a time. ``OutputReserve`` puts
it in before the first chunk instead, and afterwards knows how much of the queue is spare (a stall, or a
device that changed its period, leaves more than is needed for good).

What is needed depends on the device's period: a late chunk costs whole periods, and only when a read
falls in the time it was late. So it is counted, not set: for every chunk, what was still queued when it
came, less what the device would have read had it come a little later. The least of these over the last
seconds is spare.
"""

import math

#: A chunk may come this much later than usual without a gap.
LATE_SECONDS = 0.004
#: ... or, on a device slow to convert, this share of its usual conversion time, if that is longer.
LATE_SHARE = 0.5
#: What is spare is the least over one to two of these.
WINDOW_SECONDS = 2.0
#: Gaps up to this long (or two periods) can be late chunks; longer ones are stalls.
LATE_GAP_SECONDS = 0.010
#: The reserve keeps what late chunks added when they come back within this time; one alone is a stall too.
RECUR_SECONDS = 60.0
#: Gaps this close together are one event.
EVENT_SECONDS = 1.0
#: Most that late chunks may add to the reserve (or one period).
MAX_LEARNED_SECONDS = 0.010


class OutputReserve:
    """For one ``AudioFrameFifo``; used only by the thread that writes it."""

    def __init__(self, fifo, samplerate, block_frames):
        self.fifo = fifo
        self.rate = samplerate
        self.block = int(block_frames)
        #: Frames kept on top, for gaps that came back although the reserve was there.
        self.learned = 0
        self._learned_before = 0  # ... when the current window began
        self._gap_at = None  # when the last gap (the first of its event) came
        self._period = 0  # the most frames the device reads at once
        self._convert = None  # usual conversion time, seconds
        self._since = None  # when the current window began
        self._now = [None, 0, 0]  # this window's least spare frames, and its shortest and longest read
        self._counted = 0  # the period this window began with
        self._last = None  # the last whole window's

    def _read(self):
        """(frames queued, when the device last read, [frames missing per gap]), all from one moment."""
        queued, read_at, shortest, longest, gaps = self.fifo.take_readings()
        window = self._now
        if longest:
            window[1] = min(window[1] or shortest, shortest)
            window[2] = max(window[2], longest)
            self._period = max(self._period, longest)
        return queued, read_at, gaps

    def _missed(self, now, read_at, late):
        """Frames the device would read in the ``late`` seconds after ``now``, were the chunk not there yet."""
        period = self._period
        if not period or read_at is None:
            return 0
        late *= self.rate
        if self._now[1] != self._now[2]:  # reads of varying size: the next one can come any time
            return math.ceil(late / period) * period
        since = min(max(0.0, now - read_at) * self.rate, period - 1)  # a read that is overdue is still to come
        return int((since + late) // period) * period

    def first(self, now):
        """Frames of silence to put before a stream's first chunk; 0 when the device has not read yet."""
        _, read_at, _ = self._read()
        period = self._period
        if not period:
            return 0
        # Chunks are complete only when a period ends, so they come up to this much later than the first one did.
        wait = period - math.gcd(period, self.block) - (-self.block % period)
        room = (self.fifo.max_frames or 4 * self.block) - 2 * self.block
        return max(0, min(wait + self._missed(now, read_at, LATE_SECONDS), room))

    def update(self, now, convert_seconds=0.0):
        """Once per chunk, before it is written: take in what the device read since the last one."""
        queued, read_at, gaps = self._read()
        usual = convert_seconds if self._convert is None else self._convert
        self._convert = usual + 0.05 * (convert_seconds - usual)
        spare = queued - self._missed(now, read_at, max(LATE_SECONDS, LATE_SHARE * self._convert))
        if self._since is None:
            self._since, self._counted = now, self._period
        self._now[0] = spare if self._now[0] is None else min(self._now[0], spare)
        if self._last is not None:  # not while the stream, or a new period, settles
            self._learn(now, gaps)
        if now - self._since >= WINDOW_SECONDS:
            self._next_window(now)

    def _learn(self, now, gaps):
        longest = max(LATE_GAP_SECONDS * self.rate, 2 * self._period)
        late = sum(gap for gap in gaps if gap <= longest)
        since = None if self._gap_at is None else now - self._gap_at
        if late and (since is None or since > EVENT_SECONDS):
            if since is not None and since <= RECUR_SECONDS:
                most = max(int(MAX_LEARNED_SECONDS * self.rate), self._period)
                self.learned = min(self.learned + late, most)
            self._gap_at = now

    def _next_window(self, now):
        window, longest = self._now, self._now[2]
        if longest != self._counted:
            # The device changed its period: its gaps say nothing about late chunks, and what was counted as
            # spare was counted with another period.
            self.learned, self._gap_at, window = self._learned_before, None, None
        if longest:
            self._period = longest
        self._last = window if longest else None
        self._now, self._since, self._counted = [None, 0, 0], now, self._period
        self._learned_before = self.learned

    def spare(self):
        """Frames the queue could lose and still cover a late chunk; 0 until a whole window has been seen."""
        if self._last is None or self._last[2] != self._period:
            return 0
        least = self._last[0] if self._now[0] is None else min(self._last[0], self._now[0])
        return max(0, least - self.learned)

    def dropped(self, frames):
        """``frames`` were left out of the queue: what was seen so far had that much more."""
        for window in (self._last, self._now):
            if window is not None and window[0] is not None:
                window[0] -= frames
