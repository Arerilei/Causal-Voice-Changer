from collections import deque
import queue
import threading
import time

import numpy as np


class AudioFrameFifo:
    """Thread-safe, bounded FIFO measured in audio frames."""

    def __init__(self, channels=1, max_frames=None):
        self.channels = int(channels)
        self.max_frames = None if max_frames is None else int(max_frames)
        self._chunks = deque()
        self._frames = 0
        #: Frames thrown away to stay within max_frames since the last take_dropped().
        self._dropped = 0
        # For the reserve (tools.output_reserve), since the last take_readings():
        self._read_at = None  # when the device last read (kept)
        self._shortest = 0  # the fewest and most frames it read at once
        self._longest = 0
        self._gaps = deque(maxlen=64)  # frames missing each time the queue ran dry
        self._short = 0  # ... the one going on now
        self._flowing = False
        self._lock = threading.Lock()

    @property
    def available_frames(self):
        with self._lock:
            return self._frames

    def clear(self):
        with self._lock:
            self._chunks.clear()
            self._frames = 0
            self._dropped = 0

    def write(self, data):
        array = np.asarray(data, dtype=np.float32)
        if array.ndim == 1:
            array = array[:, None]
        if array.ndim != 2 or array.shape[1] != self.channels:
            raise ValueError(
                f"Expected (frames, {self.channels}) audio, got {array.shape}"
            )
        if not array.shape[0]:
            return self.available_frames
        with self._lock:
            self._chunks.append(array.copy())
            self._frames += array.shape[0]
            self._flowing = True
            if self.max_frames is not None and self._frames > self.max_frames:
                self._discard_locked(self._frames - self.max_frames)
            return self._frames

    def read(self, frames, exact=False):
        return self.read_with_dropped(frames, exact, keep_dropped=True)[0]

    def read_with_dropped(self, frames, exact=False, keep_dropped=False):
        """``read``, plus the frames discarded since the last such call, taken under the same
        lock: a discard always comes before the audio read with it, so the reader knows exactly
        which block starts after a skip."""
        frames = int(frames)
        with self._lock:
            dropped = 0
            if not keep_dropped:
                dropped, self._dropped = self._dropped, 0
            if exact and self._frames < frames:
                return None, dropped
            take = min(frames, self._frames)
            if not exact:
                self._note_read(frames, take)
            if take <= 0:
                return None, dropped
            parts = []
            remaining = take
            while remaining:
                chunk = self._chunks[0]
                count = min(remaining, chunk.shape[0])
                parts.append(chunk[:count])
                if count == chunk.shape[0]:
                    self._chunks.popleft()
                else:
                    self._chunks[0] = chunk[count:]
                self._frames -= count
                remaining -= count
        return (parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)), dropped

    def _note_read(self, frames, take):
        self._read_at = time.perf_counter()
        self._shortest = min(self._shortest or frames, frames)
        self._longest = max(self._longest, frames)
        if not self._flowing:
            return
        if take < frames:
            self._short += frames - take
        elif self._short:
            self._gaps.append(self._short)
            self._short = 0

    def take_readings(self):
        """(frames queued, when the device last read, the fewest and the most frames it read at once since the
        last call, [frames missing per gap since then])."""
        with self._lock:
            readings = self._frames, self._read_at, self._shortest, self._longest, list(self._gaps)
            self._shortest = self._longest = 0
            self._gaps.clear()
        return readings

    def take_dropped(self):
        """Frames discarded since the last call (the reader then skips ahead in the audio)."""
        with self._lock:
            dropped, self._dropped = self._dropped, 0
        return dropped

    def _discard_locked(self, frames):
        remaining = int(frames)
        self._dropped += remaining
        while remaining > 0 and self._chunks:
            chunk = self._chunks[0]
            count = min(remaining, chunk.shape[0])
            if count == chunk.shape[0]:
                self._chunks.popleft()
            else:
                self._chunks[0] = chunk[count:]
            self._frames -= count
            remaining -= count


class BlockQueue(queue.Queue):
    """A bounded queue of whole blocks that counts the blocks it drops to make room."""

    def __init__(self, maxsize=0):
        super().__init__(maxsize)
        self._dropped = 0

    def put_latest(self, block):
        """Queue a block, dropping the oldest when full; one lock for both, so a reader never
        takes the block after a drop without hearing of the drop."""
        with self.mutex:
            if 0 < self.maxsize <= self._qsize():
                self._get()
                self._dropped += 1
            self._put(block)
            self.unfinished_tasks += 1
            self.not_empty.notify()

    def get_with_dropped(self):
        """(the next block or None, the blocks dropped before it)."""
        with self.mutex:
            dropped, self._dropped = self._dropped, 0
            if not self._qsize():
                return None, dropped
            block = self._get()
            self.not_full.notify()
            return block, dropped

    def take_dropped(self):
        with self.mutex:
            dropped, self._dropped = self._dropped, 0
        return dropped


def enqueue_latest(block_queue, block):
    """Put a block on a bounded queue, dropping the oldest one when full."""
    if isinstance(block_queue, BlockQueue):
        block_queue.put_latest(block)
        return
    try:
        block_queue.put_nowait(block)
        return
    except queue.Full:
        pass
    try:
        block_queue.get_nowait()
    except queue.Empty:
        pass
    try:
        block_queue.put_nowait(block)
    except queue.Full:
        pass


#: Samples (1 ms at 48 kHz) over which a dry output glides from its last sample to silence.
SEAM_FADE_OUT = 48
#: Samples (2 ms at 48 kHz) over which audio after a gap or a skip blends in from what played last.
SEAM_FADE_IN = 96


class OutputSeam:
    """Keeps an output from stepping where its audio breaks off (the queue ran dry) or jumps
    (frames were dropped), both heard as clicks. Used by the device callback that reads the queue."""

    def __init__(self, fade_out=SEAM_FADE_OUT, fade_in=SEAM_FADE_IN):
        self.fade_out = int(fade_out)
        self.fade_in = int(fade_in)
        self.last = 0.0  # the last sample played
        self.broken = True  # what plays next does not follow on from ``last``
        self.step = 0.0  # how far a glide to silence moves per sample

    def apply(self, mono, frames, skipped=False):
        """The ``frames`` samples to play, given the mono audio read (None or shorter when the
        queue ran dry) and whether audio was dropped before it."""
        out = np.zeros(frames, dtype=np.float32)
        count = 0 if mono is None else min(frames, mono.shape[0])
        if count:
            out[:count] = mono[:count]
            if self.broken or skipped:
                n = min(self.fade_in, count)
                w = np.arange(1, n + 1, dtype=np.float32) / np.float32(n + 1)
                out[:n] = np.float32(self.last) * (1.0 - w) + out[:n] * w
            self.broken = False
            self.step = 0.0  # audio flowed: a later glide takes its slope from where it breaks off
        if count < frames:  # ran dry: glide to silence instead of stepping there
            start = float(out[count - 1]) if count else self.last
            if count or self.step <= 0.0:
                # A fixed slope, set where the audio broke off, so a gap of a few samples doesn't
                # squeeze the whole glide into them; a glide the gap can't hold goes on next call.
                self.step = abs(start) / self.fade_out
            if start != 0.0 and self.step > 0.0:
                n = min(frames - count, int(np.ceil(abs(start) / self.step - 1e-6)))
                ramp = np.maximum(abs(start) - self.step * np.arange(1, n + 1, dtype=np.float64), 0.0)
                out[count : count + n] = np.float32(np.sign(start)) * ramp.astype(np.float32)
            self.broken = True
        if frames:
            self.last = float(out[-1])
        return out
