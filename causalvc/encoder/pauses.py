"""Pause -> word crops for teaching the encoder that a very quiet pause means what an ordinary one does (ADR 0012).

The training corpora's pauses sit around -44 to -53 dBFS and almost never under -65; a live microphone after RNNoise,
a gate, or the app's start (four seconds of exact zeros) gives the encoder pauses far quieter than that, and the first
word after one can come out wrong (a vowel turned hollow). PauseCrops yields crops with a real pause (>= 200 ms,
ordinary room level) followed by speech, the onset 0.3-1.9 s in, plus an RNNoise-cleaned copy. `pause_student` then
swaps what comes before the onset for one of the quiet pauses the app produces, and `pause_weights` says which frames
learn what: the word after the pause should match the frozen encoder on the natural crop; the replaced pause itself
should match the frozen encoder on the same replaced input, so silence stays silence.
"""

from __future__ import annotations

import random

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

SR = 16000
FRAME = 160  # 10 ms at 16 kHz: the 100 Hz encoder's step
MARGIN = 240  # samples kept before the detected onset (15 ms): a breathy start can begin under the threshold
FADE = 160  # 10 ms crossfades at the edges of a replaced stretch
FIRST = 18  # steps after the onset that weigh more: the first 150 ms (+ the 3-step lookahead)
VARIANTS = ("zeros after pause", "zeros, whole history", "rnnoise", "quiet noise", "gated", "empty history", "original")
CHANCE = (0.15, 0.20, 0.20, 0.15, 0.10, 0.10, 0.10)  # also tried: the app's start then an RNNoise-cleaned word as its
# own case (ADR 0012, t2); it read slightly better on features but was no better on real takes


def onsets(x: np.ndarray, floor_db: float = -65.0) -> list[tuple[int, int]]:
    """[(pause start, onset)] in samples at 16 kHz: speech after >= 200 ms more than 25 dB under the file's loudest
    10 ms, whose median level is an ordinary room (at least floor_db; gated or digital pauses are left out, since
    the frozen encoder is already wrong after those)."""
    n = len(x) // FRAME
    if n < 40:
        return []
    db = 20 * np.log10(np.sqrt(np.mean(x[: n * FRAME].reshape(n, FRAME) ** 2, 1)) + 1e-12)
    quiet = db < db.max() - 25
    out, i = [], 0
    while i < n:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < n and quiet[j]:
            j += 1
        if j - i >= 20 and j + 5 <= n and not quiet[j : j + 5].any() and floor_db <= np.median(db[i:j]) <= -20:
            out.append((i * FRAME, j * FRAME))
        i = j
    return out


def rnnoise16(x: np.ndarray) -> np.ndarray:
    """x at 16 kHz through RNNoise (at 48 kHz), its 20 ms delay removed."""
    from causalvc.rnnoise import RNNoise

    y48 = torchaudio.functional.resample(torch.from_numpy(x), SR, 48000).numpy().astype(np.float32)
    y48 = np.concatenate([y48, np.zeros((-len(y48)) % 960 + 960, np.float32)])
    r = RNNoise()
    d = np.concatenate([r.process(y48[i : i + 960]) for i in range(0, len(y48), 960)]).astype(np.float32)[960:]
    return torchaudio.functional.resample(torch.from_numpy(d), 48000, SR).numpy()[: len(x)].astype(np.float32)


def pause_crop(path: str, seconds: float, alpha: float = 1.0, rng=random) -> dict | None:
    """A crop of `path` with a pause -> word onset 0.3-1.9 s in (pitch-shifted by `alpha` like Crops), or None."""
    info = sf.info(path)
    eff_sr = max(6400, int(round(info.samplerate * alpha / 100.0)) * 100)
    frames = info.frames
    start = 0
    if frames > 30 * info.samplerate:  # long files (EARS): a 30 s window
        start = rng.randint(0, frames - 30 * info.samplerate)
        frames = 30 * info.samplerate
    wav, _ = sf.read(path, start=start, frames=frames, dtype="float32", always_2d=True)
    x = torch.from_numpy(wav[:, 0])
    if eff_sr != SR:
        x = torchaudio.functional.resample(x, eff_sr, SR)
    x = x.numpy()
    cands = [(p, o) for p, o in onsets(x) if o >= int(0.3 * SR)]
    if not cands:
        return None
    p, o = rng.choice(cands)
    n = int(seconds * SR)
    at = min(o, int(rng.uniform(0.5, 1.9) * SR))  # where the onset sits in the crop
    at -= at % FRAME  # on the frame grid
    first = o - at
    crop = x[first : first + n]
    if len(crop) < n:
        crop = np.pad(crop, (0, n - len(crop)))
    return {"wav": crop.astype(np.float32), "rn": rnnoise16(crop), "onset": at, "pause": max(0, p - first)}


def _ramp(n: int, a: int, b: int, device) -> torch.Tensor:
    """1 inside [a, b), 0 outside, with FADE-long linear edges inside the stretch."""
    t = torch.arange(n, device=device, dtype=torch.float32)
    up = ((t - a) / FADE).clamp(0, 1) if a > 0 else torch.ones_like(t)
    down = ((b - t) / FADE).clamp(0, 1)
    return up * down * ((t >= a) & (t < b)).float()


def coloured_noise(n: int, device, power: float) -> torch.Tensor:
    s = torch.fft.rfft(torch.randn(n, device=device))
    f = torch.fft.rfftfreq(n, 1 / SR, device=device).clamp_min(40)
    s = s / f ** (power / 2)
    x = torch.fft.irfft(s, n)
    return x / x.pow(2).mean().sqrt().clamp_min(1e-12)


def dark(x: torch.Tensor, rng=random) -> torch.Tensor:
    """A close, dark microphone: +3..+8 dB under 300 Hz, -2..-8 dB above 2 kHz (smooth)."""
    n = x.shape[-1]
    f = torch.fft.rfftfreq(n, 1 / SR, device=x.device)
    lo, hi = rng.uniform(3, 8), -rng.uniform(2, 8)
    g = lo * torch.sigmoid((300 - f) / 60) + hi * torch.sigmoid((f - 2000) / 300)
    return torch.fft.irfft(torch.fft.rfft(x) * 10 ** (g / 20), n)


@torch.no_grad()
def pause_student(wav: torch.Tensor, rn: torch.Tensor, onset: torch.Tensor, pause: torch.Tensor, rng=random):
    """For crops with onset >= 0: the student's input (one VARIANTS entry each), each crop's attention start
    (frames; 0 unless "empty history"), the replaced stretch [r0, r1) in samples, and the variant index."""
    b, n = wav.shape
    dev = wav.device
    out = wav.clone()
    start = torch.zeros(b, dtype=torch.long, device=dev)
    r0 = torch.zeros(b, dtype=torch.long)
    r1 = torch.zeros(b, dtype=torch.long)
    kind = torch.full((b,), -1, dtype=torch.long)
    for i in range(b):
        o = int(onset[i])
        if o < 0:
            continue
        v = rng.choices(range(len(VARIANTS)), CHANCE)[0]
        kind[i] = v
        end = max(0, o - MARGIN)
        name = VARIANTS[v]
        if name == "rnnoise":
            out[i] = rn[i]
            r0[i], r1[i] = int(pause[i]), end
        elif name == "empty history":
            s = max(0, o - MARGIN - FRAME * rng.randint(0, 3))
            s -= s % FRAME
            out[i, :s] = 0
            start[i] = s // FRAME
        elif name != "original":
            a = 0 if name == "zeros, whole history" else int(pause[i])
            m = _ramp(n, a, end, dev)
            if name in ("zeros after pause", "zeros, whole history"):
                fill = torch.zeros(n, device=dev)
            elif name == "quiet noise":
                fill = coloured_noise(n, dev, rng.choice((1.0, 2.0))) * 10 ** (rng.uniform(-90, -60) / 20)
            else:  # gated: the pause itself, 40-70 dB down
                fill = wav[i] * 10 ** (-rng.uniform(40, 70) / 20)
            out[i] = wav[i] * (1 - m) + fill * m
            r0[i], r1[i] = a, end
        if rng.random() < 0.3:
            out[i] = dark(out[i], rng)
    return out, start, r0, r1, kind


def pause_weights(t: int, onset: torch.Tensor, r0: torch.Tensor, r1: torch.Tensor, kind: torch.Tensor, device):
    """Per-frame loss weights [B, T] against the frozen encoder on the natural crop (w_nat) and on the student's own
    input (w_self), and w_word marking the first 150 ms of each replaced-pause word (for logging). Crops without a
    pause (kind -1) learn everything from the natural target, as before."""
    b = onset.shape[0]
    w_nat = torch.zeros(b, t, device=device)
    w_self = torch.zeros(b, t, device=device)
    w_word = torch.zeros(b, t, device=device)
    for i in range(b):
        k = int(kind[i])
        if k < 0 or VARIANTS[k] == "original":
            w_nat[i] = 1.0
            continue
        f_on = int(onset[i]) // FRAME
        w_nat[i, f_on:] = 1.0
        w_nat[i, f_on : f_on + FIRST] = 3.0
        w_word[i, f_on : f_on + FIRST] = 1.0
        if VARIANTS[k] == "empty history":
            continue
        a, e = int(r0[i]) // FRAME, int(r1[i]) // FRAME
        if e > a:
            w_self[i, a:e] = 1.0
        if VARIANTS[k] == "rnnoise":
            w_nat[i, :a] = 0.5  # the speech before the pause, cleaned: should still read as itself
        else:
            w_nat[i, :a] = 1.0  # untouched speech before the pause
    return w_nat, w_self, w_word


def frame_loss(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[B, T] L1 + (1 - cosine) per frame, and the cosine."""
    n = min(pred.shape[1], target.shape[1])
    p, y = pred[:, :n].float(), target[:, :n].float()
    cos = F.cosine_similarity(p, y, dim=-1)
    return (p - y).abs().mean(-1) + (1 - cos), cos


def mean_by(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    n = min(x.shape[1], w.shape[1])
    return (x[:, :n] * w[:, :n]).sum() / w[:, :n].sum().clamp_min(1e-6)


STEPS = (-7, -5, -3, 2, 4, 6, 8, 10, 12)  # Crops' pitch shifts


class PauseMix(torch.utils.data.Dataset):
    """Crops (as is, onset -1) mixed with `share` pause -> word crops. Items: (wav, rnnoise'd wav, onset, pause)."""

    def __init__(self, crops, share: float):
        self.crops, self.share = crops, share
        c = crops
        self.pools = [p for p in (c.ears, c.vctk, c.other) if p] or [c.files]

    def __len__(self) -> int:
        return len(self.crops)

    def __getitem__(self, i: int):
        if random.random() < self.share:
            alpha = 1.0
            if self.crops.pitch_aug and random.random() < 0.25:
                alpha = 2.0 ** (random.choice(STEPS) / 12.0)
            for _ in range(30):
                c = pause_crop(random.choice(random.choice(self.pools)), self.crops.seconds, alpha)
                if c is not None:
                    return (torch.from_numpy(c["wav"]), torch.from_numpy(c["rn"]), torch.tensor(c["onset"]),
                            torch.tensor(c["pause"]))
        x = self.crops[i]
        return x, x, torch.tensor(-1), torch.tensor(0)


def sample_window(rng=random) -> int:
    """The look-back to train this batch with (frames): the app's 0.5 s half the time, the full 1.8 s a quarter, and
    anything in between the rest."""
    r = rng.random()
    return 50 if r < 0.5 else 180 if r < 0.75 else rng.randint(30, 180)


def eval_set(files: list[str], count: int = 60, seconds: float = 3.0, seed: int = 0) -> list[dict]:
    """Fixed pause -> word crops from held-out files, for pause_eval."""
    rng = random.Random(seed)
    files = list(files)
    rng.shuffle(files)
    out = []
    for p in files:
        c = pause_crop(p, seconds, rng=rng)
        if c is not None and c["onset"] >= int(0.5 * SR):
            out.append(c)
        if len(out) >= count:
            break
    return out


@torch.no_grad()
def pause_eval(model, frozen, crops: list[dict], device, window: int = 50) -> dict:
    """Cosine to the frozen encoder on the natural crop over the first 300 ms after the onset (+ lookahead), with the
    pause before it replaced as the app would: digital zeros over the whole history, RNNoise, RNNoise after zeros (the
    app's start), quiet noise at -75 dBFS,
    an empty history; and the natural crop itself."""
    model.eval()
    res = {k: [] for k in ("natural", "zeros, whole history", "rnnoise", "rnnoise after zeros", "quiet noise",
                           "empty history")}
    g = torch.Generator(device="cpu").manual_seed(0)
    for c in crops:
        wav = torch.from_numpy(c["wav"]).to(device)[None]
        o = c["onset"]
        f_on, end = o // FRAME, max(0, o - MARGIN)
        target = frozen(wav, window=window)[:, f_on : f_on + 33].float()
        n = wav.shape[-1]
        m = _ramp(n, 0, end, device)
        noise = torch.fft.irfft(torch.fft.rfft(torch.randn(n, generator=g).to(device))
                                / torch.fft.rfftfreq(n, 1 / SR, device=device).clamp_min(40) ** 0.5, n)
        noise = noise / noise.pow(2).mean().sqrt() * 10 ** (-75 / 20)
        s = max(0, end - end % FRAME)
        empty = wav.clone()
        empty[:, :s] = 0
        ins = {"natural": (wav, None), "zeros, whole history": (wav * (1 - m), None),
               "rnnoise": (torch.from_numpy(c["rn"]).to(device)[None], None),
               "rnnoise after zeros": (torch.from_numpy(c["rn"]).to(device)[None] * (1 - m), None),
               "quiet noise": (wav * (1 - m) + noise * m, None),
               "empty history": (empty, torch.tensor([s // FRAME], device=device))}
        for k, (x, st) in ins.items():
            p = model(x, window=window, start=st)[:, f_on : f_on + 33].float()
            res[k].append(F.cosine_similarity(p, target, dim=-1).mean().item())
    model.train()
    return {k: float(np.mean(v)) for k, v in res.items()}
