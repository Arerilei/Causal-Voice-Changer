"""Real vocal fry for training: creak taken from real recordings, put onto clean speech in place of its steady voice.

Synthetic fry taught the networks synthetic fry only. A real creaky moment is moved instead: its audio, reshaped every
2.5 ms from its own spectral envelope to that of the clean speech it replaces, keeps the pulse timing, the ups and downs
and the drop in level that make a pitch tracker lose the voice. The clean crop stays the exact answer.

    python -m causalvc.creak --out runs/creak/bank.pt        # collect creak from data/raw (once)
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SR, HOP = 16000, 160
N_FFT, STEP, LIFT = 320, 40, 40  # 20 ms window every 2.5 ms; the envelope keeps the first 2.5 ms of the cepstrum
EDGE = 6  # frames of the recording kept on each side of a creaky stretch
SHIFTS = (-3.0, -1.5, 0.0, 1.5, 3.0)  # semitones each stretch is also stored at, to meet the speech's pitch
SLOW_HZ = 70.0  # pulses slower than this are fry with no ordinary pitch underneath
MAX_FRAMES = 20


# ---- the bank ------------------------------------------------------------------------------------------------------


def frame_facts(x: torch.Tensor, rm) -> dict:
    """[N] at 16 kHz -> per 10 ms frame: pitch, periodicity (nan unvoiced), level and darkness (dB, low over high band)."""
    from causalvc.augment import steady_periodicity

    f = rm(x[None])[0]
    n = min(len(f), len(x) // HOP)
    f = f[:n]
    per = steady_periodicity(x[None], f[None], sr=SR, hop=HOP)[0]
    w = torch.hann_window(480, device=x.device)
    s = torch.stft(F.pad(x, (160, 320)), 480, HOP, window=w, center=False, return_complex=True).abs().pow(2)[:, :n]
    hz = torch.fft.rfftfreq(480, 1 / SR).to(x.device)
    band = lambda a, b: 10 * torch.log10(s[(hz >= a) & (hz < b)].sum(0) + 1e-9)  # noqa: E731
    return {"f": f, "per": per, "db": 10 * torch.log10(s.sum(0) + 1e-9), "dark": band(100, 1000) - band(3000, 8000)}


def find_creak(q: dict, lo: int = 4, hi: int = 30) -> list[tuple[int, int, float]]:
    """[(start, end, drop in dB)]: stretches that are rough, or whose pitch is lost, yet dark and loud enough to be
    voice, next to steady voicing."""
    f, per, db, dark = (q[k].float().cpu().numpy() for k in ("f", "per", "db", "dark"))
    if (f > 0).sum() <= 30:
        return []
    top, modal = np.percentile(db[f > 0], 80), (f > 0) & (per >= 0.75)
    bad = (((f > 0) & (per < 0.6)) | (f <= 0)) & (dark > 12) & (db > top - 28)
    joined = bad.copy()
    joined[1:-1] |= bad[:-2] & bad[2:]
    edges = np.flatnonzero(np.diff(np.r_[False, joined, False].astype(int)))
    out = []
    for s, e in zip(edges[::2], edges[1::2]):
        near = np.r_[modal[max(0, s - 12) : s], modal[e : e + 12]]
        if not lo <= e - s <= hi or near.sum() < 4 or ((f[s:e] > 0) & (per[s:e] < 0.6)).sum() < 2:
            continue
        ref = np.r_[db[max(0, s - 12) : s], db[e : e + 12]][near]
        out.append((int(s), int(e), float(np.clip(db[s:e].mean() - ref.mean(), -18, 3))))
    return out


def pulse_rate(x: np.ndarray, sr: int = SR) -> float:
    """Pulses per second of a creaky stretch, from the median gap between its pulses; 0 with too few to tell."""
    from scipy.signal import butter, find_peaks, sosfiltfilt

    e = np.abs(sosfiltfilt(butter(2, [150, 1500], "band", fs=sr, output="sos"), x))
    e = sosfiltfilt(butter(2, 180, fs=sr, output="sos"), e)
    pk, _ = find_peaks(e, prominence=0.15 * e.max(), distance=int(0.004 * sr))
    return float(sr / np.median(np.diff(pk))) if len(pk) >= 3 else 0.0


def pulse_track(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """[N] -> pulses per second for each 10 ms frame, from the gaps around it; 0 where three gaps in a row differ by more
    than half, or the pulses' heights do (a second bump within one cycle), so no single rate fits."""
    from scipy.signal import butter, find_peaks, sosfiltfilt

    hop, frames = sr // 100, len(x) // (sr // 100)
    e = np.abs(sosfiltfilt(butter(2, [150, 1500], "band", fs=sr, output="sos"), x))
    e = sosfiltfilt(butter(2, 180, fs=sr, output="sos"), e)
    at, reach = np.arange(0, len(e), sr // 200), int(0.03 * sr)
    top = np.interp(np.arange(len(e)), at, [e[max(0, i - reach) : i + reach].max() for i in at]) + 1e-7
    pk, _ = find_peaks(e / top, prominence=0.15, distance=int(0.003 * sr))
    hz = np.zeros(frames)
    if len(pk) < 4:
        return hz
    gap, mid, high = np.diff(pk) / sr, (pk[1:] + pk[:-1]) / 2, np.maximum(e[pk], 1e-9)
    for t in range(frames):
        j = min(max(int(np.searchsorted(pk, t * hop)) - 1, 1), len(gap) - 2) if len(gap) >= 3 else 0
        if j == 0 or abs(mid[j] - t * hop) > 0.04 * sr:
            continue
        g, h = gap[j - 1 : j + 2], high[j - 1 : j + 3]
        alternate = min(h[0], h[2]) > 1.5 * max(h[1], h[3]) or min(h[1], h[3]) > 1.5 * max(h[0], h[2])
        if np.ptp(g) < 0.5 * np.median(g) and not alternate:
            hz[t] = 1.0 / np.median(g)
    return hz


def frame_rates(bank: dict) -> torch.Tensor:
    """The bank's stretches -> [rows, MAX_FRAMES] pulse rate per frame (pulse_track)."""
    out = torch.zeros(len(bank["rows"]), MAX_FRAMES)
    for i, r in enumerate(bank["rows"].tolist()):
        at, size, edge, length = (int(v) for v in r[:4])
        hz = pulse_track(bank["wav"][at : at + size].float().numpy())
        k = edge / HOP
        take = [int(round(k + t)) for t in range(length)]
        out[i, :length] = torch.tensor([hz[j] if j < len(hz) else 0.0 for j in take], dtype=torch.float32)
    return out


def pack(stretches: list[dict], held_out: float = 0.1, seed: int = 0) -> dict:
    """[{wav16, len, drop, spk}] -> one flat bank, each stretch at every shift, a share of the speakers held out."""
    import torchaudio

    spk = sorted({s["spk"] for s in stretches})
    held = set(random.Random(seed).sample(spk, max(1, int(held_out * len(spk)))))
    wav, rows, at = [], [], 0
    for s in stretches:
        x = s["wav16"].float()
        hz = pulse_rate(x[(EDGE - 1) * HOP : (EDGE + s["len"] + 1) * HOP].numpy())
        for st in SHIFTS:
            rate = 2.0 ** (st / 12.0)
            y = x if st == 0 else torchaudio.functional.resample(x, int(round(SR * rate / 50)) * 50, SR)
            edge, length = int(EDGE * HOP / rate), int(s["len"] / rate)
            if not 4 <= length <= MAX_FRAMES or edge < N_FFT:
                continue
            wav.append(y.half())
            rows.append((at, len(y), edge, length, s["drop"], hz * rate, st, float(s["spk"] in held)))
            at += len(y)
    bank = {"wav": torch.cat(wav), "rows": torch.tensor(rows, dtype=torch.float64)}
    bank["rates"] = frame_rates(bank)
    return bank


# ---- the graft -----------------------------------------------------------------------------------------------------


def _envelope(mag: torch.Tensor) -> torch.Tensor:
    """[B, bins, T] -> its smooth log envelope through the spectral peaks."""
    log = torch.log(mag + 1e-6)
    cur = log
    for _ in range(4):
        q = torch.fft.irfft(cur, n=N_FFT, dim=1)
        q[:, LIFT : N_FFT - LIFT + 1] = 0
        env = torch.fft.rfft(q, dim=1).real
        cur = torch.maximum(log, env)
    return env


def graft(clean: torch.Tensor, donor: torch.Tensor, frames: torch.Tensor, drop: torch.Tensor) -> torch.Tensor:
    """clean, donor [B, 2 N_FFT + MAX_FRAMES HOP]: each with the stretch starting at N_FFT and lasting `frames` (then
    `N_FFT` more of its surroundings) -> the clean segment with the stretch said in the donor's creak, 8 ms fades.
    drop: its level against the clean stretch (dB)."""
    n = clean.shape[1]
    w = torch.hann_window(N_FFT, device=clean.device)
    c, d = (torch.stft(z.float(), N_FFT, STEP, window=w, return_complex=True) for z in (clean, donor))
    r = _envelope(c.abs()) - _envelope(d.abs())
    r = F.avg_pool1d(F.pad(r, (2, 2), mode="replicate"), 5, 1)
    p = d.abs().pow(2)
    r = r - (r * p).sum(1, keepdim=True) / p.sum(1, keepdim=True).clamp_min(1e-9)  # the level's ups and downs stay the donor's
    y = torch.istft(d * torch.exp(r.clamp(-5, 5)), N_FFT, STEP, window=w, length=n)
    t = torch.arange(n, device=clean.device, dtype=torch.float32)[None] - N_FFT
    end = (frames.float() * HOP)[:, None]
    inside = ((t >= 0) & (t < end)).float()
    rms = lambda z: ((z * inside).pow(2).sum(1, keepdim=True) / inside.sum(1, keepdim=True)).sqrt().clamp_min(1e-6)  # noqa: E731
    y = y * (rms(clean) / rms(y) * 10 ** (drop[:, None] / 20)).clamp(max=200.0)
    ramp = (torch.minimum(t, end - 1 - t) / 128.0).clamp(0.0, 1.0)
    m = 0.5 - 0.5 * torch.cos(math.pi * ramp)
    return clean * (1 - m) + y * m


@torch.no_grad()
def lost_creak(wav: torch.Tensor, f0: torch.Tensor, longest: int = 25, under: float = 24.0, dark: float = 12.0,
               vowel: float | None = None) -> torch.Tensor:
    """Creak the speech already has, where the teacher finds no pitch: wav [B, N], its pitch f0 [B, T] -> [B, T] the pitch
    carried across (0 elsewhere). Only dark, loud frames next to voicing: a line between the two sides, or the last pitch
    held to a phrase's end for up to 120 ms. Hiss, breath and silence stay unvoiced.
    vowel: also the 400-2500 Hz band must be no more than this under its own loud level: creak keeps the vowel's
    formants, the closure of a stop has only its lowest sound left."""
    n = min(f0.shape[1], wav.shape[1] // HOP)
    w = torch.hann_window(480, device=wav.device)
    s = torch.stft(F.pad(wav.float(), (160, 320)), 480, HOP, window=w, center=False, return_complex=True).abs().pow(2)[..., :n]
    hz = torch.fft.rfftfreq(480, 1 / SR).to(wav.device)
    low, high = s[:, (hz >= 100) & (hz < 1000)].sum(1), s[:, hz >= 3000].sum(1)
    db = 10 * torch.log10(s.sum(1) + 1e-9)
    f = f0[:, :n].float().cpu().numpy()
    level = db.cpu().numpy()
    mid = (10 * torch.log10(s[:, (hz >= 400) & (hz < 2500)].sum(1) + 1e-9)).cpu().numpy()
    voice = (10 * torch.log10((low + 1e-9) / (high + 1e-9)) > dark).cpu().numpy()
    out = np.zeros(tuple(f0.shape), np.float32)
    for b in range(len(f)):
        on = f[b] > 0
        if on.sum() < 20:
            continue
        top = np.percentile(level[b][on], 80)
        gap = ~on & voice[b] & (level[b] > top - under)
        sure = level[b] > top - under + 6  # at a phrase's edge only one side vouches for it: louder frames only
        if vowel is not None:
            most = np.percentile(mid[b][on], 80)
            gap &= mid[b] > most - vowel
            sure &= mid[b] > most - vowel + 6
        edges = np.flatnonzero(np.diff(np.r_[False, gap, False].astype(int)))
        for s0, e0 in zip(edges[::2], edges[1::2]):
            left = f[b, max(0, s0 - 4) : s0]
            right = f[b, e0 : e0 + 4]
            left, right = left[left > 0], right[right > 0]
            if e0 - s0 < 2 or e0 - s0 > longest or (len(left) < 2 and len(right) < 2):
                continue
            if len(left) >= 2 and len(right) >= 2:
                a, z = np.log(np.median(left)), np.log(np.median(right))
                out[b, s0:e0] = np.exp(np.linspace(a, z, e0 - s0 + 2)[1:-1])
            elif len(left) >= 2:
                end = min(e0, s0 + 12)
                quiet = np.flatnonzero(~sure[s0:end])
                end = s0 + int(quiet[0]) if len(quiet) else end
                if end - s0 >= 3:
                    out[b, s0:end] = np.median(left)
            elif sure[max(s0, e0 - 4) : e0].all():
                out[b, max(s0, e0 - 4) : e0] = np.median(right)
    return torch.from_numpy(out).to(f0.device)


class Grafter:
    """Puts real creak onto batches of clean crops. split: "train" (the bank without its held-out speakers) or "valid"."""

    def __init__(self, bank: str | dict, device: str, split: str = "train"):
        bk = torch.load(bank, map_location="cpu", weights_only=True) if isinstance(bank, str) else bank
        rows = bk["rows"]
        keep = rows[:, 7] == (1.0 if split == "valid" else 0.0)
        rows = rows[keep]
        self.rates = bk["rates"][keep].to(device) if "rates" in bk else None
        self.rate = None  # [B, T] pulse rate of the last call's grafted frames (0: no graft, or no single rate)
        self.wav, self.dev = bk["wav"].to(device), device
        self.at, self.size, self.edge, self.len = (rows[:, i].long() for i in range(4))
        self.drop, self.hz = rows[:, 4].float(), rows[:, 5].float()
        self.offsets = torch.arange(2 * N_FFT + MAX_FRAMES * HOP, device=device)

    def pick(self, hz: float, most: int, slow: bool | str | None, rng: random.Random) -> int | None:
        """A donor at most `most` frames long. slow False: pulses from SLOW_HZ, within 1.5 st of hz after its shift;
        True: slower ones; "own": pulses more than 2 st from hz, half of them under SLOW_HZ; None: any."""
        ok = self.len <= most
        if slow is False:
            ok &= (self.hz >= SLOW_HZ) & ((12 * torch.log2(self.hz.clamp_min(1.0) / hz)).abs() <= 1.5)
        elif slow == "own":
            ok &= (self.hz > 0) & ((12 * torch.log2(self.hz.clamp_min(1.0) / hz)).abs() > 2.0) & (self.hz < 1.2 * hz)
            part = ok & ((self.hz < SLOW_HZ) if rng.random() < 0.5 else (self.hz >= SLOW_HZ))
            ok = part if part.any() else ok
        elif slow:
            ok &= (self.hz > 0) & (self.hz < 60.0)
        i = ok.nonzero()[:, 0]
        return int(i[rng.randrange(len(i))]) if len(i) else None

    @staticmethod
    @torch.no_grad()
    def runs(wav: torch.Tensor, f0: torch.Tensor) -> list[list[tuple[int, int]]]:
        """Per crop, the voiced runs of 8+ frames that sound like a vowel (dark, near the crop's loud level)."""
        n = min(f0.shape[1], wav.shape[1] // HOP)
        w = torch.hann_window(480, device=wav.device)
        s = torch.stft(F.pad(wav.float(), (160, 320)), 480, HOP, window=w, center=False, return_complex=True).abs().pow(2)[..., :n]
        hz = torch.fft.rfftfreq(480, 1 / SR).to(wav.device)
        low, high = s[:, (hz >= 100) & (hz < 1000)].sum(1), s[:, hz >= 3000].sum(1)
        db = 10 * torch.log10(s.sum(1) + 1e-9)
        f = f0[:, :n]
        step = torch.zeros_like(f)
        step[:, 1:] = (12 * torch.log2(f[:, 1:].clamp_min(1.0) / f[:, :-1].clamp_min(1.0))).abs() * (f[:, :-1] > 0)
        ok = (f > 0) & (step < 1.5) & (low > 10 ** 0.8 * high) & (db > db.amax(1, keepdim=True) - 25)
        ok = F.pad(ok.int(), (1, 1))
        d = (ok[:, 1:] - ok[:, :-1]).cpu().numpy()
        return [[(int(a), int(b)) for a, b in zip(np.flatnonzero(r == 1), np.flatnonzero(r == -1)) if b - a >= 8] for r in d]

    @torch.no_grad()
    def __call__(self, wav: torch.Tensor, f0: torch.Tensor, rows: list[int], slow: bool | str | None = False,
                 rng: random.Random = random, first: int = 22, last: int = 12):
        """wav [B, N], the crops' pitch f0 [B, T]; 1-3 grafts on each crop in `rows` (60 % inside a voiced run, 25 % at its
        end, 15 % at its start), away from the crop's first and last frames -> (wav, mask [B, T] of the grafted frames)."""
        mask = torch.zeros(f0.shape, dtype=torch.bool, device=wav.device)
        self.rate = torch.zeros(f0.shape, device=wav.device)
        total = min(f0.shape[1], wav.shape[1] // HOP)
        spots = self.runs(wav[rows], f0[rows]) if rows else []
        jobs = []
        for r, spans in zip(rows, spots):
            taken: list[tuple[int, int]] = []
            spans = [(max(a, first), min(b, total - last)) for a, b in spans]
            spans = [s for s in spans if s[1] - s[0] >= 6]
            for _ in range(rng.randint(1, 3) if spans else 0):
                a, b = spans[rng.randrange(len(spans))]
                hz = float(f0[r, a:b].median())
                i = self.pick(hz, b - a, slow, rng)
                if i is None:
                    continue
                n, u = int(self.len[i]), rng.random()
                s = rng.randint(a, b - n) if u < 0.6 else b - n if u < 0.85 else a
                if any(s < y + 6 and s + n > x - 6 for x, y in taken):
                    continue
                taken.append((s, s + n))
                mask[r, s : s + n] = True
                if self.rates is not None:
                    self.rate[r, s : s + n] = self.rates[i, :n]
                jobs.append((r, s, i, n))
        if not jobs:
            return wav, mask
        out = F.pad(wav.float(), (N_FFT, N_FFT + MAX_FRAMES * HOP))
        dev = wav.device
        r, s, i, n = (torch.tensor([j[k] for j in jobs], device=dev) for k in range(4))
        ic = i.cpu()
        ats = (self.at[ic] + self.edge[ic] - N_FFT).to(dev)[:, None] + self.offsets  # N_FFT before the stretch
        stop = (self.at[ic] + self.size[ic]).to(dev)[:, None]
        donor = self.wav[ats.clamp(max=self.wav.shape[0] - 1)].float() * (ats < stop)
        where = (s * HOP)[:, None] + self.offsets
        seg = graft(out[r[:, None], where], donor, n, self.drop[ic].to(dev))
        live = (self.offsets[None] >= N_FFT) & (self.offsets[None] < N_FFT + (n * HOP)[:, None])
        rr = r[:, None].expand_as(where)
        out[rr[live], where[live]] = seg[live]
        return out[:, N_FFT : N_FFT + wav.shape[1]], mask


def holes(wav: torch.Tensor, share: float, rng: random.Random = random) -> tuple[torch.Tensor, torch.Tensor]:
    """Short closures: in `share` of the crops, 1-3 gaps of 40-100 ms cut to -35..-60 dB -> (wav, mask [B, N // HOP + 1] of
    the frames inside one), so a tracker can't learn to carry the pitch across a real silence."""
    b, n = wav.shape
    gain = torch.ones_like(wav)
    mask = torch.zeros(b, n // HOP + 1, dtype=torch.bool, device=wav.device)
    for i in range(b):
        if rng.random() >= share:
            continue
        for _ in range(rng.randint(1, 3)):
            k = rng.randint(4, 10)
            s = rng.randint(22, max(23, n // HOP - 12 - k))
            gain[i, s * HOP - HOP // 2 : (s + k) * HOP - HOP // 2] = 10 ** (-rng.uniform(35, 60) / 20)
            mask[i, s + 1 : s + k - 1] = True  # a frame at each end still holds some of the voice
    return wav * F.avg_pool1d(gain[:, None], 49, 1, 24, count_include_pad=False)[:, 0], mask


def main() -> None:
    import soundfile as sf
    import torchaudio

    from causalvc.pitch import Rmvpe

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", default=["data/raw/ears", "data/raw/vctk/wav48_silence_trimmed", "data/raw/libritts_r/LibriTTS_R/train-clean-100"])
    ap.add_argument("--per-speaker", type=int, default=8, help="recordings searched per speaker")
    ap.add_argument("--out", default="runs/creak/bank.pt")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    rng, rm, found = random.Random(0), Rmvpe(args.device), []
    speakers = {str(d): sorted(p for p in d.rglob("*") if p.suffix == ".wav" or p.name.endswith("_mic1.flac"))
                for root in args.data for d in sorted(Path(root).iterdir()) if d.is_dir()}
    for k, (spk, files) in enumerate(speakers.items()):
        for p in rng.sample(files, min(args.per_speaker, len(files))):
            sr = sf.info(str(p)).samplerate
            w, _ = sf.read(str(p), frames=15 * sr, dtype="float32", always_2d=True)
            if len(w) < sr or abs(w).max() < 0.02:
                continue
            x = torchaudio.functional.resample(torch.from_numpy(w[:, 0].copy()), sr, SR).to(args.device)
            with torch.no_grad():
                stretches = find_creak(frame_facts(x, rm))
            for s, e, drop in stretches:
                if s >= EDGE and (e + EDGE) * HOP <= len(x):
                    found.append({"spk": spk, "wav16": x[(s - EDGE) * HOP : (e + EDGE) * HOP].cpu(), "len": e - s, "drop": drop})
        if k % 50 == 0:
            print(f"{k}/{len(speakers)} speakers, {len(found)} stretches", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    bank = pack(found)
    torch.save(bank, args.out)
    at = bank["rows"][bank["rows"][:, 6] == 0]
    print(f"{len(found)} creaky stretches from {len({f['spk'] for f in found})} speakers; pulses from {SLOW_HZ:.0f} Hz "
          f"{100 * (at[:, 5] >= SLOW_HZ).double().mean():.0f} %, slower {100 * ((at[:, 5] > 0) & (at[:, 5] < SLOW_HZ)).double().mean():.0f} %")


if __name__ == "__main__":
    main()
