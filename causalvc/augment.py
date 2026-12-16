"""Microphone-style degradation for training inputs, on the GPU.

The clean signal stays the training target; only the model's input goes
through this. Each example independently gets a random tone curve, and with
some probability room echo, coloured background noise, a low-pass and clipping.
Everything is time-aligned with the clean signal (the echo starts at lag 0).
"""

from __future__ import annotations

import math
import random

import torch
import torch.nn.functional as F


@torch.no_grad()
def degrade(wav: torch.Tensor, sr: int = 16000, strength: float = 1.0, noise_db: tuple[float, float] = (8, 40),
            room_db: tuple[float, float] = (-22, -4), room_s: tuple[float, float] = (0.15, 0.7)) -> torch.Tensor:
    """[B, N] -> [B, N]. noise_db: how far under the speech the background noise sits; room_db: the echo's level
    against the direct sound; room_s: its RT60 (how long it rings)."""
    b, n = wav.shape
    dev = wav.device
    rand = lambda lo, hi: torch.empty(b, 1, device=dev).uniform_(lo, hi)  # noqa: E731
    coin = lambda p: (torch.rand(b, 1, device=dev) < p).float()  # noqa: E731
    tail = int(0.6 * sr)
    m = n + tail
    bins = m // 2 + 1
    freq = torch.linspace(0, sr / 2, bins, device=dev)[None]

    # Tone: a smooth random curve of up to +-8 dB over 8 control points.
    curve = torch.empty(b, 1, 8, device=dev).uniform_(-8, 8) * strength
    eq = 10 ** (F.interpolate(curve, size=bins, mode="linear", align_corners=True)[:, 0] / 20)
    # Low-pass (cheap mics, codecs): 12 dB/octave above a random corner.
    corner = rand(3000, 7500)
    lp = coin(0.25) * (1 / (1 + (freq / corner) ** 2) - 1) + 1
    # Room: decaying noise after a unit direct path.
    t = torch.arange(tail, device=dev)[None] / sr
    rir = torch.randn(b, tail, device=dev) * torch.exp(-6.9 * t / rand(*room_s))
    rir = rir / rir.pow(2).sum(1, keepdim=True).sqrt() * 10 ** (rand(*room_db) / 20) * coin(0.5 * strength)
    rir[:, 0] = 1.0
    spec = torch.fft.rfft(wav, m) * eq * lp * torch.fft.rfft(rir, m)
    out = torch.fft.irfft(spec, m)[:, :n]

    # Background noise with a random spectral tilt, noise_db below the speech (8-40 dB unless told otherwise).
    tilt = (freq[:, : n // 2 + 1].clamp_min(20) / 1000) ** (-rand(0.0, 1.5))
    noise = torch.fft.irfft(torch.fft.rfft(torch.randn(b, n, device=dev)) * tilt, n)
    rms = lambda x: x.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-5)  # noqa: E731
    out = out + noise / rms(noise) * rms(out) * 10 ** (-rand(*noise_db) / 20) * coin(0.7 * strength)

    # Clipping.
    peak = out.abs().amax(1, keepdim=True).clamp_min(1e-5)
    limit = torch.where(coin(0.1 * strength) > 0, rand(0.25, 0.8), torch.full_like(peak, 10.0)) * peak
    return torch.maximum(torch.minimum(out, limit), -limit)


@torch.no_grad()
def low_background(n: int, sr: int = 48000, device=None) -> torch.Tensor:
    """[n] unit-RMS low background: rumble (30-200 Hz noise), mains hum (50 or 60 Hz and harmonics) or a fan/HVAC
    tone (70-300 Hz, slowly wobbling), alone or mixed, over a little broadband room noise."""
    u = lambda lo, hi: float(torch.empty(1).uniform_(lo, hi))  # noqa: E731
    t = torch.arange(n, device=device) / sr
    f = torch.fft.rfftfreq(n, 1 / sr, device=device)
    unit = lambda x: x / x.pow(2).mean().sqrt().clamp_min(1e-8)  # noqa: E731
    parts = []
    kind = u(0, 1)
    if kind < 0.5 or kind >= 0.8:  # rumble: traffic, building, handling
        hi = u(80, 250)
        X = torch.fft.rfft(torch.randn(n, device=device)) * f.clamp_min(20) ** (-u(0.0, 2.0))
        X[(f < 25) | (f > hi)] = 0
        parts.append(unit(torch.fft.irfft(X, n)) * u(0.5, 1.0))
    if kind >= 0.5:  # tonal: mains hum, or a fan / HVAC tone that drifts a little
        f0 = random.choice((50.0, 60.0)) if u(0, 1) < 0.5 else u(70, 300)
        phase = 2 * math.pi * f0 * t + u(0, 2.5) * torch.sin(2 * math.pi * u(0.05, 0.5) * t + u(0, 6.3))
        tone = sum(u(0, 1) ** k * torch.sin((k + 1) * phase + u(0, 6.3)) for k in range(int(u(1, 6))))
        parts.append(unit(tone) * u(0.5, 1.0))
    room = torch.fft.irfft(torch.fft.rfft(torch.randn(n, device=device)) * f.clamp_min(20) ** (-1.0), n)
    parts.append(unit(room) * u(0.05, 0.4))
    return unit(sum(parts))


@torch.no_grad()
def add_noise(wav: torch.Tensor, share: float = 0.6, silent: float = 0.12, sr: int = 48000) -> tuple[torch.Tensor, torch.Tensor]:
    """Non-voice sounds a microphone picks up, for teaching a decoder to stay quiet through them.

    [B, N] clean -> (input, target). For `share` of the examples the input gains steady background
    noise and/or short bursts (clicks, snaps, claps, thumps) while the target stays clean; for `silent`
    of them the voice is removed as well, so the input is noise alone and the target is silence."""
    b, n = wav.shape
    dev = wav.device
    inp, target = wav.clone(), wav.clone()
    freq = torch.fft.rfftfreq(n, 1 / sr, device=dev).clamp_min(20)
    u = lambda lo, hi: float(torch.empty(1).uniform_(lo, hi))  # noqa: E731
    for i in range(b):
        r = u(0, 1)
        if r >= share:
            continue
        if r < silent:
            inp[i], target[i] = 0.0, 0.0
        if r < silent or u(0, 1) < 0.6:  # steady noise with a random tilt, far below ordinary speech
            x = torch.fft.irfft(torch.fft.rfft(torch.randn(n, device=dev)) * freq ** (-u(0.0, 1.5)), n)
            inp[i] += x / x.pow(2).mean().sqrt() * 10 ** (u(-65, -35) / 20)
        if u(0, 1) < 0.75:
            for _ in range(int(u(1, 6))):  # bursts: 3-90 ms of band-limited noise with a sharp start and a decaying tail
                k = int(u(0.003, 0.09) * sr)
                at = int(u(0, n - k))
                burst = torch.randn(k, device=dev) * torch.exp(-torch.arange(k, device=dev) / (k / u(3, 8)))
                # filtered at a power-of-2 length, then cut back: random lengths would each make a new GPU FFT plan
                nfft = 1 << (k - 1).bit_length()
                f = torch.fft.rfftfreq(nfft, 1 / sr, device=dev)
                lo = 10 ** u(1.6, 3.5)
                spec = torch.fft.rfft(burst, n=nfft)
                spec[(f < lo) | (f > min(lo * u(2, 10), 14000.0))] = 0
                burst = torch.fft.irfft(spec, n=nfft)[:k]
                inp[i, at : at + k] += burst / burst.abs().max().clamp_min(1e-6) * 10 ** (u(-35, -3) / 20)
    return inp.clamp(-1.0, 1.0), target


@torch.no_grad()
def add_silent_transients(src: torch.Tensor, target: torch.Tensor, sr: int = 48000) -> torch.Tensor:
    """For already-silent target examples in a batch, keep half as pure digital silence and give half a faint
    room floor plus 1-2 short impulsive clicks/thumps (2-18 ms) while `target` stays 0, so dead air and brief
    mic clicks come out silent without dulling whispers or laughs on voiced/breathy examples."""
    rms = target.pow(2).mean(dim=-1).sqrt()
    silent_idx = torch.nonzero(rms < 1e-4, as_tuple=False).flatten().tolist()
    if not silent_idx:
        return src
    out = src.clone()
    n = out.shape[-1]
    dev = out.device
    freq = torch.fft.rfftfreq(n, 1 / sr, device=dev).clamp_min(20)
    u = lambda lo, hi: float(torch.empty(1).uniform_(lo, hi))  # noqa: E731
    for i in silent_idx:
        if u(0, 1) < 0.45:  # pure digital silence input -> exact digital silence output
            out[i].zero_()
            continue
        x = torch.fft.irfft(torch.fft.rfft(torch.randn(n, device=dev)) * freq ** (-u(0.3, 1.4)), n)
        out[i] = x / x.pow(2).mean().sqrt().clamp_min(1e-6) * 10 ** (u(-72, -52) / 20)
        for _ in range(int(u(1, 3))):
            k = int(u(0.002, 0.018) * sr)
            at = int(u(0, max(1, n - k)))
            burst = torch.randn(k, device=dev) * torch.exp(-torch.arange(k, device=dev) / max(1.0, k / u(4, 9)))
            out[i, at : at + k] += burst / burst.abs().max().clamp_min(1e-6) * 10 ** (u(-32, -8) / 20)
    return out.clamp(-1.0, 1.0)


@torch.no_grad()
def fricative_mask(wav: torch.Tensor, bright_db: float = 0.0, floor_db: float = -60.0) -> torch.Tensor:
    """[B, N] at 48 kHz -> [B, T] 0/1: the s/sh/breath frames, whose 2-8 kHz power exceeds their 0.25-2 kHz power
    (tone brightness > `bright_db`) and whose 10 ms level is above `floor_db` (dB RMS, full scale 0)."""
    from causalvc.decoder.model import loudness, tone

    bright, level = tone(wav)[..., 0], loudness(wav)
    t = min(bright.shape[1], level.shape[1])
    return ((bright[:, :t] > bright_db) & (level[:, :t] > floor_db)).float()


@torch.no_grad()
def fricative_gain(wav: torch.Tensor, share: float, lo_db: float = -6.0, hi_db: float = 12.0, cut_hz: float = 2500.0,
                   sr: int = 48000) -> tuple[torch.Tensor, torch.Tensor]:
    """The s/sh/breath highs of a decoder's input louder or softer, for teaching it the target's own "s" level
    instead of copying the microphone's (ADR 0002, Dec 3): for `share` of the examples, a gain drawn from
    U(lo_db, hi_db) on everything above `cut_hz` in their fricative frames (5 ms ramps at the edges; vowels
    untouched). [B, N] -> ([B, N], the gain in dB per example, 0 for the ones left alone)."""
    b, n = wav.shape
    db = torch.empty(b, device=wav.device).uniform_(lo_db, hi_db) * (torch.rand(b, device=wav.device) < share).float()
    if not db.any():
        return wav, db
    frame = 480 * sr // 48000
    mask = F.interpolate(fricative_mask(wav)[:, None], size=n, mode="nearest")
    ramp = torch.hann_window(frame + 1, device=wav.device)
    mask = F.conv1d(F.pad(mask, (frame // 2, frame // 2)), (ramp / ramp.sum())[None, None])[:, 0, :n]
    f = torch.fft.rfftfreq(n, 1 / sr, device=wav.device)
    high = torch.fft.irfft(torch.fft.rfft(wav) * torch.sigmoid((f - cut_hz) / 150.0), n)  # zero-phase
    gain = 10 ** (db[:, None] / 20) - 1.0
    return (wav + gain * mask * high).clamp(-1.0, 1.0), db


@torch.no_grad()
def colour(wav: torch.Tensor, share: float = 0.5, sr: int = 48000) -> torch.Tensor:
    """Microphone and voice colour on a decoder's input, for teaching it to give the same voice whatever
    the microphone: [B, N] -> [B, N], for `share` of the examples (the rest pass unchanged); the clean
    signal stays the target.

    Each coloured example gets a smooth random tone curve; then, each by chance, a treble shelf (a bright
    or dull microphone), extra breath (high-band noise that follows the voice's own level, as in a
    breathy voice or a close bright microphone), a low-pass (cheap microphones, codecs) and light room
    reflections. Everything stays time-aligned with the target."""
    b, n = wav.shape
    dev = wav.device
    pick = (torch.rand(b, 1, device=dev) < share).float()
    if not pick.any():
        return wav
    rand = lambda lo, hi: torch.empty(b, 1, device=dev).uniform_(lo, hi)  # noqa: E731
    coin = lambda p: (torch.rand(b, 1, device=dev) < p).float()  # noqa: E731
    tail = int(0.25 * sr)
    m = n + tail
    freq = torch.fft.rfftfreq(m, 1 / sr, device=dev)[None]
    octave = torch.log2(freq.clamp_min(50) / 50)  # 0 at 50 Hz, about 8.9 at 24 kHz

    # Tone: up to +-6 dB over 7 smooth control points spread by octave.
    points = torch.empty(b, 1, 7, device=dev).uniform_(-6, 6)
    curve = F.interpolate(points, size=1024, mode="linear", align_corners=True)[:, 0]
    at = (octave / octave.max() * 1023).round().long().expand(b, -1)
    gain_db = torch.gather(curve, 1, at)
    # Treble shelf above 2-7 kHz, -12 to +12 dB: half of the coloured examples.
    corner = rand(2000, 7000)
    shelf = torch.sigmoid(4 * torch.log2(freq.clamp_min(1) / corner))
    gain_db = gain_db + shelf * rand(-12, 12) * coin(0.5)
    spec = torch.fft.rfft(wav, m) * 10 ** (gain_db / 20)
    # Low-pass, 12 dB/octave above 3.5-9 kHz: a fifth of them.
    spec = spec * (coin(0.2) * (1 / (1 + (freq / rand(3500, 9000)) ** 2) - 1) + 1)
    # Room: a short decaying tail after the direct sound, 12-30 dB down: a quarter of them.
    t = torch.arange(tail, device=dev)[None] / sr
    rir = torch.randn(b, tail, device=dev) * torch.exp(-6.9 * t / rand(0.05, 0.25))
    rir = rir / rir.pow(2).sum(1, keepdim=True).sqrt() * 10 ** (rand(-30, -12) / 20) * coin(0.25)
    rir[:, 0] = 1.0
    out = torch.fft.irfft(spec * torch.fft.rfft(rir, m), m)[:, :n]

    # Breath: noise above 3-6 kHz shaped by the voice's own 10 ms level, 15-35 dB under it: a third of them.
    hop = sr // 100
    level = F.avg_pool1d(wav.pow(2)[:, None], hop, hop, ceil_mode=True)[:, 0].sqrt()
    envelope = F.interpolate(level[:, None], size=n, mode="linear", align_corners=False)[:, 0]
    nf = torch.fft.rfftfreq(n, 1 / sr, device=dev)[None]
    noise = torch.fft.irfft(torch.fft.rfft(torch.randn(b, n, device=dev)) * torch.sigmoid(4 * torch.log2(nf.clamp_min(1) / rand(3000, 6000))), n)
    noise = noise / noise.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-6)
    out = out + noise * envelope * 10 ** (-rand(15, 35) / 20) * coin(0.33)

    # Same overall level as before, so only the colour changes.
    rms = lambda x: x.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-6)  # noqa: E731
    out = out * rms(wav) / rms(out)
    return (pick * out + (1 - pick) * wav).clamp(-1.0, 1.0)


@torch.no_grad()
def breathiness(wav: torch.Tensor, f0: torch.Tensor, share: float = 0.5, sr: int = 48000) -> torch.Tensor:
    """Breathier or cleaner voicing on a decoder's input, so the voice's own habitual breathiness comes from
    the speaker and not from whoever is talking: [B, N] and F0 [B, T] (Hz per 10 ms frame, 0 unvoiced) ->
    [B, N], for `share` of the examples (the rest pass unchanged); the clean signal stays the target.

    Half of those get breath: noise shaped like the voice's own smoothed spectrum, 3-16 dB under it, on
    voiced stretches only (a breathy speaker; consonants stay as they are). The other half get cleaner:
    each voiced sample averaged with the same point 1 pitch period before and after (2 as well where the
    pitch is steady, so glides keep their upper harmonics), which keeps the harmonics and cancels the
    noise between them (a pressed speaker). Everything stays time-aligned with the target."""
    b, n = wav.shape
    dev = wav.device
    pick = torch.rand(b, device=dev) < share
    if not pick.any():
        return wav
    add = torch.rand(b, device=dev) < 0.5
    out = wav.clone()
    rms = lambda x: x.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-6)  # noqa: E731
    f0 = f0.float()

    def samples(frames: torch.Tensor) -> torch.Tensor:
        """A per-frame 0/1 mask -> per sample, with a 10 ms crossfade at the edges."""
        up = F.interpolate(frames[:, None], size=n, mode="nearest")
        return F.avg_pool1d(up, 481, 1, 240, count_include_pad=False)[:, 0]

    # voiced where this frame and both neighbours are
    voiced = -F.max_pool1d(-(f0 > 0).float()[:, None], 3, 1, 1)[:, 0]

    rows = (pick & add).nonzero()[:, 0]
    if len(rows):
        x = wav[rows]
        win = torch.hann_window(1024, device=dev)
        spec = torch.stft(x, 1024, 256, window=win, return_complex=True)
        # The spectrum smoothed across about 560 Hz: the vocal tract's shape without the harmonics.
        mag = F.avg_pool1d(spec.abs().transpose(1, 2).reshape(-1, 1, spec.shape[1]), 13, 1, 6, count_include_pad=False)
        mag = mag.reshape(len(rows), -1, spec.shape[1]).transpose(1, 2)
        phase = torch.rand_like(mag) * 2 * math.pi
        noise = torch.istft(torch.polar(mag, phase), 1024, 256, window=win, length=n) * samples(voiced[rows])
        level = torch.empty(len(rows), 1, device=dev).uniform_(3, 16)
        y = x + noise / rms(noise) * rms(x) * 10 ** (-level / 20)
        out[rows] = y * rms(x) / rms(y)

    rows = (pick & ~add).nonzero()[:, 0]
    if len(rows):
        x = wav[rows]
        hz = F.interpolate(f0[rows, None], size=n, mode="nearest")[:, 0]
        period = sr / hz.clamp_min(50)
        # steady: the pitch moves under 3% between the neighbouring frames
        prev, nxt = F.pad(f0[rows], (1, 0), mode="replicate")[:, :-1], F.pad(f0[rows], (0, 1), mode="replicate")[:, 1:]
        steady = voiced[rows] * ((nxt - prev).abs() < 0.03 * f0[rows].clamp_min(1)).float()
        idx = torch.arange(n, device=dev, dtype=torch.float32)[None]

        def at(offset: torch.Tensor) -> torch.Tensor:
            pos = (idx + offset).clamp(0, n - 1)
            lo = pos.floor().long()
            frac = pos - lo
            return torch.gather(x, 1, lo) * (1 - frac) + torch.gather(x, 1, (lo + 1).clamp_max(n - 1)) * frac

        one = (x + at(-period) + at(period)) / 3
        y = one
        if random.random() < 0.5:
            two = (x + at(-period) + at(period) + at(-2 * period) + at(2 * period)) / 5
            m2 = samples(steady)
            y = m2 * two + (1 - m2) * one
        m = samples(voiced[rows])
        y = m * y + (1 - m) * x
        out[rows] = y * rms(x) / rms(y)
    return out.clamp(-1.0, 1.0)


@torch.no_grad()
def steady_periodicity(wav: torch.Tensor, f0: torch.Tensor, sr: int = 48000, hop: int = 480, lags: int = 21) -> torch.Tensor:
    """How regular each voiced frame's waveform is: [B, N] audio and f0 [B, T] (Hz per hop, 0 unvoiced) ->
    [B, T], the best normalised correlation of a 3-period window with itself one period later, over lags of
    0.95-1.05 periods (so a pitch glide or a slightly wrong pitch is not mistaken for roughness); NaN where
    unvoiced. Below 0.6 sounds rough (creak, fry, a voice cracking)."""
    b, n = wav.shape
    t = f0.shape[1]
    dev = wav.device
    out = torch.full((b, t), float("nan"), device=dev)
    vo = f0 > 0
    if not vo.any():
        return out
    P = sr / f0.float().clamp_min(40.0)  # [B, T]
    c = torch.arange(t, device=dev, dtype=torch.float32)[None] * hop + hop // 2
    h = (1.5 * P).floor()
    start = (c - h).clamp_min(0)
    span = int((3.0 * P[vo]).max().item()) + 2  # longest window compared
    idx = torch.arange(span, device=dev, dtype=torch.float32)
    x = F.pad(wav.float(), (0, span + int(1.1 * P[vo].max().item()) + 2))
    flat = x.reshape(-1)
    base = (torch.arange(b, device=dev) * x.shape[1])[:, None].float()
    best = torch.full((b, t), -1.0, device=dev)
    for j in range(lags):
        L = (P * (0.95 + 0.10 * j / (lags - 1))).round()
        nlen = (c + h + (1.05 * P).floor() + 2).clamp_max(n) - start - L  # samples compared, as the reference measure
        valid = vo & (nlen >= P)
        mask = (idx[None, None] < nlen[..., None]).float()
        pos_u = (base[..., None] + start[..., None] + idx).long()
        u = flat[pos_u] * mask
        w = flat[pos_u + L[..., None].long()] * mask
        cnt = mask.sum(-1).clamp_min(1)
        u = (u - u.sum(-1, keepdim=True) / cnt[..., None]) * mask
        w = (w - w.sum(-1, keepdim=True) / cnt[..., None]) * mask
        r = (u * w).sum(-1) / ((u * u).sum(-1) * (w * w).sum(-1) + 1e-12).sqrt()
        best = torch.where(valid, torch.maximum(best, r), best)
    return torch.where(vo, best, out)
