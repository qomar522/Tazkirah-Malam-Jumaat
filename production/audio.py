"""Synthesised soft ambient score + subtle sound design (no external assets)."""
import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt, sosfiltfilt

SR = 48000


def note(n):
    """MIDI note -> Hz."""
    return 440.0 * 2 ** ((n - 69) / 12)


def lp(x, f, order=4):
    return sosfiltfilt(butter(order, f, "low", fs=SR, output="sos"), x, axis=0)


def hp(x, f, order=2):
    return sosfiltfilt(butter(order, f, "high", fs=SR, output="sos"), x, axis=0)


def reverb_ir(seconds=3.2, seed=0, tone=5000):
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal((n, 2)) * np.exp(-t * 6.9 / seconds)[:, None]
    ir = lp(ir, tone)
    ir[: int(0.012 * SR)] *= np.linspace(0, 1, int(0.012 * SR))[:, None]
    return ir / np.sqrt((ir ** 2).sum(axis=0, keepdims=True))


def reverb(x, wet=0.35, seconds=3.2, seed=0, tone=5000):
    ir = reverb_ir(seconds, seed, tone)
    y = np.stack([fftconvolve(x[:, c], ir[:, c])[: len(x)] for c in range(2)], axis=1)
    return x * (1 - wet) + y * wet * 1.4


def ambient_pad(dur, seed=3):
    """Slow, warm, non-percussive pad in D (harmonic minor colour)."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    chords = [[50, 57, 62, 65, 69], [46, 53, 58, 62, 65], [43, 50, 55, 58, 62], [45, 52, 57, 61, 64]]
    step, xf = 8.0, 3.5
    k = 0
    start = -1.0
    while start < dur:
        ch = chords[k % len(chords)]
        a, b = max(start, 0), min(start + step + xf, dur)
        i0, i1 = int(a * SR), int(b * SR)
        tt = t[i0:i1] - start
        env = np.minimum(1, tt / xf) * np.minimum(1, (step + xf - tt) / xf)
        env = np.clip(env, 0, 1) ** 1.5
        for m in ch:
            f = note(m)
            for c, det in enumerate((0.9985, 1.0015)):
                ph = rng.uniform(0, 6.28)
                w = (np.sin(2 * np.pi * f * det * tt + ph)
                     + 0.22 * np.sin(4 * np.pi * f * det * tt + ph)
                     + 0.06 * np.sin(6 * np.pi * f * det * tt + ph))
                trem = 0.85 + 0.15 * np.sin(2 * np.pi * rng.uniform(0.05, 0.12) * tt + ph)
                out[i0:i1, c] += w * env * trem * (0.6 if m < 50 else 0.35)
        start += step
        k += 1
    # low drone on D
    drone = np.sin(2 * np.pi * note(38) * t) * 0.35 * (0.8 + 0.2 * np.sin(2 * np.pi * 0.07 * t))
    out += drone[:, None]
    # sparse soft bell motif (D harmonic minor)
    motif = [74, 77, 76, 73, 74, 69, 70, 69]
    bt = 2.0
    j = 0
    while bt < dur - 1:
        f = note(motif[j % len(motif)])
        i0 = int(bt * SR)
        L = min(int(4.0 * SR), n - i0)
        tt = np.arange(L) / SR
        bell = (np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(2 * np.pi * f * 2.01 * tt) * np.exp(-tt * 2)
                ) * np.exp(-tt * 1.1) * np.minimum(1, tt / 0.015)
        pan = 0.5 + 0.3 * np.sin(j * 1.7)
        out[i0:i0 + L, 0] += bell * 0.22 * (1 - pan)
        out[i0:i0 + L, 1] += bell * 0.22 * pan
        bt += rng.choice([2.5, 3.0, 3.5, 4.0])
        j += 1
    out = lp(out, 3800)
    out = reverb(out, wet=0.45, seconds=4.5, seed=seed, tone=3500)
    # carve room for speech presence (1-4 kHz)
    pres = sosfiltfilt(butter(2, [1000, 4000], "band", fs=SR, output="sos"), out, axis=0)
    out = out - 0.6 * pres
    return out / (np.abs(out).max() + 1e-9)


def sfx_riser(dur=1.3, seed=1):
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal((n, 2))
    # time-varying lowpass via blocks
    out = np.zeros_like(noise)
    blk = 2048
    zi = None
    for s in range(0, n, blk):
        f = 300 + 5500 * (s / n) ** 2
        sos = butter(2, f, "low", fs=SR, output="sos")
        seg = noise[s:s + blk]
        if zi is None:
            zi = np.zeros((sos.shape[0], 2, 2))
        y, zi = sosfilt(sos, seg, axis=0, zi=zi)
        out[s:s + blk] = y
    env = (t / dur) ** 2.2
    tone = np.sin(2 * np.pi * (180 * t + 220 * t ** 2 / dur))[:, None] * 0.25
    x = (out * 0.8 + tone) * env[:, None]
    return reverb(x, wet=0.3, seconds=2.0, seed=seed)


def sfx_boom(dur=3.5, seed=2):
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = 55 * np.exp(-t * 0.35) + 30
    ph = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-t * 1.6) * np.minimum(1, t / 0.006)
    click = lp(rng.standard_normal(n), 900) * np.exp(-t * 18) * 0.6
    x = np.stack([body + click] * 2, axis=1)
    return reverb(x, wet=0.35, seconds=3.0, seed=seed, tone=2500)


def sfx_shimmer(dur=3.0, seed=4, base=1318.5):
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = np.zeros((n, 2))
    for i, (m, d) in enumerate(((1, 1.6), (1.5, 2.0), (2.0, 2.4), (2.67, 2.8), (3.0, 3.2))):
        delay = int(i * 0.06 * SR)
        tt = t[: n - delay]
        s = np.sin(2 * np.pi * base * m * tt) * np.exp(-tt * d) * np.minimum(1, tt / 0.004)
        pan = i / 4
        x[delay:, 0] += s * (1 - pan) * 0.5
        x[delay:, 1] += s * pan * 0.5
    return reverb(x, wet=0.55, seconds=3.5, seed=seed, tone=7000)


def sfx_whoosh(dur=1.1, seed=5):
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    out = np.zeros(n)
    blk = 1024
    zi = None
    for s in range(0, n, blk):
        u = s / n
        fc = 350 + 2600 * np.sin(np.pi * u) ** 2
        sos = butter(2, [fc * 0.6, fc * 1.6], "band", fs=SR, output="sos")
        if zi is None:
            zi = np.zeros((sos.shape[0], 2))
        y, zi = sosfilt(sos, noise[s:s + blk], zi=zi)
        out[s:s + blk] = y
    env = np.sin(np.pi * t / dur) ** 2.5
    pan = t / dur
    x = np.stack([out * env * (1 - pan * 0.7), out * env * (0.3 + pan * 0.7)], axis=1)
    return reverb(x, wet=0.25, seconds=1.5, seed=seed)


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-12)


def place(buf, clip, at, gain):
    i0 = int(at * SR)
    if i0 >= len(buf):
        return
    L = min(len(clip), len(buf) - i0)
    if i0 < 0:
        clip, L, i0 = clip[-i0:], L + i0, 0
    buf[i0:i0 + L] += clip[:L] * gain
