"""Clip-local E1–E6 statistics. All integer indices refer to the shared 25 Hz grid."""
import numpy as np

HZ = 25
WIDTHS = (0.5, 1, 2, 4, 8)
KERNELS = (1, 9, 19, 31, 61)
DEFAULT = 31
LAGS = np.array([-50, -25, -12, 0, 12, 25, 50])


def standardize(x):
    return (x - x.mean()) / max(x.std(), 1e-12)


def smooth(x, kernel):
    if kernel == 1:
        return x
    w = np.hanning(kernel)
    return np.convolve(np.pad(x, kernel // 2, mode="edge"), w / w.sum(), "valid")


def corr(x, y):
    """Vectorized Pearson along last axis. Constant windows stay undefined."""
    x = x - x.mean(axis=-1, keepdims=True)
    y = y - y.mean(axis=-1, keepdims=True)
    scale = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    return np.divide((x * y).sum(axis=-1), scale,
                     out=np.full_like(scale, np.nan), where=scale > 1e-10)


def grid(video, music):
    (vt, v), (mt, m) = video, music
    lo = int(np.ceil(max(vt[0], mt[0]) * HZ))
    hi = int(np.floor(min(vt[-1], mt[-1]) * HZ))
    if hi - lo < 5 * HZ:
        raise ValueError("less than five seconds of common support")
    t = np.arange(lo, hi + 1) / HZ
    return t, np.interp(t, vt, standardize(v)), np.interp(t, mt, standardize(m))


def distance(n, centers):
    """Distance to nearest cut in samples, including cuts just outside support."""
    if not len(centers):
        return np.full(n, np.inf)
    idx = np.arange(n)
    k = np.searchsorted(centers, idx)
    extended = np.r_[-np.inf, centers, np.inf]
    return np.minimum(idx - extended[k], extended[k + 1] - idx)


def analyze(t, video, music, cuts, donors, rng):
    """Return clip means. Average repeated controls before averaging clips."""
    n = len(t)
    centers = np.rint((np.asarray(cuts) - t[0]) * HZ).astype(int)
    dist = distance(n, centers)
    scores = {}

    def record(name, values):
        a = np.atleast_1d(values)
        a = a[np.isfinite(a)]
        if a.size:
            scores[name] = [float(a.mean()), float(np.abs(a).mean()), int(a.size)]

    def paired(name, a, b):
        valid = np.isfinite(a) & np.isfinite(b)
        if valid.any():
            x, y = a[valid], b[valid]
            scores[name] = [float((x-y).mean()), float((abs(x)-abs(y)).mean()),
                            int(valid.sum())]

    v, m = smooth(video, DEFAULT), smooth(music, DEFAULT)
    record("full", corr(v, m))
    if not len(centers):
        return scores

    # E1/E2/E5. Hold anchors identical across all smoothing settings.
    variants = [(k, smooth(video, k), smooth(music, k)) for k in KERNELS]
    repeats = 10
    for width in WIDTHS:
        radius = int(width * HZ / 2)
        offsets = np.arange(-radius, radius + 1)
        pool = np.arange(radius, n - radius)
        c = centers[(centers >= radius) & (centers < n - radius)]
        if not c.size:
            continue
        ci = c[:, None] + offsets
        ri = rng.choice(pool, (repeats, c.size, 1)) + offsets
        # Buffer by the widest filter to avoid smoothing across cuts.
        quiet = pool[dist[pool] > radius + max(KERNELS) // 2]
        qi = rng.choice(quiet, (repeats, c.size, 1)) + offsets if quiet.size else None
        for k, x, y in variants:
            prefix = f"window/{width}/{k}/"
            a = corr(x[ci], y[ci])
            b = corr(x[ri], y[ri])
            record(prefix + "cut", a)
            record(prefix + "random", b)
            paired(prefix + "cut_minus_random", np.broadcast_to(a, b.shape), b)
            if qi is not None:
                d = corr(x[qi], y[qi])
                record(prefix + "noncut", d)
                paired(prefix + "cut_minus_noncut", np.broadcast_to(a, d.shape), d)

    # E3. Random nonzero lags sampled on fixed support, no wraparound.
    off = np.arange(-12, 13)
    c = centers[(centers >= 62) & (centers < n - 62)]
    if c.size:
        ci = c[:, None] + off
        a = corr(v[ci], m[ci])
        record("shift/matched", a)
        shifts = rng.integers(13, 51, (repeats, c.size, 1))
        shifts *= rng.choice([-1, 1], shifts.shape)
        b = corr(v[ci], m[ci + shifts])
        record("shift/random", b)
        paired("shift/matched_minus_random", np.broadcast_to(a, b.shape), b)
        rand = rng.integers(62, n - 62, (repeats, c.size, 1)) + off
        quiet = np.arange(62, n - 62)
        quiet = quiet[dist[quiet] > 12 + DEFAULT // 2]
        if quiet.size:
            noncut = rng.choice(quiet, (repeats, c.size, 1)) + off
        for lag in LAGS:
            record(f"lag/{lag}/cut", corr(v[ci], m[ci + lag]))
            record(f"lag/{lag}/random", corr(v[rand], m[rand + lag]))
            if quiet.size:
                record(f"lag/{lag}/noncut", corr(v[noncut], m[noncut + lag]))

    c = centers[(centers >= 12) & (centers < n - 12)]
    for kind, (mt, raw) in donors.items():
        if not c.size:
            continue
        donor_t = np.arange(np.ceil(mt[0]*HZ), np.floor(mt[-1]*HZ)+1) / HZ
        if donor_t.size < 25:
            continue
        y = smooth(np.interp(donor_t, mt, standardize(raw)), DEFAULT)
        ci = c[:, None] + off
        di = rng.integers(12, len(y) - 12, (repeats, c.size, 1)) + off
        a, b = corr(v[ci], m[ci]), corr(v[ci], y[di])
        record(f"{kind}/matched", a)
        record(f"{kind}/mismatch", b)
        paired(f"{kind}/delta", np.broadcast_to(a, b.shape), b)

    # E4. Event-triggered mean in raw standardized music units.
    c = centers[(centers >= 50) & (centers < n - 50)]
    if c.size:
        controls = rng.integers(50, n - 50, (repeats, c.size))
        for lag in range(-50, 51):
            a, b = m[c + lag], m[controls + lag]
            record(f"eta/{lag}/cut", a)
            record(f"eta/{lag}/random", b)
            paired(f"eta/{lag}/delta", np.broadcast_to(a, b.shape), b)

    # E6. Raw grid avoids extra Hann leakage. Shift only masks, never signals.
    for radius in (0.25, 0.5, 1, 2):
        keep = dist > HZ * radius
        if keep.sum() < 2 * HZ or keep.all():
            continue
        a = corr(video[keep], music[keep])
        b = []
        for shift in rng.integers(1, n, repeats):
            mask = np.roll(keep, shift)
            b.append(corr(video[mask], music[mask]))
        b = np.asarray(b)
        record(f"mask/{radius}/full", corr(video, music))
        record(f"mask/{radius}/noncut", a)
        record(f"mask/{radius}/random", b)
        paired(f"mask/{radius}/delta", np.full_like(b, a), b)
    return scores
