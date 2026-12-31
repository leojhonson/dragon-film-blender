"""Shared maths: noise, signed-distance sculpting, sweeps, plates, scale cells.
SDF capsule/ellipsoid + polynomial smooth-min approach follows Leonxlnx/ink-dragon (MIT); formulas are the standard ones.
"""

import numpy as np
from scipy.spatial import cKDTree


def sstep(a, b, x):
    """a soft step from 0 to 1 between a and b. The most used line in this project"""
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    """a mix of a and b"""
    return a + (b - a) * t


def nrm(v, ax=-1):
    """makes an arrow exactly one long"""
    return v / (np.linalg.norm(v, axis=ax, keepdims=True) + 1e-12)


# ---- gradient noise
_r = np.random.default_rng(7)
_P = np.concatenate([_r.permutation(256)] * 3)
_G = nrm(_r.normal(size=(256, 3)))


def noise(p, f=1.0, seed=0):
    """smooth random hills and valleys (gradient noise)"""
    p = np.asarray(p) * f + seed * 17.13
    i = np.floor(p).astype(int)
    d = p - i
    u = d * d * d * (d * (d * 6 - 15) + 10)
    i &= 255
    out = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                h = _P[_P[_P[(i[..., 0] + a) & 255] + ((i[..., 1] + b) & 255)] + ((i[..., 2] + c) & 255)]
                g = _G[h]
                dd = d - np.array([a, b, c])
                w = (
                    (u[..., 0] if a else 1 - u[..., 0])
                    * (u[..., 1] if b else 1 - u[..., 1])
                    * (u[..., 2] if c else 1 - u[..., 2])
                )
                out = out + w * (g * dd).sum(-1)
    return out * 1.6


def fbm(p, f=1.0, o=4, seed=0):
    """the same noise added up in several sizes, big and soft first, fine last"""
    s = 0
    a = 1.0
    for k in range(o):
        s = s + a * noise(p, f * 2**k, seed + k)
        a *= 0.5
    return s


def catmull(P, n=8):
    """a smooth curve through a few points"""
    P = np.asarray(P, float)
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    o = []
    for i in range(len(P) - 1):
        a, b, c, d = Q[i : i + 4]
        o.append(
            0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t**3)
        )
    return np.vstack(o + [P[-1:]])


class Box:
    """a block of space filled with numbers: how far is this place from the skin? Below zero is inside. Shapes are melted into it one by one"""

    def __init__(s, lo, hi, h):
        s.lo = np.array(lo, float)
        s.h = h
        s.n = np.ceil((np.array(hi) - s.lo) / h).astype(int) + 1
        s.ax = [(s.lo[i] + np.arange(s.n[i]) * h).astype(np.float32) for i in range(3)]
        s.d = np.full(s.n, 0.3, np.float32)

    def sub(s, lo, hi):
        a = np.clip(np.floor((np.array(lo) - s.lo) / s.h).astype(int), 0, s.n)
        b = np.clip(np.ceil((np.array(hi) - s.lo) / s.h).astype(int) + 1, 0, s.n)
        if (b <= a).any():
            return None
        sl = tuple(slice(i, j) for i, j in zip(a, b))
        return sl, s.ax[0][sl[0]][:, None, None], s.ax[1][sl[1]][None, :, None], s.ax[2][sl[2]][None, None, :]

    def put(s, sl, d, k, cut):
        c = s.d[sl]
        if cut:
            c, d = -c, d
        if k > 0:
            h = np.clip(0.5 + 0.5 * (c - d) / k, 0, 1)
            r = c + (d - c) * h - k * h * (1 - h)
        else:
            r = np.minimum(c, d)
        s.d[sl] = -r if cut else r

    def cap(s, a, b, ra, rb, k=0, cut=False, sc=(1, 1, 1)):
        a = np.array(a, float)
        b = np.array(b, float)
        sc = np.array(sc, float)
        p = max(ra, rb) * max(1, sc.max()) + 3 * k + 0.03
        q = s.sub(np.minimum(a, b) - p, np.maximum(a, b) + p)
        if q is None:
            return
        sl, x, y, z = q
        ba = (b - a) / sc
        X = (x - a[0]) / sc[0]
        Y = (y - a[1]) / sc[1]
        Z = (z - a[2]) / sc[2]
        t = np.clip((X * ba[0] + Y * ba[1] + Z * ba[2]) / (ba @ ba + 1e-12), 0, 1)
        d = (
            np.sqrt((X - ba[0] * t) ** 2 + (Y - ba[1] * t) ** 2 + (Z - ba[2] * t) ** 2) - (ra + (rb - ra) * t)
        ) * sc.min()
        s.put(sl, d.astype(np.float32), k, cut)

    def ell(s, c, r, k=0, cut=False, R=None):
        c = np.array(c, float)
        r = np.array(r, float)
        p = r.max() + 3 * k + 0.03
        q = s.sub(c - p, c + p)
        if q is None:
            return
        sl, x, y, z = q
        X = x - c[0]
        Y = y - c[1]
        Z = z - c[2]
        if R is not None:
            X, Y, Z = [X * R[0][i] + Y * R[1][i] + Z * R[2][i] for i in range(3)]
        a = np.sqrt((X / r[0]) ** 2 + (Y / r[1]) ** 2 + (Z / r[2]) ** 2)
        b = np.sqrt((X / r[0] ** 2) ** 2 + (Y / r[1] ** 2) ** 2 + (Z / r[2] ** 2) ** 2) + 1e-9
        s.put(sl, (a * (a - 1) / b).astype(np.float32), k, cut)

    def chain(s, P, r, k=0, cut=False, n=5):
        C = catmull(P, n)
        rr = np.interp(np.linspace(0, 1, len(C)), np.linspace(0, 1, len(r)), r)
        for i in range(len(C) - 1):
            s.cap(C[i], C[i + 1], rr[i], rr[i + 1], k if i == 0 or not cut else 0, cut)

    def mesh(s, level=0.0):
        from skimage.measure import marching_cubes

        v, f, _, _ = marching_cubes(s.d, level, allow_degenerate=False)
        return v * s.h + s.lo, f[:, ::-1].copy()


def compact(v, f, *at):
    """throws away points that no face uses"""
    u, i = np.unique(f, return_inverse=True)
    return (v[u], i.reshape(f.shape)) + tuple(a[u] for a in at)


def vnormals(v, f):
    """the direction that points out of the skin, for every point"""
    if f.shape[1] == 4:
        f = np.vstack([f[:, :3], f[:, [0, 2, 3]]])
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    o = np.zeros_like(v)
    for k in range(3):
        for c in range(3):
            o[:, c] += np.bincount(f[:, k], n[:, c], len(v))
    return nrm(o)


def relax(v, f, it=3, lam=0.5, mu=-0.52):
    """smooths a mesh without shrinking it"""
    import scipy.sparse as sp

    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.vstack([e, e[:, ::-1]])
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(v),) * 2).tocsr()
    A.data[:] = 1
    D = np.asarray(A.sum(1)).ravel()[:, None]
    for _ in range(it):
        for l in (lam, mu):
            v = v + l * (A @ v / D - v)
    return v


def frames(C, up):
    """carries a sideways and an upward direction along a curve without twisting"""
    T = nrm(np.gradient(C, axis=0))
    N = np.zeros_like(C)
    u = np.array(up, float)
    for i in range(len(C)):
        u = u - (u @ T[i]) * T[i]
        u /= np.linalg.norm(u) + 1e-12
        N[i] = u
    return T, N, np.cross(T, N)


def tube(C, r, up=(0, 0, 1), m=12, flat=1.0, prof=None):
    """closed tapered tube; returns v,quads,(u,ang)"""
    T, N, B = frames(C, up)
    a = np.linspace(0, 2 * np.pi, m, endpoint=False)
    n = len(C)
    r = np.broadcast_to(r, (n,)) if np.ndim(r) < 2 else r
    rr = r[:, None] if r.ndim == 1 else r
    if prof is not None:
        rr = rr * prof(np.linspace(0, 1, n)[:, None], a[None])
    v = C[:, None] + rr[..., None] * (
        np.cos(a)[None, :, None] * N[:, None] + flat * np.sin(a)[None, :, None] * B[:, None]
    )
    i = np.arange(n - 1)[:, None] * m
    j = np.arange(m)
    k = (j + 1) % m
    f = np.stack([i + j, i + m + j, i + m + k, i + k], -1).reshape(-1, 4)
    v = v.reshape(-1, 3)
    c0 = len(v)
    v = np.vstack([v, C[0], C[-1]])
    l = (n - 1) * m
    f = np.vstack(
        [
            f,
            np.stack([j, k, np.full(m, c0), np.full(m, c0)], 1),
            np.stack([l + k, l + j, np.full(m, c0 + 1), np.full(m, c0 + 1)], 1),
        ]
    )
    return v, f, np.concatenate([np.repeat(np.linspace(0, 1, n), m), [0, 1]])


def plate(base, tip, side, W, th, na=44, nb=22, shape=None, curl=0.0, cup=0.0, ridge=0.5, ser=0.0, seed=0):
    """leaf-shaped solid plate. side=across dir, normal=side x dir"""
    base = np.array(base, float)
    tip = np.array(tip, float)
    L = np.linalg.norm(tip - base)
    d = (tip - base) / L
    s = np.array(side, float)
    s = nrm(s - (s @ d) * d)
    nn = np.cross(s, d)
    a = np.linspace(0, 1, na)
    b = np.linspace(-1, 1, nb)
    w = (
        shape(a) if shape else np.minimum(1, (a + 0.25) / 0.5) ** 0.6 * np.clip(1 - a**2.2, 0, 1) ** 0.85
    ) * W
    A, Bb = np.meshgrid(a, b, indexing="ij")
    rng = np.random.default_rng(seed)
    ww = w[:, None] * (1 + ser * np.sin(A * 31 + 3 * np.sign(Bb) + seed) * np.abs(Bb) ** 4)
    q = np.stack([A, Bb, np.full_like(A, seed * 3.7)], -1)
    mid = curl * L * (A**2) - cup * W * Bb**2
    t = th * (1 - 0.92 * np.abs(Bb) ** 2.5) * (1 - 0.7 * A**1.5)
    top = (
        mid
        + t
        + ridge * th * np.exp(-((Bb / 0.13) ** 2)) * (1 - A)
        + 0.45 * th * noise(q * np.array([5, 2.2, 1]), 1.6)
        + 0.20
        * th
        * (1 - np.abs(np.sin(Bb * 13 * (1 + 0.5 * A) + 3.5 * noise(q * np.array([2.5, 1, 1]), 1.4)))) ** 2
        * (1 - np.abs(Bb) ** 4)
        * -1.6
        - 0.22 * th * np.exp(-(((np.abs(Bb) - 0.80) / 0.06) ** 2))
    )
    bot = mid - t
    P = lambda h: base + d * (A * L)[..., None] + s * (Bb * ww)[..., None] + nn * h[..., None]
    v = np.vstack([P(top).reshape(-1, 3), P(bot).reshape(-1, 3)])
    o = na * nb
    i, j = np.meshgrid(np.arange(na - 1), np.arange(nb - 1), indexing="ij")
    i = (i * nb + j).ravel()
    f1 = np.stack([i, i + nb, i + nb + 1, i + 1], 1)
    f2 = f1[:, ::-1] + o
    e = np.concatenate(
        [
            np.arange(nb),
            np.arange(1, na) * nb + nb - 1,
            (na - 1) * nb + np.arange(nb - 2, -1, -1),
            np.arange(na - 2, 0, -1) * nb,
        ]
    )
    e2 = np.roll(e, -1)
    f3 = np.stack([e, e2, e2 + o, e + o], 1)
    f = np.vstack([f1, f2, f3])
    # orient outward
    c = v[f].mean(1)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if (n[: len(f1)] @ nn).sum() < 0:
        f = f[:, ::-1]
    return v, f, np.tile(A.ravel(), 2)


def cells(v, rad, flow, seed=0, edge=0.28):
    """scale cells grown on a surface: blue-noise centres, F2-F1 borders, tips lifted along `flow`"""
    rng = np.random.default_rng(seed)
    T = cKDTree(v)
    rad = np.broadcast_to(rad, (len(v),))
    cov = np.zeros(len(v), bool)
    C = []
    for i in rng.permutation(len(v)):
        if cov[i]:
            continue
        C.append(i)
        cov[T.query_ball_point(v[i], rad[i])] = True
    C = np.array(C)
    S = cKDTree(v[C])
    d, j = S.query(v, k=6)
    d = d / rad[C][j]
    al = ((v[:, None] - v[C][j]) * flow[:, None]).sum(-1) / rad[C][j]
    d = d - 0.30 * al
    o = np.argsort(d, 1)
    d = np.take_along_axis(d, o, 1)
    j0 = j[np.arange(len(v)), o[:, 0]]
    t = np.take_along_axis(al, o[:, :1], 1)[:, 0]
    return sstep(0, edge, d[:, 1] - d[:, 0]) * (0.62 + 0.55 * t + 0.12 * rng.normal(size=len(C))[j0]), j0
