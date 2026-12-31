"""Body: a radius profile swept along s, with overlapping back scales and belly plates as real geometry. s=0 at the skull, y=+s, z up, metres."""

import numpy as np
from shapes import *
from scipy.interpolate import PchipInterpolator as PI

L = 24.0
RP = PI(
    np.array([-1, 0, 0.03, 0.08, 0.16, 0.235, 0.33, 0.45, 0.53, 0.62, 0.72, 0.82, 0.90, 0.955, 0.985, 1.0])
    * L,
    np.array(
        [
            0.405,
            0.405,
            0.445,
            0.510,
            0.590,
            0.660,
            0.648,
            0.622,
            0.572,
            0.492,
            0.402,
            0.303,
            0.210,
            0.134,
            0.071,
            0.014,
        ]
    ),
)
R = lambda s: RP(np.clip(s, -1, L))
_s = np.linspace(-1, L - 0.02, 6000)
_sig = np.concatenate([[0], np.cumsum(0.5 * (1 / R(_s[1:]) + 1 / R(_s[:-1])) * np.diff(_s))])
SIG = lambda s: np.interp(s, _s, _sig)
SINV = lambda g: np.interp(g, _sig, _s)


def xz(s, ph):
    """smooth body section: slightly deeper than wide, keeled along the back"""
    r = R(s)
    k = 1 + 0.045 * np.exp(-((ph / 0.30) ** 2)) - 0.03 * np.exp(-(((np.abs(ph) - np.pi) / 0.5) ** 2))
    return r * 0.95 * np.sin(ph) * k, r * 1.0 * np.cos(ph) * k


# 26 scales round the body, each row this far (BR) behind the last, in units of the radius
NC = 26
A = 2 * np.pi / NC
BR = 0.21


def scales(g, ph, rng_seed=3, info=False):
    """g = arc length / radius. Each scale is a shield; its tip rides over the next row. max() gives the overlap."""
    rng = np.random.default_rng(rng_seed)
    J = rng.normal(size=(4096, NC * 2))
    K = rng.normal(size=(4096, NC * 2))
    # every point looks at the six scales that could cover it and keeps the highest one
    H = np.full(g.shape, -0.35)
    row0 = np.floor(g / BR).astype(int)
    tipm = np.zeros(g.shape)
    I = [np.zeros(g.shape) for _ in range(5)]
    I[4] -= 1
    for dr in (0, 1, 2):
        r = row0 - dr
        off = 0.5 * (r % 2)
        c0 = np.floor(ph / A - off).astype(int)
        for dc in (0, 1):
            c = c0 + dc
            pc = (c + off) * A
            ci = c % NC
            j = J[r % 4096, ci]
            k = K[r % 4096, ci]
            u = (g - (r - 0.15) * BR) / (BR * (2.16 + 0.10 * j))
            v = (ph - pc) / (A * 0.56)
            w = np.where(u < 0.42, 1.0, np.clip(1 - (np.maximum(u - 0.42, 0) / 0.58) ** 1.75, 0, 1) ** 0.80)
            ins = np.minimum(w - np.abs(v), (1 - u) * 2.2)
            h = (
                -0.12
                + 1.02 * np.clip(u, 0, 1) ** 0.9
                - 0.26 * v**2
                + 0.17 * np.exp(-((v / 0.13) ** 2)) * sstep(0.1, 0.5, u)
                + 0.06 * j
                + 0.10 * k * v
                + 0.035 * np.sin(v * 17 + 3 * k) * sstep(0.15, 0.6, u)
            )
            pw = np.abs((pc + np.pi) % (2 * np.pi) - np.pi)
            lim = 2.06 + 0.10 * k + 0.10 * np.sin(r * 0.9)
            h = np.where(
                (ins > 0) & (u > 0) & (pw < lim), -0.35 + (h + 0.35) * sstep(0, 0.16, ins) ** 0.6, -0.35
            )
            if info:
                I = [np.where(h > H, a, b_) for a, b_ in zip((u, v, j, k, ins), I)]
            tipm = np.where(h > H, sstep(0.62, 1, u), tipm)
            H = np.maximum(H, h)
    return (H, tipm, *I) if info else (H, tipm)


def belly(g, ph):
    """wide plates under the body, one behind the other, like a snake"""
    p = np.abs(np.abs(ph) - np.pi)
    bow = 0.10 * (p / 0.9) ** 2
    t = (g + bow) / (BR * 1.0)
    u = t - np.floor(t)
    return -0.05 + 0.62 * u**1.3 * sstep(1.0, 0.90, u) - 0.10 * (p / 0.8) ** 2 + 0.05 * np.sin(p * 30) * u


def bmask(g, ph):
    """where the side scales end and the belly plates begin (0 = scales, 1 = belly), with a slightly ragged border"""
    p = np.abs(ph)
    e = (
        2.18
        + 0.09 * np.sin(g * 2 * np.pi / (BR * 2))
        + 0.05 * noise(np.stack([g * 1.1, np.sign(ph) * 3.1, g * 0], -1))
    )
    return sstep(e - 0.09, e + 0.09, p)


# how high the scales stand, as a part of the body's radius
AMP = 0.092


def height(s, ph):
    """how far the skin is pushed out at place s along the body and angle ph round it, in metres"""
    g = SIG(s)
    h, t = scales(g, ph)
    b = belly(g, ph) - 0.10
    m = sstep(-0.03, 0.03, b - h)
    x, z = xz(s, ph)
    P = np.stack([x, s, z], -1)
    fine = 0.10 * fbm(P, 9.0, 3)
    fade = sstep(L, L - 1.0, s) * 0.75 + 0.25
    return R(s) * AMP * (np.maximum(h, b) + fine) * fade, m, t


def grid(nph=208, dg=BR / 8):
    """the finished body: a grid of rings, pushed out by height(), closed at the tail tip"""
    g = np.arange(np.ceil(SIG(-0.05) / BR) * BR - dg * 3.5, SIG(L - 0.03), dg)
    s = SINV(g)
    ph = -np.pi + 2 * np.pi * (np.arange(nph) + 0.5) / nph
    S, P = np.meshgrid(s, ph, indexing="ij")
    h, m, t = height(S, P)
    x, z = xz(S, P)
    r = np.hypot(x, z)
    k = 1 + h / r
    v = np.stack([x * k, S, z * k], -1)
    n, mm = S.shape
    i = np.arange(n - 1)[:, None] * mm
    j = np.arange(mm)
    jj = (j + 1) % mm
    f = np.stack([i + j, i + mm + j, i + mm + jj, i + jj], -1).reshape(-1, 4)
    v = v.reshape(-1, 3)
    l = (n - 1) * mm
    v = np.vstack([v, [0, L + 0.02, 0]])
    f = np.vstack([f, np.stack([l + j, np.full(mm, len(v) - 1), np.full(mm, len(v) - 1), l + jj], 1)])
    from paint import GV

    uv = np.stack([(P.ravel() + np.pi) / (2 * np.pi), GV(SIG(S)).ravel()], -1)
    uv = np.vstack([uv, [0.5, 1]])
    return dict(
        v=v, f=f, s=np.append(S.ravel(), L), uv=uv, belly=np.append(m.ravel(), 0), tip=np.append(t.ravel(), 0)
    )


def surf(s, ph, lift=0.0):
    """a point on the smooth body, lifted a little. Fur and fins are planted with this"""
    x, z = xz(s, ph)
    r = np.hypot(x, z)
    k = 1 + (lift) / r
    return np.stack([x * k, np.broadcast_to(s, x.shape), z * k], -1)


# ---- legs


def leg(kind, h=0.0072):
    """one leg, sculpted from about 40 sticks and balls melted together: shoulder, muscles, wrist, palm, three toes forward and one back"""
    F = kind == "front"
    if F:
        J = dict(
            sh=(0.46, 5.62, -0.05), el=(0.86, 6.02, -0.70), wr=(1.00, 5.44, -1.72), kn=(1.02, 5.18, -1.97)
        )
    else:
        J = dict(
            sh=(0.43, 12.45, -0.06), el=(0.87, 11.98, -0.74), wr=(0.98, 12.58, -1.73), kn=(1.01, 12.33, -2.01)
        )
    J = {k: np.array(v, float) for k, v in J.items()}
    sh, el, wr, kn = J["sh"], J["el"], J["wr"], J["kn"]
    fw = nrm(kn - wr)
    sd = nrm(np.cross(fw, [0, 0, 1]))
    sd = sd if sd[0] > 0 else -sd
    up = np.cross(sd, fw)
    up = up if up[2] > 0 else -up
    y0 = sh[1]
    B = Box((0.02, min(sh[1], kn[1]) - 1.10, -2.85), (1.80, max(sh[1], el[1], wr[1]) + 0.55, 0.62), h)
    X, Y, Z = np.meshgrid(*B.ax, indexing="ij", sparse=True)
    r = R(Y).astype(np.float32)
    body = (np.sqrt((X / 0.95) ** 2 + Z**2) - r) * 0.97
    B.d[:] = np.minimum(body, 0.3)
    import copy

    leg = copy.copy(B)
    leg.d = np.full(B.n, 0.6, np.float32)
    G = 1.20
    _c, _e = leg.cap, leg.ell
    leg.cap = lambda a, b, ra, rb, k=0: _c(a, b, ra * G, rb * G, k)
    leg.ell = lambda c, r, k=0: _e(c, np.array(r) * G, k)
    q = 0.10
    if F:
        leg.cap(sh + [-0.02, 0.10, 0.22], sh + [0.06, -0.05, -0.08], 0.10, 0.17, q)  # shoulder blade
        leg.cap(sh, lerp(sh, el, 0.45), 0.17, 0.155, q)
        leg.cap(lerp(sh, el, 0.45), el, 0.150, 0.105, 0.06)
        leg.cap(sh + [0.05, 0.02, -0.10], lerp(sh, el, 0.75) + [0, -0.04, -0.05], 0.10, 0.07, 0.06)
    else:
        leg.cap(sh + [-0.02, 0.20, 0.18], sh + [0.08, -0.02, -0.04], 0.13, 0.20, q)  # haunch
        leg.cap(sh, lerp(sh, el, 0.5), 0.205, 0.175, q)
        leg.cap(lerp(sh, el, 0.5), el, 0.170, 0.110, 0.06)
        leg.cap(sh + [0.03, 0.16, -0.10], lerp(sh, el, 0.8) + [0, 0.06, -0.04], 0.13, 0.07, 0.07)
    # forearm and wrist
    d2 = nrm(wr - el)
    b2 = nrm(np.cross(d2, [1, 0, 0]))
    leg.cap(el, lerp(el, wr, 0.32), 0.105, 0.120, 0.04)
    leg.cap(lerp(el, wr, 0.28) + b2 * 0.02, lerp(el, wr, 0.70) + b2 * 0.01, 0.112, 0.072, 0.05)
    leg.cap(lerp(el, wr, 0.65), wr, 0.074, 0.066, 0.04)
    leg.cap(
        lerp(el, wr, 0.05) - b2 * 0.05, lerp(el, wr, 0.55) - b2 * 0.045, 0.062, 0.035, 0.05
    )  # second forearm muscle
    leg.ell(el - nrm(lerp(sh, wr, 0.5) - el) * 0.045, (0.075, 0.075, 0.075), 0.05)  # elbow / knee cap
    leg.ell(wr + up * 0.02, (0.075, 0.075, 0.065), 0.04)
    # palm: a flat fan of four tendons over a soft pad
    for t in (-0.075, 0, 0.075):
        leg.cap(wr + sd * t * 0.45 + fw * 0.03 + up * 0.012, kn + sd * t + up * 0.006, 0.040, 0.040, 0.030)
    leg.ell(kn - up * 0.030 - fw * 0.07, (0.085, 0.095, 0.040), 0.035)
    # toes: three joints each, a knuckle ball at every joint, and a claw
    fings = []
    claws = []
    sp = [
        (-0.50, 0.105, 1.0),
        (-0.02, 0.0, 1.14),
        (0.46, -0.105, 1.0),
        (2.55 if F else 2.7, 0.0, 0.82),
    ]  # three forward, one back
    for i, (a, o, ln) in enumerate(sp):
        d = nrm(fw * np.cos(a) - sd * np.sin(a))
        d = nrm(d - [0, 0, d[2] * 0.55])
        u2 = nrm(np.array([0, 0, 1.0]) - d * d[2])
        b = kn - sd * o - fw * 0.03 if i < 3 else wr + fw * 0.09 - up * 0.045 + sd * 0.03
        l = 0.205 * ln
        a1 = b + (d * 0.96 + u2 * 0.20) * l
        a2 = a1 + (d * 0.99 - u2 * 0.10) * l * 0.98
        a3 = a2 + (d * 0.84 - u2 * 0.54) * l * 0.80
        leg.cap(b, a1, 0.040, 0.030, 0.026)
        leg.ell(a1 + u2 * 0.004, (0.036,) * 3, 0.026)
        leg.cap(a1, a2, 0.029, 0.026, 0.010)
        leg.ell(a2 + u2 * 0.004, (0.032,) * 3, 0.024)
        leg.cap(a2, a3, 0.026, 0.027, 0.010)
        leg.ell(lerp(a1, a2, 0.5) - u2 * 0.014, (0.029, 0.029, 0.024), 0.022)
        leg.ell(a3 - u2 * 0.006, (0.030,) * 3, 0.020)
        dc = nrm(a3 - a2)
        C = catmull(
            [
                a3 - dc * 0.030 + u2 * 0.008,
                a3 + dc * 0.040 + u2 * 0.006,
                a3 + dc * 0.110 - u2 * 0.006,
                a3 + dc * 0.160 - u2 * 0.055,
            ],
            7,
        )
        t = np.linspace(0, 1, len(C))
        claws.append(tube(C, 0.033 * (1 - t**1.6) ** 0.9 + 0.0012, u2, 18, 0.70))
        fings.append((b, a1, a2, a3))
    k = 0.13
    hh = np.clip(0.5 + 0.5 * (B.d - leg.d) / k, 0, 1)
    un = B.d + (leg.d - B.d) * hh - k * hh * (1 - hh)
    B.d = un.astype(np.float32)
    # from formula to skin, then cut away everything that belongs to the body
    v, f = B.mesh()
    bd = (np.hypot(v[:, 0] / 0.95, v[:, 2]) - R(v[:, 1])) * 0.97
    rs = R(v[:, 1])
    keep = (bd > 0.0025)[f].all(1) & (np.hypot(v[:, 0] / 0.95, v[:, 2]) > rs * 0.9)[f].all(1)
    f = f[keep]
    # largest piece only
    import scipy.sparse as sps
    from scipy.sparse.csgraph import connected_components as cc

    v, f = compact(v, f)
    n, l = cc(
        sps.coo_matrix(
            (np.ones(len(f) * 2), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), (len(v),) * 2
        )
    )
    g = np.bincount(l).argmax()
    f = f[(l == g)[f[:, 0]]]
    v, f = compact(v, f)
    v0 = relax(v, f, 3)
    bd = np.hypot(v0[:, 0] / 0.95, v0[:, 2]) - R(v0[:, 1])
    # scales: big on the shoulder, small on the hand, flowing down the limb
    segs = [(sh, el), (el, wr), (wr, kn)]
    D = []
    T = []
    for a, b in segs:
        ab = b - a
        t = np.clip(((v0 - a) @ ab) / (ab @ ab), 0, 1)
        D.append(np.linalg.norm(v0 - a - t[:, None] * ab, axis=1))
        T.append(nrm(ab))
    i = np.argmin(np.array(D), 0)
    fl = np.array(T)[i]
    n = vnormals(v0, f)
    fl = fl - (fl * n).sum(1)[:, None] * n
    fl = nrm(fl)
    dk = np.linalg.norm(v0 - kn, axis=1)
    dw = np.linalg.norm(v0 - wr, axis=1)
    rad = 0.018 + 0.042 * sstep(0.15, 1.05, np.minimum(dk, dw))
    c, _ = cells(v0, rad, fl, 11 + F)
    edge = sstep(0.0, 0.05, bd)
    a = 0.024 * sstep(0.014, 0.055, rad) * sstep(0.12, 0.55, dk)
    d = (
        a * (c - 0.35)
        + 0.004 * fbm(v0, 11.0, 3) * sstep(0.10, 0.5, dk)
        + 0.0022 * noise(v0, 16.0)
        + 0.0045 * (cells(v0, 0.021, fl, 31, 0.4)[0] - 0.4) * sstep(0.62, 0.40, dk)
        - 0.016 * sstep(0.085, 0.0, bd)
    )
    if globals().get("NODET"):
        d = d * 0
    return dict(
        d=d, v0=v0, v=v0 + n * d[:, None], f=f, bd=bd, J=J, fing=fings, claws=claws, fw=fw, sd=sd, up=up
    )


# ---- fur and fins


def hairs(root, dirs, length, rad, seg, seed, wave=0.10, clump=None, grav=0.0, sides=3):
    """each hair is a tapered 3-sided curl; returns v,f,rootindex-param t"""
    rng = np.random.default_rng(seed)
    n = len(root)
    t = np.linspace(0, 1, seg + 1)
    side = nrm(np.cross(dirs, [0, 0, 1.0]) + 1e-6)
    up = np.cross(side, dirs)
    if clump is None:
        ph = rng.uniform(0, 6.28, (n, 2))
        fr = rng.uniform(0.8, 1.5, (n, 2))
    else:
        ph = clump[0]
        fr = clump[1]
    am = wave * length[:, None]
    x = am * np.sin(ph[:, :1] + t * 6.28 * fr[:, :1]) * t**1.1 - am * np.sin(ph[:, :1]) * 0
    z = am * np.sin(ph[:, 1:] + t * 6.28 * fr[:, 1:]) * t**1.1
    C = (
        root[:, None]
        + dirs[:, None] * (length[:, None] * t)[..., None]
        + side[:, None] * x[..., None]
        + up[:, None] * z[..., None]
        + np.array([0, 0, -grav]) * (length[:, None] * t**2)[..., None]
    )
    r = rad[:, None] * np.clip(1 - t**1.6, 0, 1) ** 0.8
    r[:, 0] *= 0.9
    a = np.arange(sides) * 2 * np.pi / sides
    ring = (
        side[:, None, None] * np.cos(a)[None, None, :, None]
        + up[:, None, None] * np.sin(a)[None, None, :, None]
    )
    v = C[:, :-1, None] + ring * r[:, :-1, None, None]
    tip = C[:, -1]
    per = seg * sides + 1
    V = np.concatenate([v.reshape(n, -1, 3), tip[:, None]], 1).reshape(-1, 3)
    f = []
    for k in range(seg - 1):
        for j in range(sides):
            jj = (j + 1) % sides
            f.append([k * sides + j, k * sides + jj, (k + 1) * sides + jj, (k + 1) * sides + j])
    for j in range(sides):
        f.append([(seg - 1) * sides + j, (seg - 1) * sides + (j + 1) % sides, per - 1, per - 1])
    f = np.array(f)
    Fc = (f[None] + np.arange(n)[:, None, None] * per).reshape(-1, 4)
    tt = np.concatenate([np.repeat(t[:-1], sides), [1]])
    return V, Fc, np.tile(tt, n)


def dorsal(n=11000, seed=5):
    """the fur along the back: 11,000 hairs, longest over the shoulders"""
    rng = np.random.default_rng(seed)
    s = rng.uniform(0.15, L - 0.4, n * 2)
    ln = np.interp(
        s / L,
        [0, 0.04, 0.12, 0.17, 0.215, 0.27, 0.33, 0.45, 0.7, 0.85, 0.95, 1],
        [0.30, 0.24, 0.24, 0.36, 0.66, 0.70, 0.38, 0.26, 0.20, 0.18, 0.25, 0.40],
    )
    keep = rng.random(n * 2) < np.interp(s / L, [0, 0.15, 0.3, 0.45, 1], [0.55, 0.8, 0.8, 0.45, 0.33])
    s = s[keep][:n]
    ln = ln[keep][:n]
    ph = rng.normal(0, 0.085, len(s)) * np.interp(s / L, [0, 0.2, 1], [1.5, 1.2, 1.0])
    root = surf(s, ph, -0.01)
    ls = (np.sin(s * 7.3) + np.sin(s * 17.1 + 1) + np.sin(s * 41 + 2)) * 0.10 + 1
    d = nrm(
        np.stack(
            [
                np.sin(ph) * 2.0 + rng.normal(0, 0.10, len(s)),
                0.95 + 0.25 * np.sin(s * 13) + rng.normal(0, 0.12, len(s)),
                0.80 + rng.normal(0, 0.12, len(s)),
            ],
            -1,
        )
    )
    l = ln * ls * rng.uniform(0.65, 1.15, len(s))
    c = (np.stack([s * 5.0, s * 3.7 + 1], -1), np.full((len(s), 2), 0.75))
    v, f, t = hairs(root, d, l, np.interp(l, [0, 0.2, 0.8], [0.003, 0.0045, 0.0065]), 5, seed, 0.075, c)
    return v, f, np.repeat(s, 16), t


def fin_ribbon(s0, s1, side, lnf, n=500, m=16, rays=5.0, sweep=1.0):
    """long frilled fin along the body: side=+1 back, -1 belly"""
    s = np.linspace(s0, s1, n)
    t = np.linspace(0, 1, m)
    S, T = np.meshgrid(s, t, indexing="ij")
    a = (S - s0) / (s1 - s0)
    w = 0.5 + 0.5 * np.cos(2 * np.pi * rays * S)
    l = lnf(a) * (0.70 + 0.30 * w**1.5)
    r = R(S) * 0.93
    y = S + sweep * l * T**1.15
    z = side * (r + l * T * 0.80)
    x = 0.05 * np.sin(2 * np.pi * rays * S / 2.0 + T) * T * np.minimum(1, l * 4)
    th = 0.003 + 0.008 * w**4 * (1 - T) + 0.012 * (1 - T) ** 4
    A_ = np.stack([x + th, y, z], -1)
    B_ = np.stack([x - th, y, z], -1)
    from head import solid

    v, f = solid(A_, B_)
    return v, f, np.tile(S.ravel(), 2)


def veil(s0, side, ln, wd, ph=2.55, n=110, m=48, seed=0):
    """ventral veil fin: a fan of soft rays that trails behind (pictures: two pairs under the tail)"""
    a = np.linspace(0, 1, n)
    t = np.linspace(0, 1, m)
    A_, T = np.meshgrid(a, t, indexing="ij")
    rays = 0.5 + 0.5 * np.cos(2 * np.pi * 6 * A_)
    base = surf(s0 + a * wd, np.full(n, ph), -0.02)
    out = nrm(np.array([np.sin(ph), 0, np.cos(ph)]))
    l = (
        ln
        * (0.45 + 0.55 * np.sin(np.pi * np.clip(a * 0.85 + 0.12, 0, 1)))
        * (0.62 + 0.38 * (0.5 + 0.5 * np.cos(2 * np.pi * 6 * a)) ** 1.5)
    )
    ang = lerp(0.95, 0.18, a)[:, None] * (1 - 0.55 * T)
    d = np.stack([np.cos(ang) * 0 + 0, np.cos(ang), 0 * ang], -1) + np.sin(ang)[..., None] * out
    P = base[:, None] + np.cumsum(nrm(d), 1) * (l[:, None] / m)[..., None]
    nn = nrm(np.cross(out, [0, 1, 0]))
    w = 0.045 * np.sin(2 * np.pi * 3 * A_ + 2 * T + seed) * T
    th = 0.003 + 0.009 * rays**4 * (1 - 0.8 * T) + 0.02 * (1 - T) ** 5
    from head import solid

    v, f = solid(P + nn * (w + th)[..., None], P + nn * (w - th)[..., None])
    v[:, 0] *= side
    return (v, f if side > 0 else f[:, ::-1], np.tile((s0 + A_ * wd).ravel(), 2), np.tile(T.ravel(), 2))


def lock(C, r, up, seed, m=14, flat=0.55):
    """one thick lock of hair: a flat, tapering tube along a curve"""
    n = len(C)
    t = np.linspace(0, 1, n)
    prof = (
        lambda u, a: 1
        + 0.16 * np.sin(5 * a + 2.5 * u * 6.28 * 0.35 + seed)
        + 0.10 * np.sin(9 * a - 3 * u * 6.28 * 0.3 + 2 * seed)
    )
    rr = r * np.clip(np.minimum(1, (t + 0.10) / 0.30) ** 0.6 * np.clip(1 - t**1.7, 0, 1) ** 0.85, 0.004, None)
    return tube(C, rr, up, m, flat, prof)
