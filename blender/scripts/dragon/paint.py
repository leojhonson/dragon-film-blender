"""Colour: pearl white, a little red, orange and neon purple strands, amber eyes. All colours are linear RGB."""

import paths
import numpy as np
import body as B
from shapes import *


def C(h):
    c = np.array([int(h[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


WHITE, COOL, INK = C("#f1f1f3"), C("#aab4c8"), C("#5d6880")
RED, DEEP, ROSE = C("#a5060f"), C("#3c0206"), C("#d0484c")
ORANGE, GOLD, EMBER = C("#ff6200"), C("#ffb03a"), C("#8c1c00")
PURPLE, HOT, NIGHT = C("#9410ff"), C("#d95cff"), C("#2a0560")
IVORY = C("#e9dfcb")
SOOT = C("#241d22")


def mx(a, b, t):
    t = np.asarray(t)[..., None]
    return a + (b - a) * t


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def vein(P, f, seed, w=0.10):
    return sstep(w, 0, np.abs(noise(P, f, seed) + 0.35 * noise(P, f * 2.3, seed + 1)))


G0 = B.SIG(-0.05) - 0.05
G1 = float(B.SIG(B.L))
GV = lambda g: (g - G0) / (G1 - G0)
# ---------- body: painted straight from the same scale formula that made the shape


def bodycol(g, ph):
    s = B.SINV(g)
    H, t, U, V, J, K, ins = B.scales(g, ph, info=True)
    x, z = B.xz(s, ph)
    P = np.stack([x, s, z], -1)
    pw = np.abs(ph)
    n1 = fbm(P * np.array([1, 0.55, 1]), 1.7, 3, 5)
    n2 = fbm(P, 6.0, 3, 9)
    n3 = noise(P, 26.0, 2)
    c = mx(COOL, WHITE, sstep(-0.05, 0.62, H + 0.10 * n2))
    c = c * (1 + 0.055 * J + 0.05 * n2 + 0.03 * n3)[..., None]
    c = mx(c, INK, 0.20 * vein(P, 5.0, 31, 0.05) * sstep(-0.3, 0.4, n1))
    c = c * (1 - 0.10 * np.abs(np.sin(V * 15 + 3 * K + 2 * n2)) ** 6 * sstep(0.1, 0.7, U))[..., None]
    c = mx(c, INK, 0.34 * sstep(0.09, 0.0, ins) * sstep(0.2, 0.5, U))  # thin dark line round each scale
    rf = pw + 0.26 * n1 + 0.09 * n2 + 0.05 * K
    r = sstep(1.78, 2.34, rf + 0.16 * n2)
    frost = sstep(0.42, 0.92, U + 0.22 * n2)
    c = mx(c, mx(RED, DEEP, sstep(0.5, -0.1, H)), r * (1 - 0.82 * frost))
    fing = np.abs(noise(np.stack([V * 3.1 + K * 7, J * 9, U * 1.2], -1), 1.0, 61))
    pick = sstep(1.05, 1.75, J + 0.8 * n1 + 0.75 * sstep(1.1, 2.1, pw))
    claw = sstep(
        0.02,
        0.12,
        (0.02 + 0.95 * fing * sstep(1.15, 0.3, np.abs(V))) * (0.55 + 0.45 * np.abs(K).clip(0, 1))
        + 0.05 * n2
        - ins,
    ) * sstep(0.30, 0.55, U)
    c = mx(c, mx(DEEP, RED, sstep(0.3, 0.8, U)), 0.90 * pick * claw)  # small red flame marks
    bow = 0.10 * ((pw - np.pi) / 0.9) ** 2
    tb = (g + bow) / B.BR
    u = tb - np.floor(tb)
    b = B.belly(g, ph) - 0.10
    m = sstep(-0.03, 0.03, b - H)
    st = noise(np.stack([pw * 2.2 * np.sign(ph), g * 17.0, g * 0], -1), 1.0, 71) + 0.6 * noise(
        np.stack([pw * 5 * np.sign(ph), g * 42.0, g * 0], -1), 1.0, 72
    )
    rb = sstep(2.36, 2.66, rf + 0.10 * np.sin(np.floor(tb) * 2.4) + 0.30 * st)
    w = mx(COOL, WHITE, sstep(0.0, 0.55, u)) * (1 + 0.05 * n2)[..., None]
    w = mx(w, ROSE, 0.45 * sstep(0.25, 0.0, u))
    rd = mx(DEEP, RED, sstep(0.0, 0.6, u))
    rd = mx(rd, ROSE, 0.55 * sstep(0.72, 0.96, u + 0.10 * n2)) * (1 + 0.10 * n2)[..., None]
    w = mx(w, rd, rb)
    c = c + (w - c) * m[..., None]
    tail = sstep(0.80, 0.99, s / B.L)
    c = mx(c, RED, 0.45 * tail * sstep(-0.1, 0.5, n1 + 0.3 * n2))
    rough = 0.40 + 0.10 * n2 + 0.12 * (1 - sstep(0, 0.5, np.maximum(H, b))) - 0.06 * r
    h = (
        np.maximum(H, b)
        + 0.10 * fbm(P, 9.0, 3)
        + 0.012 * n3
        - 0.018 * np.abs(np.sin(V * 15 + 3 * K + 2 * n2)) ** 6 * sstep(0.1, 0.7, U)
    )
    return np.clip(c, 0, 1), np.clip(rough, 0.18, 0.8), h * B.R(s) * B.AMP, s


def _row(a):
    W, Hh, j0, j1 = a
    ph = -np.pi + 2 * np.pi * (np.arange(W) + 0.5) / W
    g = G0 + (G1 - G0) * (np.arange(j0, j1) + 0.5) / Hh
    g, p = np.meshgrid(np.minimum(g, G1 - 1e-3), ph, indexing="ij")
    c, r, h, s = bodycol(g, p)
    return (srgb(c) * 255 + 0.5).astype(np.uint8), (r * 255).astype(np.uint8), h.astype(np.float32), s[:, 0]


def bodytex(W, Hh, light=None, tag="film"):
    """writes the body colour (and for the light file a normal map holding the detail that its coarser mesh lacks)"""
    from multiprocessing import Pool
    from PIL import Image

    n = 128
    with Pool(4) as p:
        o = p.map(_row, [(W, Hh, a, min(a + n, Hh)) for a in range(0, Hh, n)], 1)
    c = np.concatenate([x[0] for x in o])
    r = np.concatenate([x[1] for x in o])
    h = np.concatenate([x[2] for x in o])
    s = np.concatenate([x[3] for x in o])
    O = paths.TEX
    Image.fromarray(c[::-1]).save(O + f"body_color_{tag}.jpg", quality=93, subsampling=0)
    z = np.zeros_like(r)
    Image.fromarray(np.stack([z + 255, r, z], -1)[::-1]).save(O + f"body_rough_{tag}.jpg", quality=88)
    if light:
        from scipy.ndimage import map_coordinates

        nph, dg = light
        g = np.arange(np.ceil(B.SIG(-0.05) / B.BR) * B.BR - dg * 3.5, B.SIG(B.L - 0.03), dg)
        gg = G0 + (G1 - G0) * (np.arange(Hh) + 0.5) / Hh
        iy = (g - G0) / (G1 - G0) * Hh - 0.5
        pad = np.concatenate([h[:, -8:], h, h[:, :8]], 1)
        ix = (np.arange(nph) + 0.5) / nph * W - 0.5 + 8
        lo = map_coordinates(pad, np.stack(np.meshgrid(iy, ix, indexing="ij")), order=1, mode="nearest")
        yy = (gg - g[0]) / dg
        xx = (np.arange(W) + 0.5) / W * nph - 0.5
        lp = np.concatenate([lo[:, -2:], lo, lo[:, :2]], 1)
        for a in range(0, Hh, 1024):
            h[a : a + 1024] -= map_coordinates(
                lp, np.stack(np.meshgrid(yy[a : a + 1024], xx + 2, indexing="ij")), order=1, mode="nearest"
            ).astype(np.float32)
        R = B.R(s)[:, None]
        dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * 2 * np.pi * R / W)
        ds = np.gradient(s)[:, None]
        dy = np.gradient(h, axis=0) / np.maximum(ds, 1e-5)
        k = np.stack([-dx, -dy, np.ones_like(dx)], -1).astype(np.float32)
        k /= np.linalg.norm(k, axis=-1, keepdims=True)
        Image.fromarray(((k * 0.5 + 0.5) * 255 + 0.5).astype(np.uint8)[::-1]).save(
            O + f"body_normal_{tag}.jpg", quality=90, subsampling=0
        )


# ---------- head (head-local coordinates)


def headcol(v, d, H):
    f = v[:, 1]
    z = v[:, 2]
    ax = np.abs(v[:, 0])
    av = np.c_[ax, f, z]
    lip = H.LIP(np.clip(f, -1, 1.1))
    n1 = fbm(v, 3.2, 3, 4)
    n2 = fbm(v, 11.0, 3, 8)
    n3 = noise(v, 42.0, 3)
    q = np.percentile(d, [8, 85])
    cv = sstep(q[0], q[1], d + 0.0010 * n3)
    c = mx(COOL, WHITE, 0.25 + 0.75 * cv) * (1 + 0.05 * n2 + 0.03 * n3)[:, None]
    c = mx(c, INK, 0.30 * vein(v, 7.0, 51, 0.05) * sstep(-0.2, 0.5, n1))
    red = np.zeros(len(v))
    ad = lambda a: np.maximum(red, a)
    e = av - H.EYE
    de = np.linalg.norm(
        e * np.where((e[:, 2] > 0)[:, None], np.array([1, 0.80, 0.80]), np.array([1, 0.80, 1.15])), axis=1
    )
    red = ad(0.95 * sstep(0.126, 0.088, de + 0.034 * n1 + 0.016 * n2))  # round the eye
    ou = nrm(np.array([0.86, 0.36, 0.30]))
    fw = nrm(np.array([-0.36, 0.93, -0.12]))
    fw = nrm(fw - (fw @ ou) * ou)
    up = np.cross(ou, fw)
    up = up if up[2] > 0 else -up
    red = ad(
        0.97
        * sstep(0.158, 0.128, np.linalg.norm(e, axis=1) + 0.010 * n2 + 0.012 * n1)
        * sstep(-0.02, 0.03, e @ up)
        * sstep(0.125, 0.080, np.abs(e @ fw))
    )  # the upper lid, so a blink closes in red
    for tr, w0, st in (
        (np.array([0.300, 0.02, 0.190]), 0.050, 0.95),
        (np.array([0.285, 0.09, 0.080]), 0.034, 0.80),
        (np.array([0.110, 0.66, 0.240]), 0.030, 0.75),
    ):  # three brushed streaks that leave the eye
        tr = tr - H.EYE
        t = np.clip((e @ tr) / (tr @ tr), 0, 1)
        red = ad(
            st
            * sstep(
                w0,
                w0 * 0.25,
                np.linalg.norm(e - t[:, None] * tr, axis=1) * (1 + 1.4 * t) + 0.026 * n1 + 0.012 * n2,
            )
        )
    red = ad(
        0.80 * sstep(0.070, 0.030, np.linalg.norm(av - np.array([0.150, 0.93, 0.150]), axis=1) + 0.012 * n2)
    )  # nostrils
    red = ad(0.80 * sstep(0.022, 0.006, np.abs(z - lip) + 0.010 * n2) * sstep(0.0, 0.08, f))  # lip line
    sp = np.exp(-((ax / 0.085) ** 2)) * sstep(0.35, 0.55, f) * sstep(0.99, 0.80, f) * (z > 0.1)
    red = ad(
        0.80 * sp * sstep(0.10, 0.42, noise(v, 16.0, 12) + 0.6 * noise(v, 33.0, 13))
    )  # speckles along the nose
    red = ad(0.75 * sstep(-0.35, -0.75, f + 0.25 * n1) * (z < 0.25))
    red = ad(0.65 * sstep(-0.09, -0.17, z + 0.03 * n1) * sstep(0.75, 0.15, f + 0.2 * n1))  # throat
    ds = noise(v, 24.0, 17)
    red = ad(0.65 * sstep(0.62, 0.75, ds + 0.25 * n1) * sstep(0.55, 0.0, f) * (z > 0))
    red = np.where(red > 0.02, sstep(0.30, 0.62, red + 0.34 * (0.55 - cv) + 0.16 * n2 + 0.10 * n3), 0)
    c = mx(c, mx(RED, DEEP, 0.80 * (1 - cv)), 0.94 * np.clip(red, 0, 1))
    lid = np.linalg.norm(e, axis=1)
    c = mx(c, DEEP * 0.30, 0.95 * sstep(0.108, 0.092, lid + 0.004 * n2))
    w = np.vectorize(lambda a: hside(H, a))(np.linspace(0, 1.03, 80))
    si = np.interp(f, np.linspace(0, 1.03, 80), w)
    ins = (
        sstep(0.012, 0.034, si - ax)
        * sstep(0.085, 0.070, np.abs(z - lip))
        * sstep(0.02, 0.05, f)
        * sstep(1.02, 0.985, f)
    )
    c = mx(c, mx(C("#7a1420"), DEEP, sstep(0.6, 0.1, f)), ins)
    wet = np.maximum(ins, sstep(0.112, 0.090, lid))
    return np.clip(c, 0, 1), wet


def hside(H, ff):
    z = H.LIP(ff)
    t, b, w = H.TOP(ff), H.BOT(ff), H.WID(ff)
    q = (z - (t + b) / 2) / ((t - b) / 2)
    m = sstep(0.05, 0.45, ff)
    n = 2.25 + 0.35 * m
    ww = w * (1 - (0.12 + 0.34 * m) * max(q, 0) ** 1.3 - (0.10 + 0.22 * m) * max(-q, 0) ** 1.5)
    return ww * max(1 - abs(q) ** n, 0) ** (1 / n)


def legcol(v, d, bd, J):
    n1 = fbm(v, 2.6, 3, 4)
    n2 = fbm(v, 9.0, 3, 8)
    n3 = noise(v, 38.0, 3)
    q = np.percentile(d, [8, 85])
    cv = sstep(q[0], q[1], d + 0.0012 * n3)
    dk = np.linalg.norm(v - J["kn"], axis=1)
    c = mx(COOL, WHITE, 0.2 + 0.8 * cv) * (1 + 0.05 * n2 + 0.03 * n3)[:, None]
    c = mx(c, INK, 0.28 * vein(v, 6.0, 51, 0.05))
    low = sstep(0.75, 0.15, dk)
    c = mx(c, ROSE, 0.30 * low * (1 - cv))
    el = np.linalg.norm(v - J["el"], axis=1)
    wr = np.linalg.norm(v - J["wr"], axis=1)
    sh = np.linalg.norm(v - J["sh"], axis=1)
    k = np.maximum.reduce(
        [
            0.62 * sstep(0.30, 0.02, el + 0.12 * n1),
            0.50 * sstep(0.20, 0.02, wr + 0.10 * n1),
            0.50 * sstep(0.40, 0.05, sh + 0.16 * n1),
        ]
    )
    c = mx(
        c,
        mx(RED, DEEP, 0.8 * (1 - cv)),
        0.9 * np.where(k > 0.02, sstep(0.30, 0.80, k + 0.62 * (0.45 - cv) + 0.20 * n2), 0),
    )
    c = mx(c, RED, 0.55 * sstep(0.30, 0.60, dk + 0.1 * n1) * 0 + 0.50 * low * sstep(0.35, 0.0, cv))
    return np.clip(c, 0, 1)


def partcol(p, i, v, H, t=None):
    m, b = p["mat"], p["bone"]
    n1 = fbm(v, 5.0, 3, i % 7)
    n2 = fbm(v, 19.0, 3, 3 + i % 5)
    n3 = noise(v, 60.0, 5)
    q = len(v)
    if m == "Tooth":
        c = (
            mx(
                C("#8f5d33"),
                IVORY,
                sstep(-0.05, 0.03, np.abs(v[:, 2] - H.LIP(np.clip(v[:, 1], -1, 1.1))) - 0.030),
            )
            if b != "x"
            else 0
        )
        c = mx(np.tile(IVORY, (q, 1)), c, 0.5) * (1 + 0.06 * n2)[:, None]
    elif m == "Horn":
        u = sstep(0.25, -0.95, v[:, 1])
        c = mx(C("#d9cfc0"), C("#4b3a42"), sstep(0.05, 1.0, u + 0.22 * n1))
        c = c * (1 + 0.30 * n2)[:, None]
        c = mx(c, DEEP, 0.55 * sstep(0.30, 0.02, u + 0.15 * n1))
    elif m == "Tongue":
        c = mx(C("#a01628"), C("#e2606c"), sstep(0.2, 0.9, v[:, 1])) * (1 + 0.10 * n2)[:, None]
    elif m == "Pearl":
        k = v[:, 2] - H.PEARL[2]
        c = mx(
            mx(C("#fff4ea"), C("#d9b3ff"), sstep(0.0, 0.35, n1 + k * 6)),
            C("#ffc48a"),
            0.7 * sstep(0.05, 0.4, -n1),
        )
    elif m == "Whisker":
        c = (
            mx(mx(WHITE, ORANGE, sstep(0.25, 0.75, t)), GOLD, sstep(0.8, 1, t))
            if b == "barbel"
            else mx(mx(WHITE, PURPLE, sstep(0.12, 0.55, t)), HOT, 0.6 * sstep(0.75, 1, t))
        )
    elif m == "Fin" and t is not None:
        c = mx(mx(ROSE, WHITE, sstep(0.0, 0.35, t + 0.12 * n1)), RED, 0.98 * sstep(0.42, 0.90, t + 0.22 * n1))
        c = c * (1 + 0.08 * n2)[:, None]
    elif m == "Fin":
        u = np.clip((-0.10 - v[:, 2]) / 0.30, 0, 1)
        c = (
            mx(mx(ROSE, WHITE, sstep(0.0, 0.3, u)), RED, 0.98 * sstep(0.35, 0.88, u + 0.25 * n1))
            * (1 + 0.08 * n2)[:, None]
        )
    else:  # plates, spikes, scrolls: white with red creeping in from the root and a red-brushed rim
        pc = v - v.mean(0)
        w_, V_ = np.linalg.eigh(pc.T @ pc)
        a = pc @ V_[:, 2]
        a = a * np.sign(V_[1, 2]) * -1
        u = (a - a.min()) / (np.ptp(a) + 1e-9)
        e = pc @ V_[:, 1]
        e = np.abs(e) / (np.abs(e).max() + 1e-9)
        c = mx(COOL, WHITE, sstep(-0.5, 0.2, n2)) * (1 + 0.05 * n3)[:, None]
        c = mx(c, INK, 0.25 * vein(v, 12.0, 51, 0.06))
        big = np.ptp(a) > 0.2
        if big and b != "brow" and b != "nostril":
            c = mx(
                c,
                RED,
                0.97
                * sstep(
                    0.18, 0.50, sstep(0.40, 0.0, u) * 0.9 + 0.55 * e**3 * sstep(0.95, 0.4, u) + 0.45 * n1
                ),
            )
            c = mx(c, DEEP, 0.5 * sstep(0.18, 0.0, u))
        elif b in ("brow", "nostril") and big:
            c = mx(c, RED, 0.95 * sstep(0.20, 0.48, n1 + 0.35 * (b == "brow")))
        else:
            c = mx(c, RED, 0.95 * sstep(0.15, 0.55, u * 0.8 + 0.5 * n1))
    return np.clip(np.broadcast_to(c, (q, 3)), 0, 1)


# ---------- hair: 0 white, 1 orange, 2 neon purple


def haircol(typ, t, rn, root=0.30):
    c = np.zeros((len(t), 3))
    w = mx(mx(DEEP, RED, sstep(0, 0.10, t)), WHITE * 0.93, sstep(root * 0.35, root * 1.35, t + 0.05 * rn))
    w = mx(w, COOL, 0.35 * np.clip(rn, 0, 1) * sstep(0.3, 1, t))
    o = mx(mx(EMBER, ORANGE, sstep(0.0, 0.35, t)), GOLD, 0.75 * sstep(0.62, 1.0, t + 0.06 * rn))
    p = mx(mx(NIGHT, PURPLE, sstep(0.0, 0.34, t)), HOT, 0.60 * sstep(0.60, 1.0, t + 0.06 * rn))
    c = np.where((typ == 1)[:, None], o, np.where((typ == 2)[:, None], p, w))
    return np.clip(c * np.clip(1 + 0.16 * rn, 0.55, 1.4)[:, None], 0, 1)


# ---------- eye maps: looking straight at the iris; radius 1 = edge of the ball


def eyetex(n=1024):
    from PIL import Image

    y, x = np.meshgrid((np.arange(n) + 0.5) / n * 2 - 1, (np.arange(n) + 0.5) / n * 2 - 1, indexing="ij")
    r = np.hypot(x, y)
    a = np.arctan2(y, x)
    IR = 0.66
    Q = lambda f, s, k=1.0: noise(np.stack([np.cos(a) * f, np.sin(a) * f, r * k], -1), 1.0, s)
    q = r / IR
    fib = 0.5 + 0.5 * (0.55 * Q(22.0, 1, 3.0) + 0.35 * Q(47.0, 2, 5.0) + 0.25 * Q(90.0, 3, 7.0))
    wob = 0.05 * Q(6.0, 4, 2.0) + 0.03 * Q(15.0, 5, 2.0)
    # slit pupil: pointed ellipse
    pu = np.abs(x) / (0.125 * np.clip(1 - (np.abs(y) / 0.50) ** 1.7, 1e-3, 1))
    pup = sstep(1.22, 0.86, pu + 0.35 * wob) * sstep(0.52, 0.47, np.abs(y))
    c = mx(C("#ffd23f"), C("#ff8a08"), sstep(0.22, 0.62, q + wob))
    c = mx(c, C("#d23400"), sstep(0.60, 0.92, q + wob))
    c = c * (0.42 + 0.95 * fib**1.4)[..., None]
    glow = sstep(1.9, 1.0, pu)
    c = mx(c, C("#fff2a0"), 0.65 * glow * (1 - pup) * fib)
    c = mx(
        c, C("#8b14ff"), 0.55 * np.exp(-(((q - 0.93) / 0.055) ** 2)) * fib
    )  # a thin purple ring at the edge of the iris
    cr = sstep(0.42, 0.72, Q(9.0, 8, 6.0) + 0.4 * Q(20.0, 9, 9.0)) * sstep(0.3, 0.5, q)
    c = c * (1 - 0.55 * cr)[..., None]
    c = mx(c, C("#160206"), sstep(0.93, 1.03, q))
    sc = mx(C("#5a1016"), C("#120204"), sstep(1.0, 1.45, q))
    ve = sstep(0.12, 0, np.abs(noise(np.stack([x * 7, y * 7, x * 0], -1), 1.0, 6)))
    sc = mx(sc, C("#a81a1a"), 0.5 * ve * sstep(1.5, 1.1, q))
    c = mx(c, sc, sstep(1.0, 1.06, q))
    c = mx(c, C("#020102"), pup)
    em = c * (sstep(1.0, 0.80, q) * (1 - pup) * (0.35 + 0.65 * glow))[..., None]
    h = 0.10 * fib * sstep(1, 0.9, q) - 0.55 * (1 - sstep(0.0, 1.0, q)) * 0
    dish = np.where(q < 1, -0.20 * (1 - q**2), 0)
    h = h * 0.35 * (1 - pup) + dish - 0.06 * pup
    gx = np.gradient(h, axis=1) * n / 2
    gy = np.gradient(h, axis=0) * n / 2
    k = np.stack([-gx, -gy, np.ones_like(gx)], -1)
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    O = paths.TEX + "eye_"
    for nm, im in (("color", srgb(c)), ("glow", srgb(em)), ("normal", k * 0.5 + 0.5)):
        Image.fromarray((np.clip(im, 0, 1)[::-1] * 255 + 0.5).astype(np.uint8)).save(O + nm + ".png")
