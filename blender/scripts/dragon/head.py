"""Head sculpt in head-local units: x side, f forward (0 = mouth corner, 1 = nose tip), u up (0 = lip line)."""

import numpy as np
from shapes import *

U = 1.02
F0 = 0.55
Z0 = 0.05


def world(p):
    p = np.asarray(p)
    return np.stack([p[..., 0] * U, -(p[..., 1] + F0) * U, (p[..., 2] - Z0) * U], -1)


# the outline of the head, read from the side and from above, at 16 places from the neck (-1) to the nose (1.035).
# top: height of the skull. bot: the lower jaw. wid: half the width. Change these and you get another animal.
kf = np.array(
    [-1.0, -0.75, -0.5, -0.3, -0.12, 0.02, 0.15, 0.30, 0.42, 0.52, 0.65, 0.78, 0.88, 0.95, 1.0, 1.035]
)
top = np.array(
    [0.455, 0.455, 0.46, 0.47, 0.485, 0.49, 0.475, 0.42, 0.355, 0.30, 0.255, 0.232, 0.225, 0.205, 0.15, 0.06]
)
bot = np.array(
    [
        -0.36,
        -0.36,
        -0.35,
        -0.31,
        -0.25,
        -0.20,
        -0.17,
        -0.145,
        -0.13,
        -0.12,
        -0.112,
        -0.108,
        -0.105,
        -0.10,
        -0.075,
        -0.02,
    ]
)
wid = np.array(
    [0.40, 0.40, 0.385, 0.365, 0.35, 0.34, 0.325, 0.285, 0.245, 0.215, 0.185, 0.172, 0.17, 0.155, 0.118, 0.05]
)
lipk = np.array(
    [
        [-1, 0.02],
        [0, 0.015],
        [0.12, -0.012],
        [0.3, 0.0],
        [0.5, 0.022],
        [0.7, 0.038],
        [0.85, 0.028],
        [0.95, -0.002],
        [1.1, -0.03],
    ]
)
from scipy.interpolate import PchipInterpolator as PI

TOP, BOT, WID, LIP = PI(kf, top), PI(kf, bot), PI(kf, wid), PI(*lipk.T)


def e3(f):  # clamp helper
    return np.clip(f, kf[0], kf[-1])


# the middle of the eyeball and its size
EYE = np.array([0.212, 0.425, 0.262])
ER = 0.076


def curl(c, r0, r1, turns, a0, ax, n=14):
    """points of a shrinking spiral around c, in the plane given by ax=(forward-ish, up-ish) axes"""
    t = np.linspace(0, 1, n)
    a = a0 - t * turns * 2 * np.pi
    r = r0 + (r1 - r0) * t**0.8
    return [
        tuple(
            np.array(c)
            + np.array(ax[0]) * ri * np.cos(x)
            + np.array(ax[1]) * ri * np.sin(x)
            + np.cross(ax[0], ax[1]) * 0.012 * ti * s_
        )
        for ti, x, ri, s_ in zip(t, a, r, np.ones(n))
    ]


# where the spiral of the brow, the spiral of the nostril and the pearl sit
BC = (0.375, 0.150, 0.372)
BA = (nrm(np.array([-0.18, -1.0, 0.05])), nrm(np.array([-0.30, 0.05, 1.0])))
NC_ = (0.140, 0.735, 0.182)
NA = (nrm(np.array([0.15, -1.0, 0.10])), nrm(np.array([-0.55, 0.10, 1.0])))
PEARL = np.array([0, 0.400, 0.462])
PN = nrm(np.array([0, 0.50, 0.87]))


def build(h=0.0062):
    """the head as one melted shape: skull first, then cheekbones, brow, bridge, nostrils, lips, eyelids and chin, and last the cut for the mouth"""
    B = Box((0 - 3 * h, -0.98, -0.42), (0.52, 1.10, 0.62), h)
    # 1. the skull: a rounded block whose height and width follow the outline above
    X, F, Z = np.meshgrid(*B.ax, indexing="ij", sparse=True)
    f = e3(F)
    t, b, w = [g(f).astype(np.float32) for g in (TOP, BOT, WID)]
    zc = (t + b) / 2
    hh = (t - b) / 2 + 1e-4
    q = (Z - zc) / hh
    muz = sstep(0.05, 0.45, f)
    ww = w * (
        1 - (0.12 + 0.34 * muz) * np.clip(q, 0, 1) ** 1.3 - (0.10 + 0.22 * muz) * np.clip(-q, 0, 1) ** 1.5
    )
    n = 2.25 + 0.35 * muz
    r = ((np.abs(X) / ww) ** n + np.abs(q) ** n + 1e-9) ** (1 / n)
    d = (r - 1) * np.minimum(w, hh) * 0.86
    d = np.maximum(d, F - 1.037) * 1.0
    B.d[:] = np.minimum(d, 0.3)
    k = 0.05
    # 2. bones and muscle, melted on top
    B.chain(
        [
            (0.155, 0.66, 0.12),
            (0.215, 0.40, 0.135),
            (0.290, 0.14, 0.165),
            (0.330, -0.15, 0.18),
            (0.33, -0.45, 0.17),
        ],
        [0.03, 0.050, 0.070, 0.08, 0.06],
        0.07,
    )  # cheekbone
    B.ell((0.265, -0.02, 0.02), (0.115, 0.20, 0.16), 0.07)  # jaw muscle
    B.chain(
        [
            (0.10, 0.68, 0.225),
            (0.150, 0.55, 0.290),
            (0.212, 0.44, 0.345),
            (0.250, 0.30, 0.385),
            (0.250, 0.12, 0.420),
            (0.20, -0.12, 0.44),
        ],
        [0.022, 0.036, 0.055, 0.064, 0.066, 0.055],
        0.085,
    )  # brow
    B.chain(
        [
            (0.0, 0.86, 0.205),
            (0.012, 0.6, 0.255),
            (0.018, 0.4, 0.345),
            (0.02, 0.2, 0.440),
            (0.02, -0.05, 0.475),
        ],
        [0.035, 0.045, 0.065, 0.07, 0.06],
        0.07,
    )  # bridge
    B.chain([(0.14, 0.72, 0.10), (0.155, 0.86, 0.105), (0.12, 0.965, 0.10)], [0.028, 0.045, 0.045], 0.04)
    B.ell((0.090, 0.895, 0.150), (0.060, 0.120, 0.060), 0.06)  # nostril wing
    B.chain(
        [(0.105, 0.80, 0.200), (0.140, 0.875, 0.200), (0.152, 0.940, 0.165), (0.130, 0.985, 0.115)],
        [0.008, 0.014, 0.015, 0.010],
        0.022,
    )  # nostril rim
    B.chain(
        [(0.162, 0.862, 0.178), (0.166, 0.905, 0.160), (0.160, 0.945, 0.128), (0.135, 0.975, 0.100)],
        [0.012, 0.026, 0.024, 0.010],
        0.012,
        True,
    )  # nostril slit
    B.cap((0.150, 0.915, 0.150), (0.06, 0.87, 0.15), 0.024, 0.012, 0.008, True)
    # 3. lips
    fl = np.linspace(0.02, 0.99, 15)

    def side(ff, z):
        t, b, w = TOP(ff), BOT(ff), WID(ff)
        q = (z - (t + b) / 2) / ((t - b) / 2)
        m = sstep(0.05, 0.45, ff)
        n = 2.25 + 0.35 * m
        ww = w * (1 - (0.12 + 0.34 * m) * max(q, 0) ** 1.3 - (0.10 + 0.22 * m) * max(-q, 0) ** 1.5)
        return ww * max(1 - abs(q) ** n, 0) ** (1 / n)

    for s, rr in ((0.026, 0.020), (-0.026, 0.017)):
        P = [(side(a, LIP(a) + s) - 0.006, a, LIP(a) + s) for a in fl]
        B.chain(P, [rr * 0.6, rr, rr, rr, rr * 0.9], 0.016, n=2)
    # 4. eye socket and lids
    out = nrm(np.array([0.86, 0.36, 0.30]))
    fw = nrm(np.array([-0.36, 0.93, -0.12]))
    fw = nrm(fw - (fw @ out) * out)
    up = np.cross(out, fw)
    up = up if up[2] > 0 else -up
    B.ell(EYE - out * 0.006, (ER + 0.025,) * 3, 0.045)  # lid shell hugging the ball
    px, py, pz = X - EYE[0], F - EYE[1], Z - EYE[2]
    a_ = px * fw[0] + py * fw[1] + pz * fw[2]
    b_ = px * up[0] + py * up[1] + pz * up[2]
    c_ = px * out[0] + py * out[1] + pz * out[2]
    a2 = a_ - 0.004
    tt = np.clip(1 - (a2 / 0.075) ** 2, 0, 1)
    hi = 0.045 * tt**0.75 + 0.012 * a2 / 0.08 * 0
    lo = -0.033 * tt**0.9
    alm = np.maximum(
        np.maximum(b_ - hi + 0.10 * a2, lo - b_ - 0.10 * a2 + 0), np.maximum(np.abs(a2) - 0.074, -0.004 - c_)
    )  # almond opening, front corner lower
    kk = 0.012
    h_ = np.clip(0.5 + 0.5 * (B.d + alm) / kk, 0, 1)
    B.d[:] = (-alm) + (B.d + alm) * h_ + kk * h_ * (1 - h_)
    al = (
        lambda a, ry, rx, o: EYE
        + fw * (rx * np.cos(a) - 0.004)
        + up * (ry * np.sin(a) - 0.10 * rx * np.cos(a))
        + out * (o)
    )
    B.chain(
        [al(a, 0.078, 0.112, 0.050 - 0.018 * abs(np.cos(a))) for a in np.linspace(0.25, np.pi - 0.1, 7)],
        [0.004, 0.009, 0.010, 0.004],
        0.010,
        True,
        n=3,
    )  # upper lid fold
    # cloud curls: a brow ridge that ends in a spiral, and a small one behind each nostril
    a = np.linspace(0, 2 * np.pi, 17)
    pn = PN
    pu = nrm(np.cross(pn, [1, 0, 0]))
    B.chain(
        [
            PEARL - pn * 0.012 + np.array([1, 0, 0]) * 0.070 * np.cos(t) + pu * 0.086 * np.sin(t) - pn * 0.022
            for t in a
        ],
        [0.024] * 17,
        0.018,
        n=2,
    )
    B.ell(PEARL - pn * 0.075, (0.085, 0.095, 0.065), 0.05)
    ox = nrm(np.cross(BA[0], BA[1]))
    ox = ox if ox[0] > 0 else -ox
    B.ell(
        np.array(BC) - ox * 0.045,
        (0.045, 0.125, 0.118),
        0.045,
        R=np.stack([ox, np.array(BA[0]), np.array(BA[1])]),
    )
    B.ell((0.300, 0.12, 0.075), (0.075, 0.17, 0.095), 0.06)
    # 5. chin
    B.ell((0, 0.90, -0.085), (0.10, 0.085, 0.055), 0.04)
    B.chain(
        [(0.13, 0.78, -0.05), (0.18, 0.45, -0.075), (0.255, 0.15, -0.11), (0.31, -0.1, -0.13)],
        [0.02, 0.03, 0.045, 0.05],
        0.04,
    )
    # mouth: one thin cut at the lips, hollow inside; connected at the corner so it can be skinned
    Xs, Fs, Zs = X, F, Z
    L = LIP(np.clip(Fs, -1, 1.1))
    wl = np.vectorize(lambda a: side(a, LIP(a)) if 0 <= a <= 1.03 else 0.02)(B.ax[1])[None, :, None]
    inn = sstep(0.018, 0.075, wl - X)
    g = 0.0068 + 0.052 * inn * sstep(0.02, 0.2, Fs) * (1 - sstep(0.86, 0.97, Fs))
    cut = np.abs(Zs - L) - g
    cut = np.maximum(cut, 0.035 - Fs)
    kk = 0.007
    hhh = np.clip(0.5 + 0.5 * (B.d + cut) / kk, 0, 1)
    B.d[:] = np.maximum(B.d, -cut) + 0 * hhh
    B.d = np.concatenate([B.d[:3:-1], B.d[3:]], 0)
    B.lo[0] = -(B.n[0] - 4) * h
    v, fc = B.mesh()
    v, fc = compact(v, fc)
    v = relax(v, fc, 3)
    return v, fc


def detail(v, fc):
    """fine skin on the head: small scales at the back, folds on the snout, knobs on the bridge. Smooth round the eyes and lips"""
    n = vnormals(v, fc)
    f = v[:, 1]
    z = v[:, 2]
    x = v[:, 0]
    av = v * np.array([1, 1, 1])
    av[:, 0] = np.abs(x)
    de = np.linalg.norm(av - EYE, axis=1)
    lip = np.abs(z - LIP(np.clip(f, -1, 1.1)))
    inside = sstep(0.012, 0.05, np.array([0]) - 0)[0]
    keep = sstep(0.075, 0.13, de) * np.where(f > 0, sstep(0.018, 0.055, lip), 1)
    nos = np.linalg.norm((av - np.array([0.14, 0.93, 0.15])) / np.array([1, 1.1, 1]), axis=1)
    keep = keep * sstep(0.055, 0.09, nos)
    rad = 0.0145 + 0.022 * sstep(0.50, -0.3, f) + 0.006 * noise(v, 5.0)
    c, _ = cells(v, np.clip(rad, 0.012, 0.06), np.broadcast_to(np.array([0, -1.0, 0.05]), v.shape), 1)
    warp = v + 0.05 * np.stack([noise(v, 6.0, 3), noise(v, 6.0, 4), noise(v, 6.0, 5)], -1)
    ph = warp @ np.array([10.0, 70.0, 26.0]) + 5 * noise(v, 4.5, 9)
    wr = 1 - np.abs(np.sin(ph * 0.55))
    wr = wr**3  # skin folds
    m = sstep(0.35, 0.62, f)
    d = keep * (
        0.0062 * (c - 0.5) * (1 - 0.5 * m)
        - 0.0075 * wr * m * sstep(-0.09, 0.0, z)
        - 0.004 * wr * (1 - m)
        + 0.005 * fbm(v, 9.0, 4)
    )
    # nose ridge knobs
    rg = np.exp(-((x / 0.035) ** 2)) * sstep(0.0, 0.1, z) * sstep(0.12, 0.3, f) * sstep(0.93, 0.8, f)
    d += 0.013 * rg * (np.sin(f * 62) * 0.5 + 0.5)
    global LASTD
    LASTD = d
    return v + n * d[:, None]


# the long whiskers and the shorter chin whiskers, as points on a curve
WH1 = [
    (0.140, 0.765, 0.128),
    (0.215, 0.815, 0.135),
    (0.335, 0.850, 0.085),
    (0.470, 0.750, 0.035),
    (0.590, 0.530, -0.010),
    (0.680, 0.230, 0.010),
    (0.750, -0.110, 0.070),
    (0.830, -0.460, 0.110),
    (0.930, -0.800, 0.100),
    (1.060, -1.120, 0.170),
    (1.150, -1.420, 0.330),
]
WH2 = [
    (0.090, 0.760, -0.095),
    (0.135, 0.745, -0.165),
    (0.185, 0.660, -0.270),
    (0.225, 0.510, -0.370),
    (0.265, 0.310, -0.430),
    (0.320, 0.090, -0.440),
    (0.390, -0.120, -0.400),
]


def parts(q=1.0):
    """hard parts (left side + centre). returns list of dict(v,f,mat,bone,mir)"""
    out = []
    m = lambda a: max(6, int(a * q))

    def add(vf, mat, bone, mir=True):
        out.append(dict(v=vf[0], f=vf[1], mat=mat, bone=bone, mir=mir))

    bark = lambda sd: (
        lambda u, a: 1
        + 0.13 * np.sin(3 * a + 9 * u + sd)
        + 0.10 * np.sin(u * 46 + 2 * np.sin(2 * a + sd)) * (1 - u)
        + 0.07 * np.sin(5 * a - 14 * u)
    )

    def horn(P, r0, r1, sd, n=14):
        C = catmull(P, m(n))
        t = np.linspace(0, 1, len(C))
        C = (
            C
            + 0.010
            * np.stack(
                [
                    noise(np.c_[t * 7, t * 0 + sd, t * 0], 1),
                    t * 0,
                    noise(np.c_[t * 7, t * 0, t * 0 + sd], 1, 3),
                ],
                -1,
            )
            * t[:, None]
        )
        add(tube(C, (r0 * (1 - t) ** 0.75 + r1), (1, 0, 0), m(20), 1.0, bark(sd)), "Horn", "horn")

    horn(
        [
            (0.225, 0.24, 0.415),
            (0.280, 0.07, 0.515),
            (0.335, -0.12, 0.600),
            (0.375, -0.33, 0.680),
            (0.40, -0.54, 0.770),
            (0.425, -0.74, 0.840),
            (0.44, -0.94, 0.980),
        ],
        0.056,
        0.005,
        1,
    )
    horn(
        [
            (0.335, -0.14, 0.600),
            (0.425, -0.32, 0.605),
            (0.495, -0.50, 0.575),
            (0.535, -0.70, 0.585),
            (0.590, -0.90, 0.545),
            (0.615, -1.02, 0.575),
        ],
        0.040,
        0.004,
        2,
    )
    horn([(0.375, -0.38, 0.695), (0.34, -0.49, 0.79), (0.35, -0.60, 0.88)], 0.020, 0.003, 3, 10)
    # crest shield
    pl = lambda b, t, s, W, th, **k: plate(b, t, s, W, th, m(56), m(34), **k)
    sh = lambda a: np.minimum(1, (a + 0.35) / 0.6) ** 0.7 * np.clip(1 - a**2.0, 0, 1) ** 0.9
    add(
        pl(
            (0.10, 0.30, 0.435),
            (0.125, -0.20, 0.735),
            (-1, -0.12, -0.10),
            0.135,
            0.026,
            shape=sh,
            curl=-0.10,
            cup=0.20,
            ridge=0.7,
            seed=1,
        ),
        "Plate",
        "crest",
    )
    add(
        pl(
            (0.0, 0.24, 0.485),
            (0.0, -0.10, 0.690),
            (-1, 0, 0),
            0.085,
            0.024,
            shape=sh,
            curl=-0.08,
            cup=0.25,
            ridge=1.0,
            seed=2,
        ),
        "Plate",
        "crest",
        False,
    )
    # cheek frill
    fr = [
        ((0.275, 0.16, 0.20), (0.405, -0.17, 0.375), 0.090, "frill_1", 3),
        ((0.300, 0.06, 0.115), (0.490, -0.42, 0.330), 0.120, "frill_2", 4),
        ((0.312, -0.045, 0.025), (0.525, -0.60, 0.085), 0.128, "frill_3", 5),
        ((0.300, -0.020, -0.095), (0.470, -0.44, -0.150), 0.100, "frill_4", 6),
        ((0.245, 0.26, -0.095), (0.345, -0.06, -0.235), 0.062, "jaw", 7),
        ((0.205, 0.42, -0.090), (0.285, 0.14, -0.205), 0.047, "jaw", 8),
    ]
    for b, t, W, bn, sd in fr:
        add(
            pl(
                b,
                t,
                (-0.30, 0.0, 1) if sd < 6 else (-0.62, 0, 0.8),
                W,
                0.022,
                shape=lambda a: np.minimum(1, (a + 0.03) / 0.33) ** 0.65 * np.clip(1 - a**1.8, 0, 1) ** 0.95,
                curl=0.13,
                cup=0.22,
                ridge=0.9,
                ser=0.05,
                seed=sd,
            ),
            "Plate",
            bn,
        )

    # brow spikes, nose spikes, jaw serration
    def spike(b, d, L, r, bn, mir=True, mat="Plate", bend=0.0, flat=0.55, up=(0, 1, 0)):
        b = np.array(b, float)
        d = nrm(np.array(d, float))
        t = np.linspace(-0.25, 1, m(14))
        C = b + d * (t * L)[:, None] + np.array([0, -1, 0]) * (bend * L * np.clip(t, 0, 1) ** 2)[:, None]
        add(tube(C, r * np.clip(1 - np.clip(t, 0, 1), 0, 1) ** 0.8 + 0.0012, up, m(12), flat), mat, bn, mir)

    for b, d, L, r in [
        ((0.176, 0.555, 0.345), (0.45, 0.10, 1), 0.055, 0.020),
        ((0.232, 0.470, 0.405), (0.6, -0.1, 1), 0.075, 0.024),
        ((0.292, 0.365, 0.440), (0.75, -0.35, 1), 0.070, 0.024),
    ]:
        spike(b, d, L, r, "brow", bend=0.35)
    for f, L in zip(np.linspace(0.52, 0.84, 6), [0.070, 0.085, 0.074, 0.062, 0.050, 0.038]):
        spike(
            (0, f, TOP(f) + 0.022),
            (0, -0.55, 1),
            L,
            0.024 * L / 0.06 + 0.004,
            "head",
            False,
            flat=0.35,
            bend=0.3,
        )
    for i, f in enumerate(np.linspace(0.36, 0.80, 10)):
        spike(
            (0.150 - 0.09 * (f - 0.36), f, BOT(f) + 0.012),
            (0.35, -0.75, -1),
            0.055 + 0.02 * (i % 2),
            0.018,
            "jaw",
            flat=0.45,
            bend=0.35,
        )

    # teeth: two rows + fangs, hidden while the mouth is closed
    def side(ff, z):
        t, b, w = TOP(ff), BOT(ff), WID(ff)
        q = (z - (t + b) / 2) / ((t - b) / 2)
        mm = sstep(0.05, 0.45, ff)
        n = 2.25 + 0.35 * mm
        ww = w * (1 - (0.12 + 0.34 * mm) * max(q, 0) ** 1.3 - (0.10 + 0.22 * mm) * max(-q, 0) ** 1.5)
        return ww * max(1 - abs(q) ** n, 0) ** (1 / n)

    for i, f in enumerate(np.linspace(0.20, 0.93, 14)):
        s = side(f, LIP(f)) - 0.047
        L = 0.050 + 0.012 * (i % 2)
        L = 0.085 if i == 11 else L
        spike((s, f, LIP(f) + 0.036), (0, -0.12, -1), L, 0.0135, "head", mat="Tooth", flat=0.8)
    for i, f in enumerate(np.linspace(0.23, 0.90, 13)):
        s = side(f, LIP(f)) - 0.060
        L = 0.044 + 0.010 * (i % 2)
        L = 0.075 if i == 11 else L
        spike((s, f, LIP(f) - 0.050), (0, -0.10, 1), L, 0.0125, "jaw", mat="Tooth", flat=0.8)
    # tusks that show when the mouth is closed
    spike(
        (side(0.880, LIP(0.880) + 0.03) + 0.018, 0.880, LIP(0.880) + 0.036),
        (0.26, -0.12, -1),
        0.165,
        0.027,
        "head",
        mat="Tooth",
        flat=0.85,
        bend=0.30,
    )
    spike(
        (side(0.660, LIP(0.660) + 0.03) + 0.016, 0.660, LIP(0.660) + 0.034),
        (0.26, -0.10, -1),
        0.100,
        0.019,
        "head",
        mat="Tooth",
        flat=0.85,
        bend=0.30,
    )
    # cloud scrolls: a clean ridge over each eye that rolls into a spiral, and a small one behind each nostril
    rib = lambda u, a: 1 + 0.10 * np.sin(4 * a + 10 * u) + 0.07 * np.sin(u * 120) * (1 - u)

    def scroll(lead, c, r0, r1, turns, a0, ax, w0, w1, bn):
        C = catmull(lead + curl(c, r0, r1, turns, a0, ax, int(22)), m(9))
        t = np.linspace(0, 1, len(C))
        r = (
            lerp(w0, w1, t)
            * np.minimum(1, (t + 0.02) / 0.16) ** 0.7
            * (1 + 0.55 * np.exp(-(((t - 1) / 0.03) ** 2)))
        )
        add(tube(C, r, (1, 0, 0), m(18), 1.0, rib), "Plate", bn)

    scroll(
        [(0.120, 0.660, 0.265), (0.195, 0.560, 0.352), (0.285, 0.440, 0.432), (0.355, 0.300, 0.492)],
        BC,
        0.126,
        0.016,
        1.85,
        1.95,
        BA,
        0.034,
        0.017,
        "brow",
    )
    scroll(
        [(0.045, 0.540, 0.318), (0.090, 0.640, 0.290)],
        NC_,
        0.062,
        0.010,
        1.7,
        2.0,
        NA,
        0.0165,
        0.0095,
        "nostril",
    )
    # brow pearl
    a = np.linspace(0, np.pi, m(28))
    p = np.linspace(0, 2 * np.pi, m(40), endpoint=False)
    A, Pp = np.meshgrid(a, p, indexing="ij")
    pu = nrm(np.cross(PN, [1, 0, 0]))
    v = (
        PEARL
        - PN * 0.022
        + (np.sin(A) * np.cos(Pp) * 0.056)[..., None] * np.array([1, 0, 0])
        + (np.sin(A) * np.sin(Pp) * 0.070)[..., None] * pu
        + (np.cos(A) * 0.056)[..., None] * PN
    ).reshape(-1, 3)
    na, nb = A.shape
    i, j = np.meshgrid(np.arange(na - 1), np.arange(nb), indexing="ij")
    i, j = i.ravel(), j.ravel()
    k_ = (j + 1) % nb
    add(
        (v, np.stack([i * nb + j, (i + 1) * nb + j, (i + 1) * nb + k_, i * nb + k_], 1)[:, ::1]),
        "Pearl",
        "head",
        False,
    )
    # long whiskers and chin barbels
    for P, bn, r0, sd in ((WH1, "whisker", 0.024, 5), (WH2, "barbel", 0.015, 6)):
        C = catmull(P, m(14))
        t = np.linspace(0, 1, len(C))
        add(
            tube(
                C,
                r0 * (1 - t) ** 0.65 * (1 + 0.5 * np.exp(-((t / 0.03) ** 2))) + 0.0028,
                (0, 0, 1),
                m(12),
                0.8,
                lambda u, a, sd=sd: 1 + 0.07 * np.sin(u * 150) * (1 - u) + 0.05 * np.sin(3 * a + 8 * u + sd),
            ),
            "Whisker",
            bn,
        )
        out[-1]["t"] = np.append(np.repeat(t, m(12)), [0, 1])
    # fan ears: seven rays with skin between them
    nr, nl = m(100), m(48)
    a = np.linspace(0, 1, nr)
    l = np.linspace(0, 1, nl)
    A, Lm = np.meshgrid(a, l, indexing="ij")
    rays = 0.5 + 0.5 * np.cos(A * 2 * np.pi * 6)
    b0, b1 = np.array([0.300, 0.030, 0.385]), np.array([0.340, -0.200, 0.205])
    base = b0 + (b1 - b0) * a[:, None]
    d0, d1 = nrm(np.array([0.80, -0.40, 0.85])), nrm(np.array([1.0, -0.95, -0.05]))
    th_ = a
    dr = nrm(
        d0 * (1 - th_)[:, None]
        + d1 * th_[:, None]
        + np.array([0.10, -0.10, 0]) * np.sin(np.pi * th_)[:, None]
    )
    ln = (0.36 + 0.36 * np.sin(np.pi * np.clip(a * 0.92 + 0.10, 0, 1)) ** 1.2) * (
        0.70 + 0.30 * (0.5 + 0.5 * np.cos(a * 2 * np.pi * 6)) ** 1.3
    )
    nn = nrm(np.cross(b1 - b0, d0 + d1))
    nn = nn if nn[0] > 0 else -nn
    P = (
        base[:, None]
        + dr[:, None] * (ln[:, None] * Lm)[..., None]
        + np.array([0, -1, 0]) * (0.10 * Lm**2)[..., None]
        + nn * ((-0.05 * np.sin(np.pi * Lm) + 0.016 * np.cos(A * 2 * np.pi * 6) * Lm))[..., None]
    )
    th = 0.0032 + 0.011 * rays**4 * (1 - 0.75 * Lm) + 0.012 * (1 - Lm) ** 4
    add(solid(P + nn * th[..., None], P - nn * th[..., None]), "Fin", "ear")
    out[-1]["t"] = np.tile(Lm.ravel(), 2)
    # tongue
    C = catmull([(0, 0.10, -0.075), (0, 0.35, -0.052), (0, 0.60, -0.030), (0, 0.80, -0.028)], m(8))
    t = np.linspace(0, 1, len(C))
    add(tube(C, 0.030 * (1 - t**4) ** 0.6 + 0.002, (0, 0, 1), m(16), 2.4), "Tongue", "jaw", False)
    # eyeball: iris dish with a slit, under a clear bulging cornea (film); one smooth ball with the same maps (light)
    a = np.linspace(0, np.pi, m(72))
    p = np.linspace(0, 2 * np.pi, m(80), endpoint=False)
    od = nrm(np.array([0.86, 0.36, 0.22]))
    sf = nrm(np.cross([0, 0, 1], od))
    su = np.cross(od, sf)
    A, Pp = np.meshgrid(a, p, indexing="ij")
    lx, ly, lz = np.sin(A) * np.cos(Pp), np.sin(A) * np.sin(Pp), np.cos(A)
    rr = np.hypot(lx, ly)
    fr_ = lz > 0
    IR = 0.66
    na, nb = A.shape
    i, j = np.meshgrid(np.arange(na - 1), np.arange(nb), indexing="ij")
    i, j = i.ravel(), j.ravel()
    k = (j + 1) % nb
    fc = np.stack([i * nb + j, (i + 1) * nb + j, (i + 1) * nb + k, i * nb + k], 1)
    bul = 0.085 * np.clip(1 - (rr / (IR * 1.08)) ** 2, 0, 1) ** 1.5 * fr_
    ball = lambda K, z: (
        EYE + (lx * K)[..., None] * sf + (ly * K)[..., None] * su + (z * K)[..., None] * od
    ).reshape(-1, 3)
    zi = np.where(
        (rr < IR) & fr_,
        np.sqrt(1 - IR**2)
        - 0.02
        - 0.10 * (1 - (rr / IR) ** 2)
        - 0.05 * np.exp(-((lx / 0.12) ** 4) - (ly / 0.45) ** 4),
        lz,
    )
    uv_ = np.stack([lx * 0.5 + 0.5, ly * 0.5 + 0.5], -1).reshape(-1, 2)
    add((ball(ER, zi) if q >= 1 else ball(ER * (1 + bul), lz), fc), "Eye", "eye")
    out[-1]["uv"] = uv_
    if q >= 1:
        add((ball(ER * (1.012 + bul), lz), fc), "Cornea", "eye")
        out[-1]["uv"] = uv_
    # chin fin: a webbed fan with seven rays
    nr, nl = m(90), m(44)
    a = np.linspace(0, 1, nr)
    l = np.linspace(0, 1, nl)
    A, Lm = np.meshgrid(a, l, indexing="ij")
    rays = 0.5 + 0.5 * np.cos(A * 2 * np.pi * 7)
    ln = (0.10 + 0.27 * sstep(0, 0.85, a) ** 1.3) * (
        0.62 + 0.38 * (0.5 + 0.5 * np.cos(a * 2 * np.pi * 7)) ** 1.4
    )
    bf = 0.48 + 0.46 * a
    base = np.stack([0 * a, bf, BOT(bf) + 0.03], -1)
    dr = nrm(np.stack([0 * a, -0.75 + 0.72 * a, -np.ones_like(a)], -1))
    P = (
        base[:, None]
        + dr[:, None] * (ln[:, None] * Lm)[..., None]
        + np.array([0, -1, 0]) * (0.10 * Lm**2 * (1 - A) * 0.6)[..., None]
    )
    th = 0.0035 + 0.010 * rays**4 * (1 - 0.75 * Lm) + 0.010 * (1 - Lm) ** 4
    sx = 0.012 * np.sin(A * 2 * np.pi * 7 + 0.6) * Lm
    v1 = P.copy()
    v1[..., 0] = sx + th
    v2 = P.copy()
    v2[..., 0] = sx - th
    add(solid(v1, v2), "Fin", "chinfin", False)
    return out


def solid(a, b):
    n, m = a.shape[:2]
    v = np.vstack([a.reshape(-1, 3), b.reshape(-1, 3)])
    o = n * m
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij")
    i = (i * m + j).ravel()
    f1 = np.stack([i, i + m, i + m + 1, i + 1], 1)
    e = np.concatenate(
        [
            np.arange(m),
            np.arange(1, n) * m + m - 1,
            (n - 1) * m + np.arange(m - 2, -1, -1),
            np.arange(n - 2, 0, -1) * m,
        ]
    )
    e2 = np.roll(e, -1)
    f = np.vstack([f1, f1[:, ::-1] + o, np.stack([e, e2, e2 + o, e + o], 1)])
    c = np.cross(v[f1[:, 1]] - v[f1[:, 0]], v[f1[:, 2]] - v[f1[:, 0]])
    if (c * (a - b).reshape(-1, 3)[i]).sum() < 0:
        f = f[:, ::-1]
    return v, f
