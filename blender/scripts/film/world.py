"""Shared layout. Metres, z up, sea level 0. +y is along the coast, +x is out to sea. Azimuth is clockwise from +y."""

import numpy as np
import numba as nb
import math

FPS = 24
DUR = 26.0
NF = int(DUR * FPS)
FM = dict(fastmath=True, cache=True)
SUN_AZ, SUN_EL = 115.0, 15.0


def azv(a, e=0.0):
    """a compass direction as an arrow"""
    a, e = np.radians(a), np.radians(e)
    return np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])


SUN = azv(SUN_AZ, SUN_EL)
SUN_E = np.array([1.0, 0.70, 0.42]) * 17.0
C0 = np.array([-1.9, 0.0])
K = np.array([-0.45, 7.6])
HOUSE = np.array([-20.8, 46.5])
HROT = math.radians(40.0)
WINDV = np.array([-0.93, 0.37])  # the wind comes off the sea


@nb.njit(**FM)
def h2(i, j, s):
    """a random number that is always the same for the same place"""
    h = (i * 374761393 + j * 668265263 + s * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h ^= h >> 16
    return (h & 0xFFFFFF) / 16777216.0


@nb.njit(**FM)
def vn(x, y, s):
    """smooth random hills"""
    i = math.floor(x)
    j = math.floor(y)
    f = x - i
    g = y - j
    i = int(i)
    j = int(j)
    f = f * f * f * (f * (f * 6 - 15) + 10)
    g = g * g * g * (g * (g * 6 - 15) + 10)
    return (
        (h2(i, j, s) * (1 - f) + h2(i + 1, j, s) * f) * (1 - g)
        + (h2(i, j + 1, s) * (1 - f) + h2(i + 1, j + 1, s) * f) * g * 1.0
        - 0.0
    )


@nb.njit(**FM)
def fb(x, y, s, o=4):
    """the same in several sizes"""
    a = 0.5
    r = 0.0
    for k in range(o):
        r += a * (vn(x, y, s + k) * 2 - 1)
        x = x * 2.03 + 17.1
        y = y * 2.03 + 5.7
        a *= 0.5
    return r


@nb.njit(**FM)
def ss(a, b, x):
    """a soft step from 0 to 1"""
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


@nb.njit(**FM)
def shore(y):
    """where the edge of the land is"""
    f = math.exp(-abs(y - 8) / 60)
    w = 0.30 * math.sin(y * 0.52 + 0.6) + 0.17 * math.sin(y * 1.27 + 2) + 0.10 * math.sin(y * 2.9 + 0.4)
    x = 1.75 - 0.150 * y + w * (0.6 + 0.4 * f) + 1.6 * math.sin(y * 0.071 + 0.5) * ss(14, 40, y)
    if y > 120:
        x -= (y - 120) ** 2 * 0.012
    return x


@nb.njit(**FM)
def inland(x, y):  # metres from the edge, positive on land
    dx = (shore(y + 0.05) - shore(y - 0.05)) / 0.1
    return (shore(y) + 0.10 * (vn(x * 1.7, y * 1.7, 71) + vn(x * 5, y * 5, 72) * 0.5 - 0.75) - x) / math.sqrt(
        1 + dx * dx
    )


@nb.njit(**FM)
def pathd(x, y):  # distance from the middle of the foot path
    return abs(
        inland(x, y) - 1.42 - 0.22 * math.sin(y * 0.33 + 1) - 0.12 * math.sin(y * 0.9) - ss(24, 50, y) * 1.6
    )


@nb.njit(**FM)
def ground(x, y):
    """the height of the ground at x, y: hill, foot path, worn edge and bank"""
    d = inland(x, y)
    r = (
        0.92
        + 0.10 * fb(x * 0.11, y * 0.11, 3, 3)
        + 0.035 * fb(x * 0.7, y * 0.7, 9, 3)
        + 0.010 * max(0.0, d - 3) * ss(3, 40, d)
    )
    r += 0.10 * ss(0.9, 0.15, abs(d - 0.35)) * (vn(x * 2.2, y * 2.2, 31) - 0.3)  # tufted lip
    p = pathd(x, y)
    r -= 0.045 * ss(0.34, 0.10, p) - 0.012 * fb(x * 6, y * 6, 41, 3) * ss(0.4, 0.1, p)
    if d < 0.28:
        t = 0.28 - d
        n = 0.10 * fb(x * 2.6, y * 2.6 + 3, 51, 4) + 0.05 * fb(x * 9, y * 9, 57, 3)
        prof = r - 1.0 * ss(0, 0.62, t) - 0.55 * ss(0.4, 1.3, t) * 1.0 - max(0.0, t - 0.8) * 0.42
        r = prof + n * ss(0, 0.25, t) * (1.0 + ss(0.5, 3, t))
        r = max(r, -14.0)
    return r


@nb.njit(parallel=True, **FM)
def ground_v(x, y):
    """ground() for many places at once"""
    o = np.empty(len(x), np.float32)
    for i in nb.prange(len(x)):
        o[i] = ground(x[i], y[i])
    return o


@nb.njit(parallel=True, **FM)
def masks_v(x, y):
    """for many places: distance to the edge, distance to the path"""
    o = np.empty((len(x), 3), np.float32)
    for i in nb.prange(len(x)):
        o[i, 0] = inland(x[i], y[i])
        o[i, 1] = pathd(x[i], y[i])
        o[i, 2] = fb(x[i] * 0.35, y[i] * 0.35, 5, 4)
    return o


# ---------------------------------------------------------------- grass: every blade has four joints


@nb.njit(**FM)
def campos_d(x, y):
    """how close the walk ever comes to this place"""
    ax, ay = -1.9, -1.0
    bx, by = -0.45, 7.6
    t = ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2)
    t = min(1.0, max(0.0, t))
    return math.hypot(x - ax - t * (bx - ax), y - ay - t * (by - ay))


def grass_seed(rho=4200.0, R=170.0, seed=5):
    """blade roots drawn with a density that falls with the distance from the walk. returns x,y,scale(width gain)"""
    rng = np.random.default_rng(seed)
    out = []
    edges = np.r_[0, np.geomspace(1.2, R, 26)]
    c = (C0 + K) / 2
    Lh = np.linalg.norm(K - C0) / 2 + 1
    for a, b in zip(edges[:-1], edges[1:]):
        X = b + Lh + 0.5
        m = (a + b) / 2
        den = rho / (1 + (m / 4.2) ** 2) ** 0.93
        n = rng.poisson(den * (2 * X) ** 2)
        for q in np.array_split(np.arange(n), max(1, n // 4000000)):
            p = c + rng.uniform(-X, X, (len(q), 2))
            d = _cd(p[:, 0], p[:, 1])
            k = (d >= a) & (d < b)
            p = p[k]
            d = d[k]
            az = np.degrees(np.arctan2(p[:, 0] - C0[0], p[:, 1] - C0[1]))
            k = ((az > -72) & (az < 120)) | (d < 2.0)
            p = p[k]
            d = d[k]
            out.append(np.c_[p, np.full(len(p), (rho / den) ** 0.5)])
    P = np.vstack(out)
    return P[_keep(P, seed)]


@nb.njit(parallel=True, **FM)
def _cd(x, y):
    o = np.empty(len(x))
    for i in nb.prange(len(x)):
        o[i] = campos_d(x[i], y[i])
    return o


@nb.njit(parallel=True, **FM)
def _keep(P, seed):
    o = np.zeros(len(P), np.bool_)
    c, s = math.cos(-0.6981317), math.sin(-0.6981317)
    for i in nb.prange(len(P)):
        x, y = P[i, 0], P[i, 1]
        d = inland(x, y)
        p = pathd(x, y)
        r = h2(i, i >> 7, seed)
        if d < -0.10:
            continue
        a = ss(-0.10, 0.12, d)
        a *= 0.03 + 0.97 * ss(0.13, 0.36, p + 0.12 * (vn(x * 3, y * 3, 61) - 0.5))
        a *= 0.62 + 0.38 * ss(-0.25, 0.2, fb(x * 0.8, y * 0.8, 77, 3))
        u, v = x + 20.8, y - 46.5
        q = u * c - v * s
        w = u * s + v * c
        if abs(q) < 3.2 and abs(w) < 2.1:
            continue
        o[i] = r < a
    return o


@nb.njit(parallel=True, **FM)
def grass_make(P):
    """fixed facts of each blade: root, height, width, lean direction, curl, colour numbers"""
    n = len(P)
    B = np.empty((n, 12), np.float32)
    for i in nb.prange(n):
        x, y, g = P[i]
        cs = 0.34 * (1 + 0.35 * g**0.5 * 0.6)
        ci, cj = int(math.floor(x / cs)), int(math.floor(y / cs))
        bd = 9.0
        bi = bj = 0
        bx = by = 0.0
        for a in range(-1, 2):
            for b in range(-1, 2):
                qx = (ci + a + h2(ci + a, cj + b, 1)) * cs
                qy = (cj + b + h2(ci + a, cj + b, 2)) * cs
                q = (qx - x) ** 2 + (qy - y) ** 2
                if q < bd:
                    bd = q
                    bi = ci + a
                    bj = cj + b
                    bx = qx
                    by = qy
        r1, r2, r3, r4 = h2(i, 1, 11), h2(i, 2, 12), h2(i, 3, 13), h2(i, 4, 14)
        c1, c2, c3 = h2(bi, bj, 21), h2(bi, bj, 22), h2(bi, bj, 23)
        d = inland(x, y)
        p = pathd(x, y)
        big = fb(x * 0.23, y * 0.23, 91, 3)
        H = (
            (0.115 + 0.10 * c1 + 0.075 * r1**2 + 0.09 * ss(-0.1, 0.45, big))
            * (1 + 0.55 * ss(0.95, 0.2, d))
            * (0.45 + 0.55 * ss(0.2, 0.7, p))
        )
        if r2 > 0.985:
            H *= 1.55
        far = ss(3, 30, g * 4.2)
        H *= 1 + 0.25 * far
        out = math.atan2(y - by, x - bx)
        a = c2 * 6.283
        ang = (
            math.atan2(
                0.55 * math.sin(a) + 0.75 * math.sin(out) + 0.45 * WINDV[1],
                0.55 * math.cos(a) + 0.75 * math.cos(out) + 0.45 * WINDV[0],
            )
            + (r3 - 0.5) * 1.9
        )
        if d < 0.45:
            ang = math.atan2(
                math.sin(ang), math.cos(ang) + 1.1 * ss(0.45, 0, d)
            )  # the lip hangs over the water
        B[i, 0] = x
        B[i, 1] = y
        B[i, 2] = ground(x, y) - 0.012
        B[i, 3] = H
        B[i, 4] = (0.0030 + 0.0026 * r4) * min(g, 14.0) * (1.0 + 0.25 * far)
        B[i, 5] = ang
        B[i, 6] = 0.25 + 0.75 * c3 * 0.6 + 0.55 * r2 * r2 + 0.5 * ss(0.35, 0, d)
        B[i, 7] = r1
        B[i, 8] = big
        B[i, 9] = 1.0 if h2(i, 5, 15) > 0.965 else 0.0
        B[i, 10] = ang + 1.5708 + (r4 - 0.5) * 1.4
        B[i, 11] = c1
    return B


# joints in every blade of grass
NJ = 4


@nb.njit(parallel=True, **FM)
def grass_pose(B, t, V, VEL, vel):
    """bends the four joints of every blade for time t"""
    n = len(B)
    h = 1 / 48.0
    for i in nb.prange(n):
        x, y = B[i, 0], B[i, 1]
        H, W = B[i, 3], B[i, 4]
        L = H / NJ
        wa = B[i, 10]
        wx, wy = math.cos(wa) * W * 0.5, math.sin(wa) * W * 0.5
        dl = (math.cos(B[i, 5]), math.sin(B[i, 5]))
        for pas in range(2 if vel else 1):
            tt = t + (h if pas else 0.0)
            s = x * WINDV[0] + y * WINDV[1]
            c = -x * WINDV[1] + y * WINDV[0]
            # gust: slow, large waves of wind that roll over the hill. fl: the quick flutter of one blade
            gust = (
                ss(0.30, 0.80, vn(s * 0.16 - tt * 0.85, c * 0.10 + 3, 201)) * 0.75
                + 0.5 * vn(s * 0.55 - tt * 2.1, c * 0.4, 202) * vn(s * 0.16 - tt * 0.8, c * 0.12, 203) * 1.6
            )
            ph = B[i, 7] * 6.283
            fl = (
                math.sin(tt * (6.0 + 4 * B[i, 7]) + ph + s * 2.0) * (0.10 + 0.30 * gust)
                + 0.45 * math.sin(tt * 2.6 + ph * 0.5 + s * 1.1) * gust * 0.5
            )
            stiff = 1.15 - 0.45 * min(1.0, H / 0.4)
            bend = (0.18 + 1.15 * gust) * (1.25 - stiff * 0.55)
            px, py, pz = x, y, float(B[i, 2])
            a0 = 0.10 + 0.10 * B[i, 6]
            for j in range(NJ + 1):
                u = j / NJ
                k = 1 - u**1.6 * 0.96 if j < NJ else 0.0
                for sd in range(2 if j < NJ else 1):
                    q = i * (2 * NJ + 1) + 2 * j + sd
                    g = -k if sd == 0 else k
                    X, Y, Z = px + wx * g, py + wy * g, pz
                    if pas == 0:
                        V[q, 0] = X
                        V[q, 1] = Y
                        V[q, 2] = Z
                    else:
                        VEL[q, 0] = (X - V[q, 0]) / h
                        VEL[q, 1] = (Y - V[q, 1]) / h
                        VEL[q, 2] = (Z - V[q, 2]) / h
                if j == NJ:
                    break
                # the higher the joint, the more it gives way to the wind
                w = 0.35 + 0.65 * (j + 0.5) / NJ * 1.5
                lx = dl[0] * (a0 + B[i, 6] * 0.95 * u) + WINDV[0] * (bend * w * 0.75 + fl * w * 0.5)
                ly = dl[1] * (a0 + B[i, 6] * 0.95 * u) + WINDV[1] * (bend * w * 0.75 + fl * w * 0.5)
                m = math.hypot(lx, ly)
                th = min(m, 1.75)
                sx = math.sin(th) / (m + 1e-6)
                px += lx * sx * L
                py += ly * sx * L
                pz += math.cos(th) * L


def grass_faces(n):
    """which points make up the strips of each blade"""
    b = np.arange(n, dtype=np.int32)[:, None] * (2 * NJ + 1)
    q = np.concatenate(
        [b + np.array([2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2], np.int32) for j in range(NJ - 1)]
    )
    t = b + np.array([2 * NJ - 2, 2 * NJ - 1, 2 * NJ], np.int32)
    return q, t
