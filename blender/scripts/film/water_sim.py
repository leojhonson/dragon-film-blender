"""Water that the dragon moves. (1) ripples: exact dispersive waves in Fourier space, pushed by the head coming up (dipole flow of a moving ball), by the body cutting the surface and by falling water.
(2) drops: thrown up where the body breaks the surface, draining from the wet skin, flung off by the shake. Rates follow the ideas of Ihmsen et al. 2012 (spray from speed and trapped air).

    python blender/scripts/film/water_sim.py      works out the water for the whole film (about 4 minutes, 3 GB in build/water)
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths
from world import *
import dragon_move
import scipy.fft as sf
import time
from dragon_move import EYE, U, Rr, SCL, BURST
from poses import Poser, sstep

# the square of sea that can move: 44 m wide, 512 x 512 cells, 8 small steps for every picture
CEN = EYE[:2] + U[:2] * 12.0
LX = 44.0
NG = 512
F0 = int(12.2 * FPS)
F1 = NF + 2
SUB = 8
OUT = paths.WATER


def points(D, n=9000, seed=3):
    rng = np.random.default_rng(seed)
    V = []
    W = []
    I = []
    Q = []
    cls = []
    for p in D["parts"]:
        nm = p["name"]
        c = (
            0
            if nm.startswith("Body")
            else (
                1
                if nm.startswith(("Head", "Plate", "Horn"))
                else (
                    2
                    if nm.startswith(("Mane", "Tuft", "Fur"))
                    else (
                        3
                        if nm.startswith("Fin")
                        else 4 if nm.startswith(("Leg", "Claw")) else 5 if nm.startswith("Whisker") else -1
                    )
                )
            )
        )
        if c < 0:
            continue
        w = dict(zip(range(6), (0.0062, 0.006, 0.010, 0.05, 0.012, 0.03)))[c]
        m = max(1, int(len(p["v"]) * w * n / 9000))
        k = rng.integers(0, len(p["v"]), m)
        v, f = p["v"], p["f"]
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        N = np.zeros_like(v, dtype=float)
        [np.add.at(N, f[:, j], fn) for j in range(f.shape[1])]
        N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12
        N *= np.sign((v[f[:, 0]] * fn).sum()) or 1.0
        Q.append(N[k])
        V.append(p["v"][k])
        I.append(p["wi"][k])
        W.append(p["ww"][k])
        cls.append(np.full(m, c))
    return np.vstack(V), np.vstack(I), np.vstack(W), np.concatenate(cls), np.vstack(Q)


def skin(po, V, I, W, t):
    L, tr, P, H = dragon_move.pose(po, t)
    n = len(po.n)
    G = np.zeros((n, 3, 3))
    h = np.zeros((n, 3))
    for i in range(n):
        p = po.par[i]
        if p < 0:
            G[i] = L[i]
            h[i] = po.h[i] + tr
        else:
            G[i] = G[p] @ L[i]
            h[i] = h[p] + G[p] @ (po.h[i] - po.h[p])
    X = np.einsum("nkij,nkj->nki", G[I], V[:, None] - po.h[I]) + h[I]
    return (X * W[..., None]).sum(1) * SCL, P


@nb.njit(**FM)
def move(X, V, R, A, n, dt, wx, wy, ZS, cx, cy, LX, imp, fom):
    """free flight with air drag; what hits the water makes foam and rings"""
    N = ZS.shape[0]
    k = 0
    for i in range(n):
        v = V[i]
        sp = math.sqrt((v[0] - wx) ** 2 + (v[1] - wy) ** 2 + v[2] ** 2)
        dr = min(0.9 / dt, 0.00033 * sp / R[i] * (1 + 0.0006 / R[i]))
        v[0] -= (v[0] - wx) * dr * dt
        v[1] -= (v[1] - wy) * dr * dt
        v[2] -= (9.81 + v[2] * dr) * dt
        x = X[i, 0] + v[0] * dt
        y = X[i, 1] + v[1] * dt
        z = X[i, 2] + v[2] * dt
        u = (x - cx) / LX * N + N / 2
        w = (y - cy) / LX * N + N / 2
        iu = int(u)
        iw = int(w)
        if iu < 1 or iw < 1 or iu >= N - 1 or iw >= N - 1:
            continue
        if z < ZS[iw, iu] - 0.02 and v[2] < 0:
            m = R[i] ** 3 * 4.19
            imp[iw, iu] += m * min(12.0, -v[2]) * 1.0
            fom[iw, iu] += m * min(12.0, -v[2])
            continue
        X[k, 0] = x
        X[k, 1] = y
        X[k, 2] = z
        V[k] = v
        R[k] = R[i]
        A[k] = A[i] + dt
        k += 1
    return k


def run(scale=1.0, seed=1):
    os.makedirs(OUT, exist_ok=True)
    T = time.time()
    D = dragon_move.data()
    po = Poser(D)
    Vp, Ip, Wp, C, Np = points(D)
    rng = np.random.default_rng(seed)
    fr = np.arange(F0 - 1, F1 + 1)
    # 1. where every wet point of the skin is, in every picture, and which way it faces
    S = [skin(po, Vp, Ip, Wp, f / FPS) for f in fr]
    XS = np.array([a for a, b in S], np.float32)
    NS = np.array([skin(po, Vp + Np * 0.01, Ip, Wp, f / FPS)[0] for f in fr], np.float32) - XS
    NS /= np.linalg.norm(NS, axis=2)[..., None] + 1e-9
    sol = (C == 0) | (C == 1) | (C == 4)
    PJ = np.array([b for a, b in S])
    print("skin", XS.shape, time.time() - T)
    # 2. the surface. Each wave length moves at its own true speed (om), which is why long waves run ahead
    k = 2 * np.pi * np.fft.fftfreq(NG, LX / NG)
    kx, ky = np.meshgrid(k, k)
    kk = np.hypot(kx, ky)
    om = np.sqrt(9.81 * kk + 7.4e-5 * kk**3)
    dt = 1 / FPS / SUB
    co, si = np.cos(om * dt), np.sin(om * dt)
    damp = np.exp(-(0.10 + 0.010 * kk**1.5) * dt)
    eh = np.zeros((NG, NG), complex)
    vh = np.zeros((NG, NG), complex)
    ax = (np.arange(NG) - NG / 2) / NG * LX
    gx, gy = np.meshgrid(ax + CEN[0], ax + CEN[1])
    rim = np.clip((LX / 2 - np.maximum(abs(gx - CEN[0]), abs(gy - CEN[1]))) / 5, 0, 1)
    rim = 1 - (1 - rim) ** 2 * 0.10
    land = np.clip(-masks_v(gx.ravel(), gy.ravel())[:, 0].reshape(NG, NG) / 1.5, 0, 1)
    rim = rim * (0.90 + 0.10 * land)
    foam = np.zeros((NG, NG), np.float32)
    Z = np.zeros((NG, NG))
    cell = (LX / NG) ** 2
    # 3. room for the drops: place, speed, size and age
    M = int(3.2e6 * scale) + 1000
    X = np.zeros((M, 3), np.float32)
    V = np.zeros_like(X)
    R = np.zeros(M, np.float32)
    A = np.zeros(M, np.float32)
    n = 0
    # 4. the crown of the first burst: 1700 thin jets in a ring, each with its own speed and angle
    JN = 1700
    JA = np.sort(rng.uniform(0, 6.283, JN))
    fg = lambda k, p: np.sin(JA * k + p)
    JV = (
        (6.4 + 1.5 * fg(3, 1) + 1.1 * fg(8, 2) + 0.9 * fg(19, 0.5))
        * rng.uniform(0.72, 1.12, JN)
        * (1 + 0.35 * (rng.uniform(0, 1, JN) < 0.08))
    )
    JE = 64 + 7 * fg(5, 2) + rng.normal(0, 5, JN)
    JW = rng.uniform(0.01, 0.05, JN)
    JR = rng.uniform(0.0028, 0.0078, JN)
    PH = rng.uniform(0, 6.283, len(C))
    wet = np.zeros(len(C))
    # 5. the 460 thick jets that the body drags up later
    KN = 460
    KA = np.sort(rng.uniform(0, 6.283, KN))
    KV = rng.uniform(0.45, 1.12, KN) * (1 + 0.35 * (rng.uniform(0, 1, KN) < 0.1))
    KE = rng.normal(66, 9, KN)
    KR = rng.uniform(0.0026, 0.0072, KN)
    KP = rng.uniform(0, 6.283, KN)
    # 6. a few points of the skin run as steady streams, the rest only drip
    main = rng.uniform(0, 1, len(C)) < np.array([0.085, 0.12, 0.085, 0.06, 0.14, 0.08])[C]
    BR_ = rng.gamma(2.2, 0.0017, len(C))
    print("streams", main.sum())
    hold = np.array([1.3, 1.3, 3.2, 1.8, 1.5, 0.8])[C]
    RB = 0.62 * SCL
    jr = (
        np.interp(
            np.arange(PJ.shape[1]), [0, 4, 12, 20, 30, 44, 48], [0.42, 0.50, 0.67, 0.62, 0.50, 0.18, 0.05]
        )
        * SCL
    )

    def add(x, v, r, a=0.0):
        nonlocal n
        m = min(len(x), M - n)
        X[n : n + m] = x[:m]
        V[n : n + m] = v[:m]
        R[n : n + m] = r[:m]
        A[n : n + m] = a
        n += m

    # the moment the nose breaks through
    nz = PJ[:, 0, 2] + (PJ[:, 0, 2] - PJ[:, 1, 2]) * 1.6
    qi = int(np.argmax(nz > 0))
    TB = (fr[qi] - nz[qi] / (nz[qi] - nz[qi - 1])) / FPS
    print("nose out", TB)
    kern = np.exp(-((kk * 0.09) ** 2))
    prevab = None
    for q, f in enumerate(range(F0, F1)):
        a, b = XS[q], XS[q + 1]
        pa, pb = PJ[q], PJ[q + 1]
        vp = (b - a) * FPS
        vj = (pb - pa) * FPS
        sp = np.linalg.norm(vp, axis=1)
        acc = np.linalg.norm(b - 2 * a + XS[max(q - 1, 0)], axis=1) * FPS * FPS if q else 0 * sp
        for s in range(SUB):
            w = (s + 1) / SUB
            x = a + (b - a) * w
            pj = pa + (pb - pa) * w
            t = (f + w) / FPS
            src = np.zeros((NG, NG))
            imp = np.zeros((NG, NG))
            fom = np.zeros((NG, NG))
            # head still below: the flow round a moving ball lifts a dome of water
            hd = pj[0] + (pj[0] - pj[1]) * 1.6
            vh_ = vj[0]
            d = -hd[2]
            if d > -0.2:
                d = max(d, 0.62)
                r2 = (gx - hd[0]) ** 2 + (gy - hd[1]) ** 2
                src += (
                    np.clip(vh_[2], 0, 12)
                    * RB**3
                    * (2 * d * d - r2)
                    / (r2 + d * d) ** 2.5
                    * sstep(5.5, 2.5, d)
                    * 1.5
                )
            # body through the surface
            cut = np.nonzero(pj[:-1, 2] * pj[1:, 2] <= 0)[0]
            for i in cut:
                g = pj[i, 2] / (pj[i, 2] - pj[i + 1, 2] + 1e-9)
                c = pj[i] + (pj[i + 1] - pj[i]) * g
                rr = jr[i]
                vz = np.linalg.norm(vj[i])
                r = np.hypot(gx - c[0], gy - c[1])
                ring = np.exp(-(((r - rr * 1.12) / (0.16 + 0.25 * rr)) ** 2))
                no = np.real(
                    np.fft.ifft2(np.fft.fft2(rng.standard_normal((NG, NG))) * np.exp(-((kk * 0.13) ** 2)))
                )
                no /= no.std()
                src += ring * no * min(vz, 9.0) * 0.42 - ring * 0.10 * vz
                fom += ring * min(vz, 9.0) * 0.00095 * cell
                m = rng.poisson(scale * dt * 4.0e4 * min(vz / 6.0, 1.6) ** 2 * (rr / 0.7))
                an = rng.uniform(0, 6.283, m)
                rd = rr * rng.uniform(0.95, 1.3, m)
                up = rng.gamma(2.0, 0.75, m) * vz * 0.30
                out = rng.gamma(2.0, 0.6, m) * vz * 0.16 + 0.3
                add(
                    np.c_[c[0] + np.cos(an) * rd, c[1] + np.sin(an) * rd, rng.uniform(-0.05, 0.25, m)],
                    np.c_[np.cos(an) * out, np.sin(an) * out, up] + rng.normal(0, 0.35, (m, 3)),
                    np.clip(rng.lognormal(np.log(0.0040), 0.45, m), 0.0014, 0.012),
                    100.0,
                )
                # sheets of water dragged up by the body, torn into strings that fall outwards
                nz_ = 0.5 + 0.5 * np.sin(KA * 5 + t * 9 + KP * 0.4) * np.sin(KA * 11 - t * 6.1)
                on_ = nz_ > 0.30
                sv = np.clip(vz, 0, 7.5) * KV * (0.42 + 0.62 * nz_)
                mm = np.where(on_, np.ceil(sv * dt / 0.0085), 0).astype(int)
                if vz > 1.2 and mm.sum():
                    jt = np.repeat(np.arange(KN), mm)
                    n_ = len(jt)
                    u = rng.uniform(0, 1, n_)
                    an = KA[jt] + rng.normal(0, 0.008, n_)
                    el = np.radians(np.clip(KE[jt] + 6 * np.sin(t * 13 + KP[jt]), 35, 85))
                    d3 = np.c_[np.cos(an) * np.cos(el), np.sin(an) * np.cos(el), np.sin(el)]
                    v = sv[jt]
                    rd = rr * (1.02 + 0.10 * np.sin(KP[jt] * 3))
                    add(
                        np.c_[c[0] + np.cos(an) * rd, c[1] + np.sin(an) * rd, 0 * an]
                        + d3 * (v * dt * u)[:, None]
                        + rng.normal(0, 0.008, (n_, 3)),
                        d3 * v[:, None] + rng.normal(0, 0.09, (n_, 3)),
                        np.clip(KR[jt] * (0.7 + 0.5 * np.sin(t * 55 + KP[jt] * 40 + u)), 0.0015, 0.0085),
                        100.0,
                    )
            if TB - 0.04 < t < TB + 0.42:  # the crown: the dome tears open
                k_ = np.sin(np.pi * np.clip((t - TB + 0.04) / 0.46, 0, 1))
                q_ = 1 - (t - TB + 0.04) / 0.46
                sv = JV * (0.42 + 0.75 * q_) * (0.9 + 0.2 * np.sin(t * 31 + JA * 7))
                m = np.maximum(1, (sv * dt / 0.0062 * np.clip(k_ * 1.6, 0.2, 1)).astype(int))
                jt = np.repeat(np.arange(JN), m)
                n_ = len(jt)
                u = rng.uniform(0, 1, n_)
                an = JA[jt] + JW[jt] * np.sin(t * 17 + JA[jt] * 13) + rng.normal(0, 0.006, n_)
                el = np.radians(np.clip(JE[jt] + 5 * np.sin(t * 23 + JA[jt] * 9) - 10 * q_, 28, 87))
                v = sv[jt]
                rd = np.interp(t, [TB, TB + 0.25], [0.25, 0.85]) * (0.92 + 0.12 * np.sin(JA[jt] * 5))
                d3 = np.c_[np.cos(an) * np.cos(el), np.sin(an) * np.cos(el), np.sin(el)]
                add(
                    np.c_[hd[0] + np.cos(an) * rd, hd[1] + np.sin(an) * rd, 0 * an]
                    + d3 * (v * dt * u)[:, None]
                    + rng.normal(0, 0.007, (n_, 3)),
                    d3 * v[:, None] + rng.normal(0, 0.06, (n_, 3)),
                    np.clip(
                        JR[jt] * (0.65 + 0.55 * np.sin(t * 60 + JA[jt] * 50 + u)) * (0.55 + 0.6 * k_),
                        0.0016,
                        0.009,
                    ),
                    100.0,
                )
                m = rng.poisson(scale * dt * 1.2e5 * k_)
                an = rng.uniform(0, 6.283, m)
                el = np.radians(rng.normal(64, 12, m))
                v = rng.uniform(1.5, 8.5, m)
                add(
                    np.c_[hd[0] + np.cos(an) * rd.mean(), hd[1] + np.sin(an) * rd.mean(), 0 * an],
                    np.c_[np.cos(an) * np.cos(el) * v, np.sin(an) * np.cos(el) * v, np.sin(el) * v],
                    np.clip(rng.lognormal(np.log(0.0042), 0.4, m), 0.002, 0.010),
                )
            # wet skin
            nn_ = NS[q]
            # a drop may only let go where the skin faces down (low = 1). Hair and whiskers may drip anywhere
            low = np.where(sol, np.clip((-nn_[:, 2] - 0.12) / 0.45, 0, 1), 1.0)
            un = x[:, 2] < 0.0
            wet = np.where(un, hold, wet)
            on = (~un) & (wet > 0.004)
            if on.any():
                rate = wet * (
                    1.15
                    + 0.010 * np.minimum(acc, 220.0) * (C >= 1)
                    + 0.0035 * np.minimum(acc, 220.0) * (C == 0)
                )
                wet = wet - rate * dt * np.where(C == 2, 0.42, 0.62) * on
                wet = np.where(
                    on & main,
                    np.maximum(
                        wet, hold * np.where((C == 1) | (C == 2) | (C == 5), 0.20, 0.05) * (0.35 + PH / 6.3)
                    ),
                    wet,
                )
                # streams: beads that overlap, so near the body they are a string of water; gravity pulls the string apart into drops
                fl = np.clip(wet / hold, 0, 1)
                fl = np.maximum(
                    fl**0.8 * np.where(C == 0, 1.0, 1.15),
                    np.minimum(1.0, acc / 130.0) * (C >= 1) * np.minimum(1, fl * 4),
                )
                gate = 0.5 + 0.5 * np.sin(t * (2.1 + PH * 0.5) + PH * 9) * np.sin(t * 5.3 + PH * 3)
                go = np.nonzero(on & main & (low > 0.02) & (gate < fl * 1.25 * (0.35 + 0.65 * low)))[0]
                if len(go):
                    v0 = (
                        vp[go] * 0.92
                        + np.c_[np.sin(t * 3.1 + PH[go] * 5), np.cos(t * 2.7 + PH[go] * 7), 0 * go] * 0.16
                        + np.array([0, 0, -0.35])
                        + nn_[go] * np.where(sol[go], 0.22, 0.0)[:, None]
                    )
                    sp0 = np.linalg.norm(v0, axis=1)
                    m = np.clip(np.ceil(sp0 * dt / 0.0075), 1, 8).astype(int)
                    k_ = np.repeat(np.arange(len(go)), m)
                    i = go[k_]
                    u = rng.uniform(0, 1, len(i))[:, None]
                    f_ = fl[i]
                    add(
                        x[i]
                        + nn_[i] * np.where(sol[i], 0.008, 0.0)[:, None]
                        - vp[i] * dt * u
                        + rng.normal(0, 0.0025, (len(i), 3)),
                        v0[k_] + rng.normal(0, 0.025, (len(i), 3)),
                        np.clip(
                            (0.0026 + BR_[i] * np.sqrt(f_))
                            * (0.72 + 0.42 * np.sin(t * 47 + PH[i] * 31 + u[:, 0] * 0.6)),
                            0.0014,
                            0.0085,
                        ),
                    )
                lam = (
                    rate
                    * dt
                    * scale
                    * np.where(C == 0, 26.0, 34.0)
                    * np.where(main, 0, 1.0)
                    * (0.05 + 0.95 * low)
                )
                m = rng.poisson(np.where(on, np.minimum(lam, 3), 0))
                i = np.repeat(np.arange(len(C)), m)
                if len(i):
                    u = rng.uniform(0, 1, len(i))[:, None]
                    add(
                        x[i] - vp[i] * dt * u,
                        vp[i] * rng.uniform(0.82, 1.10, len(i))[:, None]
                        + rng.normal(0, 0.16, (len(i), 3)) * (1 + 0.10 * sp[i, None])
                        + np.array([0, 0, -0.25])
                        + nn_[i] * np.where(sol[i], 0.45, 0.0)[:, None],
                        np.clip(rng.lognormal(np.log(0.0038), 0.40, len(i)), 0.0018, 0.009),
                    )
            n = move(
                X,
                V,
                R,
                A,
                n,
                dt,
                WINDV[0] * 2.2,
                WINDV[1] * 2.2,
                Z.astype(np.float32),
                CEN[0],
                CEN[1],
                LX,
                imp,
                fom,
            )
            # falling drops push rings into the surface; then one small step of all waves at once
            src = src - imp / cell * 0.55 / scale / dt * 0.02
            vh = vh + np.fft.fft2(src) * kern * 0
            eh = eh + np.fft.fft2(src * dt) * kern
            e2 = eh * co + vh * si
            vh = (vh * co - eh * si) * damp
            eh = e2 * damp
            foam += (fom / cell * (5.2 / scale)).astype(np.float32)
        Z = np.real(np.fft.ifft2(eh)) * rim
        Z = np.where(Z > 0, 1.15 * np.tanh(Z / 1.15), 0.42 * np.tanh(Z / 0.42))
        eh = np.fft.fft2(Z)
        vz_ = np.real(np.fft.ifft2(vh)) * rim
        vh = np.fft.fft2(vz_)
        sx, sy = [np.real(np.fft.ifft2(1j * g_ * eh)) for g_ in (kx, ky)]
        st = np.hypot(sx, sy)
        # steep water turns white, and foam slowly fades
        foam += (0.10 * np.clip(st - 0.38, 0, 0.6)).astype(np.float32)
        foam = np.real(
            np.fft.ifft2(np.fft.fft2(np.minimum(foam, 0.74)) * np.exp(-((kk * 0.050) ** 2)))
        ).astype(np.float32) * np.exp(-1 / FPS / 4.8)
        wx_ = np.r_[wet]
        np.savez(
            OUT + f"{f+1:04d}.npz",
            h=Z.astype(np.float16),
            sx=np.clip(sx, -1.6, 1.6).astype(np.float16),
            sy=np.clip(sy, -1.6, 1.6).astype(np.float16),
            foam=foam.astype(np.float16),
            X=X[:n].copy(),
            V=V[:n].astype(np.float16),
            R=R[:n].astype(np.float16),
            A=A[:n].astype(np.float16),
        )
        if f % 12 == 0:
            print(
                "%.1f s drops %d wave %.2f..%.2f foam %.2f wet %.2f  %.0fs"
                % (f / FPS, n, Z.min(), Z.max(), foam.max(), wet.mean(), time.time() - T),
                flush=True,
            )


@nb.njit(parallel=True, **FM)
def _smp(M, X, Y, cx, cy, LX, O):
    N = M.shape[1]
    for i in nb.prange(len(X)):
        u = (X[i] - cx) / LX * N + N / 2
        v = (Y[i] - cy) / LX * N + N / 2
        if u < 1 or v < 1 or u > N - 2 or v > N - 2:
            O[:, i] = 0
            continue
        a = int(u)
        b = int(v)
        f = u - a
        g = v - b
        for c in range(M.shape[0]):
            O[c, i] = (M[c, b, a] * (1 - f) + M[c, b, a + 1] * f) * (1 - g) + (
                M[c, b + 1, a] * (1 - f) + M[c, b + 1, a + 1] * f
            ) * g


def load(f):
    p = OUT + f"{f:04d}.npz"
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return {k: z[k] for k in z.files}


def ex_of(z):
    M = np.stack([z["h"], z["sx"], z["sy"], z["foam"]]).astype(np.float32)

    def ex(X, Y, t):
        O = np.zeros((4, len(X)), np.float32)
        _smp(M, X, Y, CEN[0], CEN[1], LX, O)
        return O

    return ex


if __name__ == "__main__":
    run(float(paths.args("0.4")[0]))  # 0.4 is what the film used: up to 750,000 drops in the air at once
