"""The sea: four FFT wave cascades (Tessendorf; JONSWAP numbers as in gasgiant/FFT-Ocean and 2Retr0/GodotOceanWaves, MIT), dispersive ripples from the dragon,
a grid laid by distance from the eye, and roughness for the waves a pixel can not see (idea from NeoHotaru/storm-wave-blender, MIT).
"""

from world import *
import scipy.fft as sf

G = 9.81
TAU = 2 * np.pi
N = 512
# the four layers: size of the tile in metres, longest wave, shortest wave, turned by (radians)
CAS = [(211.0, 300.0, 9.0, 0.0), (37.3, 9.0, 1.9, 0.71), (8.3, 1.9, 0.38, -0.43), (1.77, 0.38, 0.05, 1.17)]
# wind speed in metres per second, and how many metres of open water it blows over
U10, FETCH = 5.6, 16e3
WIND = math.atan2(WINDV[1], WINDV[0])
SWELL = WIND + 0.35


def angd(a, b):
    """the difference between two directions"""
    return (a - b + np.pi) % TAU - np.pi


def psi(k, th):
    """how much energy the wind puts into waves of this length and direction"""
    from scipy.special import gammaln

    w = np.sqrt(G * k + 7.4e-5 * k**3)
    dw = (G + 2.22e-4 * k * k) / (2 * w)
    wp = 22 * np.cbrt(G * G / (U10 * FETCH))
    al = 0.076 * (U10 * U10 / (FETCH * G)) ** 0.22
    sg = np.where(w <= wp, 0.07, 0.09)
    r = np.exp(-((w - wp) ** 2) / (2 * sg * sg * wp * wp))
    S = al * G * G * w**-5 * np.exp(-1.25 * (wp / w) ** 4) * 3.3**r * dw
    x = ss_(np.log(0.3), np.log(1.0), np.log(k))
    S *= 1 + 0.9 * x
    q = w / wp
    s = (
        np.where(q <= 1, 6.97 * q**4.06, 9.77 * q ** (-2.33 - 1.45 * (U10 * wp / G - 1.17)))
        + 16 * np.tanh(wp / w) * 0.16
    )
    D = (
        np.exp(gammaln(s + 1) - gammaln(s + 0.5))
        / (2 * np.sqrt(np.pi))
        * np.abs(np.cos(angd(th, WIND) / 2)) ** (2 * s)
    )
    # a long, low swell from far away is added on top
    P = S * D
    ks = TAU / 46.0
    sk = ks * 0.17
    P = P + 0.055**2 * np.exp(-(((k - ks) / sk) ** 2) / 2) / (sk * np.sqrt(TAU)) * np.exp(
        -((angd(th, SWELL) / 0.22) ** 2) / 2
    ) / (0.22 * np.sqrt(TAU))
    return P / k


def ss_(a, b, x):
    """a soft step from 0 to 1"""
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def cascade(i):
    """one of the four layers: random waves with exactly the energy that psi() asks for"""
    L, lo, hi, rot = CAS[i]
    rng = np.random.default_rng(100 + i)
    k1 = TAU * np.fft.fftfreq(N, L / N)
    kx, ky = np.meshgrid(k1, k1)
    k = np.maximum(np.hypot(kx, ky), 1e-6)
    lam = TAU / k
    bw = 0.2
    b = (
        ss_(-bw, bw, np.log(lo / lam) if i else np.full_like(k, 9.0)) * ss_(-bw, bw, np.log(lam / hi))
        if i
        else ss_(-bw, bw, np.log(lam / hi))
    )
    A = np.sqrt(psi(k, np.arctan2(ky, kx) + rot) * b * 0.5) * TAU / L * 0.7071
    A[k < 1e-5] = 0
    h0 = A * (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
    w = np.sqrt(G * k + 7.4e-5 * k**3)
    return dict(
        L=L,
        rot=rot,
        kx=kx.astype(np.float32),
        ky=ky.astype(np.float32),
        k=k.astype(np.float32),
        h0=h0.astype(np.complex64),
        hm=np.conj(np.roll(h0[::-1, ::-1], 1, (0, 1))).astype(np.complex64),
        w=w,
        s2=float((np.abs(h0) ** 2 * 2 * k * k).sum()),
        lam=math.sqrt(min(lo, L) * hi),
    )


class Ocean:
    """all four layers. fields(t) gives height, sideways push and slope at time t"""

    def __init__(s):
        s.C = [cascade(i) for i in range(4)]
        print(
            "sea: Hs %.2f slope var %.4f"
            % (4 * math.sqrt(sum((np.abs(c["h0"]) ** 2 * 2).sum() for c in s.C)), sum(c["s2"] for c in s.C))
        )

    def fields(s, t, lamb=1.1):
        o = []
        for c in s.C:
            p = np.exp(-1j * ((c["w"] * (t + 40)) % TAU)).astype(np.complex64)
            h = c["h0"] * p + c["hm"] * np.conj(p)
            kx, ky, k = c["kx"], c["ky"], c["k"]
            I = 1j
            f = lambda a, b: sf.ifft2((a + I * b) * N * N, workers=-1)
            A = f(h, I * lamb * kx / k * h)
            B = f(I * lamb * ky / k * h, I * kx * h)
            Q = f(I * ky * h, -lamb * kx * kx / k * h)
            D = f(-lamb * ky * ky / k * h, -lamb * kx * ky / k * h)
            o.append(
                np.stack([A.imag, B.real, A.real, B.imag, Q.real, Q.imag, D.real, D.imag], -1).astype(
                    np.float32
                )
            )  # Dx Dy h sx sy xx yy xy
        return np.stack(o)


@nb.njit(parallel=True, **FM)
def sample(F, L, ROT, LAM, S2, X, Y, px, shel, OUT):
    """reads the four layers at every point of the sea. Waves too small to see from here are left out and counted as "lost", which later becomes roughness"""
    n = F.shape[1]
    for i in nb.prange(len(X)):
        a = np.zeros(8, np.float32)
        lost = 0.0
        for c in range(4):
            q = (LAM[c] / px[i] - 1.4) / 2.6
            q = min(1.0, max(0.0, q))
            q = q * q * (3 - 2 * q)
            sh = 1.0 - (1.0 - shel[i]) * (0.75 if c == 0 else 0.45 if c == 1 else 0.1)
            lost += S2[c] * (1 - q * q) * sh * sh
            q *= sh
            if q <= 0:
                continue
            C, S = math.cos(ROT[c]), math.sin(ROT[c])
            u = (X[i] * C + Y[i] * S) / L[c] * n
            v = (-X[i] * S + Y[i] * C) / L[c] * n
            iu = math.floor(u)
            iv = math.floor(v)
            f = u - iu
            g = v - iv
            iu = int(iu) % n
            iv = int(iv) % n
            j = (iu + 1) % n
            k = (iv + 1) % n
            w0, w1, w2, w3 = (1 - f) * (1 - g), f * (1 - g), (1 - f) * g, f * g
            T = F[c]
            e0 = T[iv, iu, 0] * w0 + T[iv, j, 0] * w1 + T[k, iu, 0] * w2 + T[k, j, 0] * w3
            e1 = T[iv, iu, 1] * w0 + T[iv, j, 1] * w1 + T[k, iu, 1] * w2 + T[k, j, 1] * w3
            a[0] += q * (e0 * C - e1 * S)
            a[1] += q * (e0 * S + e1 * C)
            a[2] += q * (T[iv, iu, 2] * w0 + T[iv, j, 2] * w1 + T[k, iu, 2] * w2 + T[k, j, 2] * w3)
            e0 = T[iv, iu, 3] * w0 + T[iv, j, 3] * w1 + T[k, iu, 3] * w2 + T[k, j, 3] * w3
            e1 = T[iv, iu, 4] * w0 + T[iv, j, 4] * w1 + T[k, iu, 4] * w2 + T[k, j, 4] * w3
            xx = T[iv, iu, 5] * w0 + T[iv, j, 5] * w1 + T[k, iu, 5] * w2 + T[k, j, 5] * w3
            yy = T[iv, iu, 6] * w0 + T[iv, j, 6] * w1 + T[k, iu, 6] * w2 + T[k, j, 6] * w3
            a[3] += q * (e0 * C - e1 * S)
            a[4] += q * (e0 * S + e1 * C)
            a[5] += q * (xx + yy)
        OUT[i, 0] = a[0]
        OUT[i, 1] = a[1]
        OUT[i, 2] = a[2]
        d = max(0.35, 1 + a[5] * 0.5)
        OUT[i, 3] = a[3] / d
        OUT[i, 4] = a[4] / d
        OUT[i, 5] = lost
        OUT[i, 6] = a[5]


class SeaGrid:
    """the net of points that carries the sea: fine near the eye, coarse at the horizon, bent like the real earth"""

    def __init__(s, q=1.0, eye=1.95):
        na = int(3300 * q)
        a = np.radians(np.linspace(-46, 118, na))
        r = [0.25]
        while r[-1] < 14000:
            x = r[-1]
            r.append(x + min(max(0.0026 / q * x * (1 + x / (eye * 9)), 0.010 / q), x * 0.022 / q))
        r = np.array(r)
        R, A = np.meshgrid(r, a, indexing="ij")
        s.c = K + np.array([-1.2, -1.6])
        s.X = (s.c[0] + R * np.sin(A)).ravel()
        s.Y = (s.c[1] + R * np.cos(A)).ravel()
        s.R = R.ravel()
        s.nr, s.na = len(r), na
        dr = np.gradient(r)
        s.px = np.maximum(np.repeat(dr, na) * 0.8, s.R * (a[1] - a[0])).astype(np.float32)
        s.curv = s.R**2 / 1.274e7
        m = masks_v(s.X, s.Y)[:, 0]
        s.d = -m
        s.shel = np.clip(0.35 + 0.65 * np.clip(s.d / 9, 0, 1), 0, 1).astype(np.float32)
        s.keep = m < 1.2
        s.OUT = np.zeros((len(s.X), 7), np.float32)
        from blender_tools import grid_faces

        f = grid_faces(s.nr, na)
        f = f[s.keep[f].all(1)]
        u, inv = np.unique(f, return_inverse=True)
        s.f = inv.reshape(f.shape).astype(np.int32)
        for k in ("X", "Y", "R", "px", "curv", "d", "shel"):
            setattr(s, k, getattr(s, k)[u])
        s.OUT = s.OUT[u]
        print("sea grid", len(u))

    def make(s, oc, t):
        F = oc.fields(t)
        sample(
            F,
            np.array([c["L"] for c in oc.C]),
            np.array([c["rot"] for c in oc.C]),
            np.array([c["lam"] for c in oc.C]),
            np.array([c["s2"] for c in oc.C]),
            s.X,
            s.Y,
            s.px,
            s.shel,
            s.OUT,
        )
        return s.OUT
