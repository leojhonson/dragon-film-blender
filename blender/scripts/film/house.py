"""The stone cottage, built in Blender piece by piece: every stone, slate and board is its own solid. Stone pictures: Ashen Bridge (Nick, CC BY 4.0, changed).
Rig: House_Rig, one hinge bone for the door and one for each of the four shutter leaves."""

import paths
from blender_tools import *
from world import *

W, D, HW, FT, RI = 6.4, 4.0, 2.15, 0.35, 2.0
DOOR = (0.15, 0.98, 1.96)
WINS = [(-1.73, 0.98, 0.72, 1.21), (1.98, 0.90, 0.72, 1.21)]
R = np.random.default_rng(11)


@nb.njit(**FM)
def h3(i, j, k, s):
    """a random number that is always the same for the same place"""
    h = (i * 374761393 + j * 668265263 + k * 2147483647 + s * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h ^= h >> 16
    return (h & 0xFFFFFF) / 16777216.0


@nb.njit(**FM)
def v3(x, y, z, s):
    """smooth random hills in 3D"""
    i = int(math.floor(x))
    j = int(math.floor(y))
    k = int(math.floor(z))
    f = x - i
    g = y - j
    h = z - k
    f = f * f * (3 - 2 * f)
    g = g * g * (3 - 2 * g)
    h = h * h * (3 - 2 * h)
    r = 0.0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                r += (
                    h3(i + a, j + b, k + c, s)
                    * (f if a else 1 - f)
                    * (g if b else 1 - g)
                    * (h if c else 1 - h)
                )
    return r * 2 - 1


@nb.njit(**FM)
def n3(P, f, s, o=3):
    """the same in several sizes"""
    r = np.zeros(len(P))
    for q in range(len(P)):
        a = 1.0
        x, y, z = P[q] * f
        for k in range(o):
            r[q] += a * v3(x, y, z, s + k)
            x = x * 2.1 + 3.7
            y = y * 2.1 + 1.3
            z = z * 2.1 + 7.9
            a *= 0.5
    return r


class Bag:
    """collects many small solids and turns them into one mesh"""

    def __init__(s, wood=False):
        s.wood = wood
        s.v = []
        s.f = []
        s.u = []
        s.c = []
        s.n = 0

    def add(s, v, f, uv, tint):
        s.v.append(v)
        s.f.append(f + s.n)
        s.u.append(uv)
        s.c.append(np.tile(np.asarray(tint, float), (len(v), 1)))
        s.n += len(v)

    def obj(s, name, mat, smooth=True):
        o = mesh(name, np.vstack(s.v), np.vstack(s.f), mat=mat, smooth=smooth)
        attr(o.data, "suv", np.vstack(s.u))
        attr(o.data, "tint", np.vstack(s.c))
        return o


def layout(w, h, holes, rng, big=1.0):
    """fills a wall with stones of random size, row by row, around the door and windows. Works on 5 cm squares"""
    c = 0.05
    nx, ny = round(w / c), round(h / c)
    occ = np.zeros((ny, nx), bool)
    O = []
    for a, b, x, y, k in holes:
        i = [int(round(q / c)) for q in (a, b, x, y)]
        occ[max(i[1], 0) : i[3], max(i[0], 0) : i[2]] = True
        if k:
            O.append((a, b, x, y, k))
    for j in range(ny):
        i = 0
        while i < nx:
            if occ[j, i]:
                i += 1
                continue
            run = 0
            while i + run < nx and not occ[j, i + run] and run < 20:
                run += 1
            ww = int(np.clip(round(rng.lognormal(np.log(0.46 * big), 0.42) / c), 3, 14))
            hh = int(np.clip(round(rng.lognormal(np.log(0.235 * big), 0.36) / c), 2, 7))
            ww = run if run - ww < 3 and run <= 16 else min(ww, run)
            hh = min(hh, max(2, int(ww * 0.9)), ny - j)
            for k in range(1, hh):
                if occ[j + k, i : i + ww].any():
                    hh = k
                    break
            occ[j : j + hh, i : i + ww] = True
            O.append((i * c, j * c, (i + ww) * c, (j + hh) * c, "r"))
            i += ww
    return O


def stone(B, rect, pl, kind, rng, clip=None, res=0.022):
    """one stone: a flat patch pushed out like a pillow, then roughened"""
    x0, z0, x1, z1 = rect
    hx, hz = (x1 - x0) / 2, (z1 - z0) / 2
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    nx, nz = max(7, int(2 * hx / res)), max(6, int(2 * hz / res))
    u, v = np.meshgrid(
        np.sin(np.linspace(-1, 1, nx) * np.pi / 2 * 0.86) / np.sin(np.pi / 2 * 0.86),
        np.sin(np.linspace(-1, 1, nz) * np.pi / 2 * 0.86) / np.sin(np.pi / 2 * 0.86),
        indexing="ij",
    )
    u = u.ravel()
    v = v.ravel()
    e = 1 - np.maximum(abs(u), abs(v))
    p = 9.0 if kind != "r" else rng.uniform(5.0, 13.0)
    s = np.maximum(abs(u), abs(v)) / ((abs(u) ** p + abs(v) ** p) ** (1 / p) + 1e-9)
    j = 0.007 if kind != "r" else rng.uniform(0.001, 0.007)
    t = rng.normal(0, 0.045) if kind == "r" else 0
    X = u * s * (hx - j)
    Z = v * s * (hz - j)
    X, Z = X + Z * t, Z - X * t
    X = X + cx
    Z = Z + cz
    q = np.c_[X, Z, np.full(len(X), clip or 0.0)]
    wo = 0.034 * n3(q, 3.6, 3) + 0.008 * n3(q, 17.0, 4) if kind == "r" else 0.004 * n3(q, 9.0, 3)
    wo2 = 0.030 * n3(q, 3.6, 13) + 0.008 * n3(q, 17.0, 14) if kind == "r" else 0.004 * n3(q, 9.0, 13)
    X = X + wo
    Z = Z + wo2
    ed = np.minimum(1, e * min(hx, hz) / 0.020)
    pr = rng.uniform(0.004, 0.018) if kind == "r" else rng.uniform(0.016, 0.024)
    q = np.c_[X, Z, np.full(len(X), cx * 7 + cz)]
    H = (
        -0.045
        + (0.045 + pr) * np.sqrt(np.clip(1 - (1 - ed) ** 2, 0, 1))
        + (0.012 * n3(q, 5.0, 31) + 0.006 * n3(q, 19.0, 33) - 0.016 * np.clip(n3(q, 9.0, 37) - 0.35, 0, 1))
        * ed
        + rng.normal(0, 0.02) * (X - cx)
        + rng.normal(0, 0.03) * (Z - cz)
    )
    P = pl(X, Z, H)
    off = rng.uniform(0, 40, 3)
    if clip is not None and clip > 1:  # under a gable slope: skip what sticks out
        pass
    k = rng.choice(4, p=[0.44, 0.30, 0.12, 0.14]) if kind == "r" else rng.choice(2, p=[0.6, 0.4])
    T = np.array([lin("#c2a06c"), lin("#cdb48b"), lin("#9f937b"), lin("#a87643")][k]) * rng.uniform(
        0.78, 1.18
    )
    i = (np.arange(nx - 1)[:, None] * nz + np.arange(nz - 1)[None]).ravel()
    F = np.stack([i, i + nz, i + nz + 1, i + 1], -1)
    B.add(P, F, P + off, T)


def slab(
    B, c, size, axes=np.eye(3), tint=(1, 1, 1), rnd=0.012, rough=0.004, res=0.05, seed=0, rng=R, grain=0
):
    """a solid block with worn edges: a box pushed through a rounded-box shape"""
    size = np.array(size, float)
    c = np.array(c, float)
    hs = size / 2
    o = 0
    V = []
    F = []
    U = []
    off = rng.uniform(0, 30, 3)
    for ax in range(3):
        a, b = [(1, 2), (2, 0), (0, 1)][ax]
        for sg in (-1, 1):
            na, nb_ = [int(np.clip(np.ceil(size[k] / res), 1, 60)) + 3 for k in (a, b)]
            ga, gb = [
                np.r_[
                    -1,
                    -1 + min(0.9, 2 * rnd / size[k]) * np.array([0.35, 1.0]),
                    np.linspace(-1, 1, n)[1:-1] * (1 - min(0.9, 2 * rnd / size[k])),
                    1 - min(0.9, 2 * rnd / size[k]) * np.array([1.0, 0.35]),
                    1,
                ]
                for k, n in ((a, na), (b, nb_))
            ]
            A, Bb = np.meshgrid(ga, gb, indexing="ij")
            q = np.zeros((A.size, 3))
            q[:, ax] = sg * hs[ax]
            q[:, a] = A.ravel() * hs[a]
            q[:, b] = Bb.ravel() * hs[b]
            r = min(rnd, hs.min() * 0.95)
            core = np.clip(q, -(hs - r), hs - r)
            d = q - core
            L = np.linalg.norm(d, axis=1, keepdims=True)
            q = core + d / np.maximum(L, 1e-9) * np.minimum(r, 1e9) * (L > 0)
            m, n = A.shape
            i = (np.arange(m - 1)[:, None] * n + np.arange(n - 1)[None]).ravel()
            f = np.stack([i, i + n, i + n + 1, i + 1], -1)
            f = f if sg > 0 else f[:, ::-1]
            V.append(q)
            F.append(f + o)
            o += len(q)
            U.append(q + off)
    V = np.vstack(V)
    w = V + off
    V = (
        V
        + np.c_[n3(w, 7.0, 5), n3(w, 7.0, 6), n3(w, 7.0, 7)] * rough
        + np.c_[n3(w, 30.0, 8), n3(w, 30.0, 9), n3(w, 30.0, 10)] * rough * 0.35
    )
    Q = c + V @ np.asarray(axes, float)
    B.add(Q, np.vstack(F), np.vstack(U) if B.wood else Q + off, tint)


def mats():
    """the materials: stone, mortar, slate, wood and iron, each aged with lichen, moss and damp"""
    M = {}

    def base(name, tex, sc, rough, bump, dist, extra=None, contrast=1.0, blend=0.85):
        m, t = newmat(name)
        U = t.at("suv", "Vector")
        ti = t.at("tint", "Vector")
        im = bpy.data.images.load(paths.STONE + tex, check_existing=True)
        a = t.n(
            "TexImage",
            {0: t.n("Mapping", {0: U, 3: (sc,) * 3}).outputs[0]},
            image=im,
            projection="BOX",
            projection_blend=0.2,
        ).outputs[0]
        g = t.n("RGBToBW", {0: a}).outputs[0]
        k = t.m("ADD", 0.42, t.m("MULTIPLY", g, contrast))
        c = t.mix(
            blend,
            a,
            t.n(
                "VectorMath",
                {0: ti, 1: t.n("CombineXYZ", {0: k, 1: k, 2: k}).outputs[0]},
                operation="MULTIPLY",
            ).outputs[0],
        )
        P = t.n("NewGeometry").outputs["Position"]
        O = t.n("TexCoord").outputs["Object"]
        z = t.n("SeparateXYZ", {0: O}).outputs[2]
        h = t.m("ADD", g, t.m("MULTIPLY", t.noise(U, 45.0, 6, 0.7), 0.5))
        if extra:
            c = extra(t, c, O, z)
        t.out(
            t.n(
                "BsdfPrincipled",
                {
                    "Base Color": c,
                    "Roughness": rough,
                    "Specular IOR Level": 0.3,
                    "Normal": t.n("Bump", {"Strength": bump, "Distance": dist, "Height": h}).outputs[0],
                },
            ).outputs[0]
        )
        M[name] = m

    def age(t, c, O, z):
        n = t.noise(O, 2.3, 6, 0.62)
        n2 = t.noise(O, 11.0, 6, 0.65)
        moss = t.m(
            "MULTIPLY", t.rng(t.m("ADD", z, t.m("MULTIPLY", n, 0.9)), 1.05, 0.35), t.rng(n2, 0.42, 0.62)
        )
        c = t.mix(t.m("MULTIPLY", moss, 0.7), c, lin("#59602c"))
        c = t.mix(t.m("MULTIPLY", t.rng(n, 0.52, 0.72), 0.45), c, (0.62, 0.58, 0.55), "MULTIPLY")
        c = t.mix(t.m("MULTIPLY", t.rng(t.noise(O, 6.0, 7, 0.7), 0.60, 0.70), 0.55), c, lin("#b98a35"))
        return t.mix(t.m("MULTIPLY", t.rng(z, 0.55, -0.05), 0.55), c, (0.45, 0.44, 0.38), "MULTIPLY")

    def roof(t, c, O, z):
        n = t.noise(O, 1.7, 6, 0.62)
        n2 = t.noise(O, 8.0, 7, 0.7)
        top = t.rng(z, 2.6, 4.1)
        li = t.rng(
            t.m("ADD", t.m("ADD", n2, t.m("MULTIPLY", n, 0.7)), t.m("MULTIPLY", top, 0.09)), 0.99, 1.07
        )
        c = t.mix(t.m("MULTIPLY", li, 0.7), c, t.mix(t.noise(O, 30.0), lin("#8f5f1e"), lin("#b88a35")))
        return t.mix(t.m("MULTIPLY", t.rng(t.noise(O, 5.0, 6, 0.7), 0.58, 0.68), 0.5), c, lin("#a7a594"))

    base("Stone", "ashlar.png", 0.42, 0.86, 0.55, 0.012, age, 1.15, 0.62)
    base("Mortar", "facades.png", 0.5, 0.95, 0.8, 0.02, age, 0.7, 0.92)
    base("Slate", "flagstones.png", 0.55, 0.62, 0.5, 0.008, roof, 0.9, 0.8)
    m, t = newmat("Wood")
    U = t.at("suv", "Vector")
    ti = t.at("tint", "Vector")
    st = t.n("Mapping", {0: U, 3: (14.0, 14.0, 0.9)}).outputs[0]
    g = t.n(
        "TexNoise", {"Vector": st, "Scale": 2.2, "Detail": 8.0, "Roughness": 0.62, "Distortion": 0.7}
    ).outputs[0]
    fi = t.n(
        "TexNoise",
        {"Vector": t.n("Mapping", {0: U, 3: (90.0, 90.0, 2.2)}).outputs[0], "Scale": 1.6, "Detail": 5.0},
    ).outputs[0]
    c = t.mix(t.rng(g, 0.3, 0.72), lin("#2a1f19"), lin("#5d4a3e"))
    c = t.mix(t.m("MULTIPLY", t.rng(fi, 0.5, 0.75), 0.5), c, lin("#84756a"))
    c = t.mix(1.0, c, ti, "MULTIPLY")
    t.out(
        t.n(
            "BsdfPrincipled",
            {
                "Base Color": c,
                "Roughness": 0.68,
                "Specular IOR Level": 0.3,
                "Normal": t.n(
                    "Bump",
                    {"Strength": 0.7, "Distance": 0.006, "Height": t.m("ADD", g, t.m("MULTIPLY", fi, 0.6))},
                ).outputs[0],
            },
        ).outputs[0]
    )
    M["Wood"] = m
    m, t = newmat("Iron")
    O = t.n("TexCoord").outputs["Object"]
    n = t.noise(O, 40.0, 6, 0.7)
    t.out(
        t.n(
            "BsdfPrincipled",
            {
                "Base Color": t.mix(t.rng(n, 0.45, 0.65), lin("#1c1a19"), lin("#5e3018")),
                "Roughness": t.rng(n, 0.4, 0.7, 0.38, 0.85),
                "Metallic": t.rng(n, 0.62, 0.45, 0, 0.7),
            },
        ).outputs[0]
    )
    M["Iron"] = m
    m, t = newmat("Glass")
    t.out(t.n("BsdfPrincipled", {"Base Color": (0.012, 0.014, 0.016, 1), "Roughness": 0.08}).outputs[0])
    M["Glass"] = m
    return M


def build():
    """puts the whole house together and hangs the door and shutters on their bones"""
    M = mats()
    S, Mo, Sl, Wd, Ir, Gl = [Bag(k == 3) for k in range(6)]
    E3 = np.eye(3)
    sides = dict(
        front=(W, [-W / 2, -D / 2], [1, 0], [0, -1]),
        right=(D, [W / 2, -D / 2], [0, 1], [1, 0]),
        back=(W, [W / 2, D / 2], [-1, 0], [0, 1]),
        left=(D, [-W / 2, D / 2], [0, -1], [-1, 0]),
    )
    for si, (nm, (L, o, tv, nv)) in enumerate(sides.items()):
        o, tv, nv = np.array(o, float), np.array(tv, float), np.array(nv, float)
        pl = lambda X, Z, H: np.c_[o + np.outer(X, tv) + np.outer(H, nv), Z - FT]
        gab = nm in ("left", "right")
        top = HW + FT + (RI if gab else 0)
        ho = []
        rg = np.random.default_rng(40 + si)
        z = 0.0
        i = si % 2
        while z < HW + FT - 0.01:  # corner stones, long and short by turns
            h = min(rg.choice([0.25, 0.3, 0.35]), HW + FT - z)
            h = HW + FT - z if HW + FT - z - h < 0.15 else h
            a, b = (0.55, 0.30) if i % 2 else (0.30, 0.50)
            ho += [(0, z, a, z + h, "q"), (L - b, z, L, z + h, "q")]
            z += h
            i += 1
        if nm == "front":
            c, w, h = DOOR
            c += L / 2
            ho = [
                (c - w / 2, 0, c + w / 2, h + FT, None),
                (c - w / 2 - 0.3, h + FT, c + w / 2 + 0.3, HW + FT, "q"),
            ] + ho
            for c, w, sl, h in WINS:
                c += L / 2
                ho += [
                    (c - w / 2, sl + FT, c + w / 2, sl + h + FT, None),
                    (c - w / 2 - 0.15, sl + h + FT, c + w / 2 + 0.15, HW + FT, "q"),
                ]
        if nm == "left":
            ho += [
                (L / 2 - 0.1 - 0.28 + 0.38, 1.22 + FT, L / 2 + 0.38 + 0.18, 1.96 + FT, None),
                (L / 2 - 0.25, 1.95 + FT, L / 2 + 0.8, 2.15 + FT, "q"),
                (L / 2 - 0.07, 2.95 + FT, L / 2 + 0.07, 3.35 + FT, None),
            ]
        if nm == "back":
            ho += [(3.9, 1.0 + FT, 4.5, 1.8 + FT, None)]
        for a, b, x, y, k in layout(L, top, [(q[0], q[1], q[2], q[3], q[4]) for q in ho], rg):
            if gab:
                lim = HW + FT + RI * (1 - max(abs(a - L / 2), abs(x - L / 2)) / (L / 2)) - 0.03
                if lim - b < 0.09:
                    continue
                y = min(y, lim)
            stone(S, (a, b, x, y), pl, k, rg, clip=si * 11.3)
        nx, nz = int(L / 0.04), int(top / 0.04)
        X, Z = np.meshgrid(np.linspace(0.01, L - 0.01, nx), np.linspace(0, 1, nz), indexing="ij")
        tp = HW + FT + (RI * (1 - abs(X - L / 2) / (L / 2)) if gab else 0) - 0.01
        Z = Z * tp
        X, Z = X.ravel(), Z.ravel()
        q = np.c_[X, Z, 0 * X + si]
        H = -0.002 + 0.007 * n3(q, 7.0, 60) + 0.005 * n3(q, 26.0, 61)
        i = (np.arange(nx - 1)[:, None] * nz + np.arange(nz - 1)[None]).ravel()
        F = np.stack([i, i + nz, i + nz + 1, i + 1], -1)
        mx, mz = X[F].mean(1), Z[F].mean(1)
        ok = np.ones(len(F), bool)
        for a, b, x, y, k in ho:
            if k is None:
                ok &= ~((mx > a + 0.005) & (mx < x - 0.005) & (mz > b) & (mz < y - 0.005))
        Mo.add(pl(X, Z, H), F[ok], pl(X, Z, H) + si * 3.3, lin("#b59f7e"))
        for a, b, x, y, k in ho:  # reveals of the openings, and what stands behind them
            if k is None:
                dp = 0.24
                cx, cz = (a + x) / 2, (b + y) / 2
                ax = np.stack([np.r_[tv, 0], np.r_[nv, 0], [0, 0, 1]])
                P = lambda u, w, h: np.r_[o + tv * u + nv * h, w - FT]
                for u, sz in ((a - 0.05, (0.10, dp, y - b)), (x + 0.05, (0.10, dp, y - b))):
                    slab(S, P(u, cz, -dp / 2 - 0.012), sz, ax, lin("#b9a079"), 0.01, 0.004, seed=1)
                slab(
                    S,
                    P(cx, y + 0.05, -dp / 2 - 0.012),
                    (x - a + 0.2, dp, 0.10),
                    ax,
                    lin("#b9a079"),
                    0.01,
                    0.004,
                )
                slab(Gl, P(cx, cz, -dp - 0.02), (x - a + 0.3, 0.02, y - b + 0.3), ax, (1, 1, 1), 0.004, 0)
    fr = np.stack([[1, 0, 0], [0, -1, 0], [0, 0, 1]])
    y0 = -D / 2
    for c, w, sl, h in WINS:
        slab(S, (c, y0 - 0.055, sl - 0.055), (w + 0.22, 0.24, 0.11), E3, lin("#c9b18a"), 0.012, 0.006)
        slab(Wd, (c, y0 - 0.045, sl + h + 0.03), (w + 0.10, 0.10, 0.07), E3, (0.9, 0.85, 0.82), 0.006, 0.003)
    slab(S, (DOOR[0], y0 - 0.12, -0.03), (DOOR[1] + 0.24, 0.42, 0.14), E3, lin("#b8a37e"), 0.02, 0.008)
    slab(S, (0 - W / 2 - 0.03, -0.28, 1.17), (0.18, 0.62, 0.09), E3, lin("#a59372"), 0.012, 0.005)
    # moving parts: each is one object on its own hinge bone
    parts = []

    def leaf(name, x, w, z0, h, side, y, n, batten, hinge):
        A, I = Bag(True), Bag()
        bw = w / n
        for k in range(n):
            slab(
                A,
                (x - w / 2 + bw * (k + 0.5), y + R.uniform(-0.003, 0.003), z0 + h / 2),
                (bw - 0.006, 0.034, h - R.uniform(0, 0.012)),
                E3,
                np.array([1.0, 0.96, 0.93]) * R.uniform(0.72, 1.15),
                0.005,
                0.0025,
                0.04,
            )
        for zz in batten:
            slab(
                A,
                (x, y - 0.028, zz),
                (w - 0.02, 0.022, 0.085),
                E3,
                np.array([0.9, 0.86, 0.84]) * R.uniform(0.8, 1.0),
                0.004,
                0.002,
                0.05,
            )
        for zz in hinge:
            slab(
                I,
                (x + side * (w / 2 - w * 0.30), y - 0.042, zz),
                (w * 0.62, 0.007, 0.034),
                E3,
                (1, 1, 1),
                0.003,
                0.001,
                0.06,
            )
            slab(
                I,
                (x + side * (w / 2 + 0.02), y - 0.03, zz),
                (0.055, 0.05, 0.06),
                E3,
                (1, 1, 1),
                0.008,
                0.001,
                0.03,
            )
        parts.append((name, A, I, (x + side * w / 2, y, z0), h))

    for i, (c, w, sl, h) in enumerate(WINS):
        for sd in (-1, 1):
            leaf(
                f'shutter_{i+1}_{"L" if sd < 0 else "R"}',
                c + sd * w / 4,
                w / 2 - 0.006,
                sl + 0.005,
                h - 0.01,
                sd,
                y0 - 0.030,
                3,
                (sl + 0.19, sl + h - 0.19),
                (sl + 0.19, sl + h - 0.19),
            )
    c, w, h = DOOR
    leaf("door", c, w - 0.10, 0.045, h - 0.07, 1, y0 + 0.115, 6, (), ())
    dI = parts[-1][2]
    slab(dI, (c + 0.18, y0 + 0.085, 1.02), (0.05, 0.02, 0.20), E3, (1, 1, 1), 0.008, 0.001, 0.03)
    slab(dI, (c + 0.18, y0 + 0.055, 1.02), (0.026, 0.05, 0.13), E3, (1, 1, 1), 0.01, 0.001, 0.03)
    slab(dI, (c - 0.36, y0 + 0.088, 0.90), (0.06, 0.02, 0.12), E3, (1, 1, 1), 0.006, 0.001, 0.03)
    for sd in (-1, 1):
        slab(
            Wd,
            (c + sd * (w / 2 - 0.028), y0 + 0.10, h / 2),
            (0.056, 0.10, h),
            E3,
            (0.75, 0.7, 0.68),
            0.005,
            0.002,
        )
    slab(Wd, (c, y0 + 0.10, h - 0.02), (w, 0.10, 0.05), E3, (0.75, 0.7, 0.68), 0.005, 0.002)
    slab(Wd, (-W / 2 + 0.10, -0.28, 1.60), (0.04, 0.03, 0.74), E3, (0.8, 0.75, 0.7), 0.003, 0.001)
    slab(Wd, (-W / 2 + 0.10, -0.28, 1.60), (0.04, 0.48, 0.03), E3, (0.8, 0.75, 0.7), 0.003, 0.001)
    # roof: slates in rows, each lying on the row below
    ang = math.atan2(RI, D / 2 + 0.0)
    sl = math.hypot(RI, D / 2) + 0.17
    ex = 0.205
    for sg in (-1, 1):
        up = np.array([0, -sg * math.cos(ang), math.sin(ang)])
        nn = np.array([0, sg * math.sin(ang), math.cos(ang)])
        xa = np.array([1.0, 0, 0])
        base = np.array([0, sg * (D / 2 + 0.17 * math.cos(ang)), HW - 0.17 * math.sin(ang) + 0.055])
        rows = int(math.ceil(sl / ex))
        for r in range(rows):
            x = -W / 2 - 0.10 - (R.uniform(0.1, 0.3))
            while x < W / 2 + 0.10:
                w = R.uniform(0.27, 0.52)
                a, b = max(x, -W / 2 - 0.10), min(x + w, W / 2 + 0.10)
                x += w
                if W / 2 + 0.10 - b < 0.16:
                    b = W / 2 + 0.10
                    x = b + 1
                if b - a < 0.13:
                    continue
                ln = ex * 1.72
                ti = 0.030
                u2 = up * math.cos(ti) + nn * -math.sin(ti) * -1 * 0 + up * 0
                ax2 = np.stack(
                    [
                        xa + up * R.normal(0, 0.008),
                        up * math.cos(ti) - nn * math.sin(ti),
                        nn * math.cos(ti) + up * math.sin(ti),
                    ]
                )
                d = r * ex + ln / 2 + R.normal(0, 0.006)
                d = min(d, sl - ln / 2 + 0.02)
                g = np.array(
                    [lin("#6d6a66"), lin("#7c766c"), lin("#5b5a5c"), lin("#8a7f6d")][
                        R.choice(4, p=[0.4, 0.3, 0.2, 0.1])
                    ]
                ) * R.uniform(0.75, 1.2)
                slab(
                    Sl,
                    base + up * d + xa * (a + b) / 2 + nn * (0.012 + ln / 2 * ti + R.uniform(0, 0.003)),
                    (b - a - 0.004, ln, 0.014),
                    ax2,
                    g,
                    0.004,
                    0.0035,
                    0.07,
                )
        slab(
            Wd,
            base + up * 0.05 + nn * -0.02,
            (W + 0.16, 0.10, 0.03),
            np.stack([xa, up, nn]),
            (0.55, 0.5, 0.47),
            0.004,
            0.002,
        )
        slab(
            Sl,
            base + up * (sl / 2) + nn * -0.022,
            (W + 0.12, sl - 0.06, 0.02),
            np.stack([xa, up, nn]),
            (0.02, 0.02, 0.02),
            0.004,
            0,
            0.5,
        )
        for xe in (-W / 2 - 0.075, W / 2 + 0.075):
            slab(
                Mo,
                base + up * (sl / 2) + xa * xe + nn * -0.03,
                (0.07, sl - 0.04, 0.05),
                np.stack([xa, up, nn]),
                lin("#8f8570"),
                0.01,
                0.006,
                0.06,
            )
    zr = HW + RI + 0.075
    x = -W / 2 - 0.10
    while x < W / 2 + 0.09:
        w = min(R.uniform(0.38, 0.55), W / 2 + 0.10 - x)
        if not (2.2 < x + w / 2 < 3.04):
            for sg in (-1, 1):
                slab(
                    Sl,
                    (x + w / 2, sg * 0.085, zr - 0.030),
                    (w - 0.008, 0.24, 0.035),
                    np.stack(
                        [
                            [1, 0, 0],
                            [0, math.cos(ang * 0.8), -sg * math.sin(ang * 0.8)],
                            [0, sg * math.sin(ang * 0.8), math.cos(ang * 0.8)],
                        ]
                    ),
                    np.array(lin("#8c8573")) * R.uniform(0.8, 1.1),
                    0.012,
                    0.004,
                    0.05,
                )
        x += w
    # chimney
    cx, cw, cd = 2.62, 0.62, 0.62
    z = HW + RI - 0.62
    for nm, (L, o, tv, nv) in dict(
        f=(cw, [cx - cw / 2, -cd / 2], [1, 0], [0, -1]),
        r=(cd, [cx + cw / 2, -cd / 2], [0, 1], [1, 0]),
        b=(cw, [cx + cw / 2, cd / 2], [-1, 0], [0, 1]),
        l=(cd, [cx - cw / 2, cd / 2], [0, -1], [-1, 0]),
    ).items():
        o, tv, nv = [np.array(q, float) for q in (o, tv, nv)]
        pl = lambda X, Z, H: np.c_[o + np.outer(X, tv) + np.outer(H, nv), Z + z]
        rg = np.random.default_rng(90 + ord(nm))
        for q in layout(
            L, 1.35, [(0, k * 0.3, 0.25 if k % 2 else 0.35, k * 0.3 + 0.3, "q") for k in range(4)], rg, 0.95
        ):
            stone(S, q[:4], pl, q[4], rg, clip=7.0)
    slab(Mo, (cx, 0, z + 0.67), (cw - 0.02, cd - 0.02, 1.35), E3, lin("#a89470"), 0.01, 0.004, 0.08)
    zt = z + 1.35
    slab(S, (cx, 0, zt + 0.05), (cw + 0.10, cd + 0.10, 0.10), E3, lin("#a8936c"), 0.012, 0.006)
    slab(S, (cx, 0, zt + 0.155), (cw + 0.22, cd + 0.22, 0.12), E3, lin("#b59e76"), 0.018, 0.008)
    slab(S, (cx, 0, zt + 0.34), (0.27, 0.27, 0.27), E3, lin("#a88a5a"), 0.015, 0.006)
    slab(S, (cx, 0, zt + 0.49), (0.32, 0.32, 0.06), E3, lin("#ae9162"), 0.012, 0.004)
    slab(Ir, (cx, -0.36, z + 0.24), (cw + 0.12, 0.04, 0.10), E3, (1, 1, 1), 0.01, 0.002)
    ob = [
        S.obj("House stones", M["Stone"]),
        Mo.obj("House mortar", M["Mortar"]),
        Sl.obj("House slates", M["Slate"]),
        Wd.obj("House timber", M["Wood"]),
        Ir.obj("House iron", M["Iron"]),
        Gl.obj("House glass", M["Glass"]),
    ]
    sc = bpy.context.scene
    arm = bpy.data.armatures.new("House_Rig")
    rig = bpy.data.objects.new("House_Rig", arm)
    sc.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    e = arm.edit_bones.new("house")
    e.head = (0, 0, 0)
    e.tail = (0, 0, 1)
    for n, _, _, p, h in parts:
        b = arm.edit_bones.new(n)
        b.head = p
        b.tail = (p[0], p[1], p[2] + h)
        b.parent = e
    bpy.ops.object.mode_set(mode="OBJECT")
    for o in ob:
        o.parent = rig
    for n, A, I, p, h in parts:
        for B, mt in ((A, "Wood"), (I, "Iron")):
            if B.n:
                o = B.obj(f"House {n} {mt.lower()}", M[mt])
                o.parent = rig
                vg = o.vertex_groups.new(name=n)
                vg.add(list(range(len(o.data.vertices))), 1.0, "ADD")
                o.modifiers.new("Rig", "ARMATURE").object = rig
    for b in rig.pose.bones:
        b.rotation_mode = "XYZ"
    rig.location = (*HOUSE, ground(*HOUSE) - 0.04)
    rig.rotation_euler = (0, 0, HROT)
    print("house verts", S.n + Mo.n + Sl.n + Wd.n, "stones", len(S.v), "slates", len(Sl.v))
    return rig


def hinge(rig, fr):
    """the wind moves the loose shutter and the door a little; bones carry it"""
    for n, a, f, p in (
        ("shutter_1_L", -7.0, 0.31, 0.0),
        ("shutter_2_R", 5.0, 0.27, 1.7),
        ("door", 1.2, 0.19, 0.5),
    ):
        b = rig.pose.bones[n]
        for k in range(0, fr + 1, 6):
            t = k / FPS
            b.rotation_euler[1] = 0
            b.rotation_euler = (
                0,
                math.radians(
                    a * (0.55 + 0.45 * math.sin(6.283 * f * t + p) + 0.12 * math.sin(6.283 * f * 2.7 * t))
                ),
                0,
            )
            b.keyframe_insert("rotation_euler", frame=k)
