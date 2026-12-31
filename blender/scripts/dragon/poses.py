"""Bone maths: every pose is a set of rest-space rotations about bone heads. The spine follows a target curve by marching equal chords."""

import numpy as np
from shapes import *
from scipy.spatial.transform import Rotation as Ro
from scipy.interpolate import CubicSpline

FPS = 24


def R(ax, deg):
    """a turn of so many degrees round an axis"""
    return Ro.from_rotvec(np.radians(deg) * nrm(np.array(ax, float))).as_matrix()


def march(C, k0, n1, n2, h):
    """C dense polyline; start index k0; n1 steps towards index 0, n2 towards the end, equal chords h"""

    def go(i, step, n):
        out = [C[i]]
        p = C[i]
        j = i
        for _ in range(n):
            while 0 <= j + step < len(C) and np.linalg.norm(C[j + step] - p) < h:
                j += step
            if 0 <= j + step < len(C):
                a, b = C[j], C[j + step]
                d = b - a
                A = d @ d
                B = 2 * d @ (a - p)
                c = (a - p) @ (a - p) - h * h
                t = (-B + np.sqrt(max(B * B - 4 * A * c, 0))) / (2 * A)
                q = a + d * t
            else:
                q = p + nrm(C[j] - C[j - step * 3]) * h
            out.append(q)
            p = q
        return np.array(out)

    return np.vstack([go(k0, -1, n1)[::-1], go(k0, 1, n2)[1:]])


def spine_frames(P, up):
    """P joints 0..N head to tail, up(k) desired dorsal direction. returns per segment rotation [X,T,N]"""
    T = nrm(np.diff(P, axis=0))
    N = up - (up * T).sum(1, keepdims=True) * T
    N = nrm(N)
    X = np.cross(T, N)
    return np.stack([X, T, N], -1)


class Poser:
    """knows the skeleton and turns "the body follows this curve" into one turn for every bone"""

    def __init__(s, D):
        s.D = D
        s.b = D["bones"]
        s.n = D["names"]
        s.id = {n: i for i, n in enumerate(s.n)}
        s.par = [s.id[s.b[n][2]] if s.b[n][2] else -1 for n in s.n]
        s.h = np.array([s.b[n][0] for n in s.n])

    def solve(s, P, F, local, abshead=np.eye(3), mane=None):
        """P joints, F segment frames -> dict rotation (rest space) per bone + root translation"""
        D = s.D
        nn = D["nneck"]
        n = len(s.n)
        G = np.zeros((n, 3, 3))
        t = np.zeros((n, 3))
        L = np.tile(np.eye(3), (n, 1, 1))
        tgt = {}
        ch = Ro.from_matrix(F[[nn - 1, nn]]).mean().as_matrix()
        for i in range(nn):
            tgt[f"neck_{i+1:02d}"] = F[nn - 1 - i]
        for i in range(D["nsp"]):
            tgt[f"spine_{i+1:02d}"] = F[nn + i]
        tgt["chest"] = ch
        tgt["root"] = np.eye(3)
        hd = F[0] @ abshead
        tgt["head"] = hd
        for i, nm in enumerate(s.n):
            p = s.par[i]
            Gp = G[p] if p >= 0 else np.eye(3)
            if nm in tgt:
                G[i] = tgt[nm]
                L[i] = Gp.T @ G[i]
            elif nm.startswith("mane_") and mane:
                k = nm.split("_")[1]
                j = int(nm[-1])
                a = mane.get(k, 0.5)
                seg = F[min(j - 1, len(F) - 1)] if j > 1 else F[0]
                rel = Ro.from_matrix(hd.T @ F[min(j, len(F) - 1)]).as_rotvec() * a
                G[i] = hd @ Ro.from_rotvec(rel).as_matrix() @ local.get(nm, np.eye(3))
                L[i] = Gp.T @ G[i]
            else:
                L[i] = local.get(nm, np.eye(3))
                G[i] = Gp @ L[i]
        return L, P[nn] - s.h[s.id["root"]]


# picture: body centre line in pixels (3x enlarged picture), and depth in metres towards the viewer
PX = np.array(
    [
        (905, 152),
        (805, 116),
        (725, 138),
        (682, 205),
        (676, 290),
        (700, 385),
        (752, 482),
        (806, 572),
        (826, 655),
        (800, 745),
        (722, 828),
        (602, 880),
        (475, 896),
        (383, 850),
        (362, 770),
        (405, 706),
        (482, 692),
        (560, 728),
        (596, 802),
        (590, 892),
        (560, 985),
        (500, 1078),
        (415, 1145),
        (305, 1184),
        (185, 1202),
        (85, 1258),
        (18, 1345),
        (-20, 1450),
    ],
    float,
)
DZ = np.array(
    [
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0.05,
        0.15,
        0.35,
        0.70,
        0.95,
        0.85,
        0.45,
        -0.05,
        -0.55,
        -0.95,
        -1.2,
        -1.35,
        -1.35,
        -1.25,
        -1.1,
        -0.9,
        -0.7,
        -0.5,
        -0.3,
        -0.1,
        0.1,
    ]
)


def ref_curve(t=0.0):
    """the S shape with a loop, used for the rest pose"""
    q = np.stack([PX[:, 0] - 560, -DZ * 0, -(PX[:, 1] - 760)], 1) / 110.0
    q[:, 1] = -DZ
    k = np.arange(len(q))
    ph = 2 * np.pi * t
    q = q + np.stack(
        [
            0.10 * np.sin(ph - k * 0.55) * sstep(1, 9, k),
            0.16 * np.sin(ph - k * 0.45 + 1) * sstep(2, 12, k),
            0.10 * np.cos(ph - k * 0.55) * sstep(1, 9, k),
        ],
        1,
    )
    C = CubicSpline(k, q)(np.linspace(0, len(q) - 1, 4000))
    return C


def fly_curve(t):
    """a swimming wave for flying on the spot"""
    s = np.linspace(-1, 26, 4000)
    ph = 2 * np.pi * t
    e = 0.10 + 0.90 * sstep(0, 9, s)
    k = 2 * np.pi / 12.5
    x = 1.35 * e * np.sin(k * s - ph)
    z = 0.85 * e * np.sin(k * s * 0.8 - ph + 1.1) + 0.0 * s
    return np.stack([x, s * 0.93, z], -1)


def legs(kind, t):
    """how the legs hang, reach or paddle"""
    d = {}
    w = np.sin(2 * np.pi * t)
    for S, sg in (("L", 1), ("R", -1)):
        o = 0.5 if S == "R" else 0
        w = np.sin(2 * np.pi * (t + o))
        l = S == "L"
        X = lambda deg: R((1, 0, 0), deg)
        if kind == "ref":  # reaching away from the chest, fingers open
            d[f"front_upper_{S}"] = X((8 if l else 42) + 4 * w) @ R((0, 1, 0), sg * 3)
            d[f"front_lower_{S}"] = X((60 if l else 52) + 5 * w)
            d[f"front_hand_{S}"] = X(4 + 6 * w)
            d[f"hind_upper_{S}"] = X((26 if l else 10) + 4 * w)
            d[f"hind_lower_{S}"] = X((-30 if l else -14) - 4 * w)
            d[f"hind_hand_{S}"] = X((30 if l else 22) + 6 * w)
            cu = -8
        else:  # trailing back along the body
            d[f"front_upper_{S}"] = X(35 + 7 * w)
            d[f"front_lower_{S}"] = X(45 + 8 * w)
            d[f"front_hand_{S}"] = X(18 + 8 * w)
            d[f"hind_upper_{S}"] = X(32 + 6 * w)
            d[f"hind_lower_{S}"] = X(12 + 7 * w)
            d[f"hind_hand_{S}"] = X(38 + 8 * w)
            cu = 10
        for kd in ("front", "hind"):
            for i in range(1, 4):
                for j, c in zip("abc", (0.7, 1, 1)):
                    d[f"{kd}_toe{i}{j}_{S}"] = R(
                        (1, 0, 0), (cu + 5 * np.sin(2 * np.pi * (t + o) + i * 0.7)) * c
                    )
    return d


def soft(t, amp=1.0):
    """mane, fins and tongue: slow waves, each part a little later than the one before"""
    d = {}
    for k, (ax, a) in {
        "T": ((1, 0, 0), 7),
        "L": ((0, 0, 1), 7),
        "R": ((0, 0, 1), 7),
        "BL": ((1, 0, 0), 6),
        "BR": ((1, 0, 0), 6),
    }.items():
        for i in range(1, 5):
            d[f"mane_{k}_{i}"] = R(
                ax, amp * a * np.sin(2 * np.pi * (t) - i * 0.9 + (0 if k in "TL" else 1))
            ) @ R((0, 0, 1), amp * 4 * np.sin(2 * np.pi * t - i * 0.8 + 2))
    for v in ("veil_1", "veil_2"):
        for S, sg in (("L", 1), ("R", -1)):
            d[f"{v}_a_{S}"] = R((1, 0, 0.4 * sg), amp * 9 * np.sin(2 * np.pi * t + (v[-1] == "2") * 1.0))
            d[f"{v}_b_{S}"] = R(
                (1, 0, 0.4 * sg), amp * 14 * np.sin(2 * np.pi * t - 0.9 + (v[-1] == "2") * 1.0)
            )
    d["chinfin_1"] = R((1, 0, 0), 5 * amp * np.sin(2 * np.pi * t))
    d["chinfin_2"] = R((1, 0, 0), 8 * amp * np.sin(2 * np.pi * t - 0.8))
    d["crest"] = R((1, 0, 0), 2.5 * np.sin(2 * np.pi * t))
    return d


_W = lambda v, sg: nrm(np.array([v[0] * sg, -v[1], v[2]]))


def turn(a, b, deg):
    """a face bone turned from direction a towards direction b"""
    return R(np.cross(a, b), deg)  # rotate direction a towards direction b


def face(t, blink=0.0, ears=0.0, sneer=0.0, flare=0.0, brow=0.0, look=(0.0, 0.0), wave=1.0, lift=0.0):
    """every facial control in one place. blink 0..1, ears/sneer/flare 0..1, brow -1..1, look = degrees right, up"""
    d = {}
    w = 2 * np.pi * t
    for S, sg in (("L", 1), ("R", -1)):
        o = _W((0.86, 0.36, 0.30), sg)
        u = _W((-0.20, -0.02, 0.97), sg)
        u = nrm(u - (u @ o) * o)
        ph = 0 if sg > 0 else 0.7
        d[f"lid_up_{S}"] = turn(u, o, 46 * blink)
        d[f"lid_low_{S}"] = turn(-u, o, 17 * blink)
        d[f"eye_{S}"] = R((0, 0, 1), look[0]) @ R((1, 0, 0), -look[1])
        e = _W((0.60, -0.65, 0.45), sg)
        out = np.array([sg * 1.0, -0.35, 0.15])
        d[f"ear_1_{S}"] = turn(e, nrm(out), 26 * ears + 3 * wave * np.sin(w + ph))
        d[f"ear_2_{S}"] = turn(e, nrm(out), 16 * ears + 4 * wave * np.sin(w - 0.7 + ph))
        d[f"lip_{S}"] = turn(np.array([0, 0, -1.0]), np.array([sg * 1.0, 0, 0.3]), 30 * sneer)
        d[f"nostril_{S}"] = turn(np.array([0, -1.0, 0]), np.array([sg * 1.0, 0, 0.6]), 16 * flare)
        d[f"brow_{S}"] = R((1, 0, 0), 9 * brow)
        for i in range(1, 9):
            k = (i / 8) ** 0.7
            d[f"whisker_{i}_{S}"] = R((0, 0, 1), sg * (2.0 + 5.5 * wave * k * np.sin(w - i * 0.62 + ph))) @ R(
                (1, 0, 0), -1.5 * lift * 3 + 5.0 * wave * k * np.sin(w - i * 0.62 + 1.3 + ph)
            )
        for i in range(1, 5):
            d[f"barbel_{i}_{S}"] = R((0, 0, 1), sg * 5 * wave * np.sin(w - i * 0.8 + ph)) @ R(
                (1, 0, 0), 6 * wave * np.sin(w - i * 0.8 + 1 + ph)
            )
    return d


def pulse(t, a, b, c, d):
    """a value that rises from a to b, stays, and falls from c to d"""
    return sstep(a, b, t) * sstep(d, c, t)


def frame(po, clip, t):
    """one moment of a test move"""
    D = po.D
    nn, ns = D["nneck"], D["nsp"]
    h = D["NB"]
    lo = soft(t)
    lo.update(
        face(
            t,
            blink=(
                pulse(t, 0.36, 0.38, 0.385, 0.42)
                if clip == "Reference_pose"
                else pulse(t, 0.60, 0.625, 0.63, 0.67) if clip == "Fly" else 0.0
            ),
        )
    )
    mane = dict(T=0.35, L=0.75, R=0.75, BL=1.0, BR=1.0)
    head = np.eye(3)
    if clip in ("Reference_pose", "Roar", "Face_test"):
        C = ref_curve(t if clip == "Reference_pose" else 0.0)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
        P = march(C, np.searchsorted(d, D["SC"]), nn, ns, h)
        T = nrm(np.gradient(P, axis=0))
        up = np.stack([T[:, 2], 0 * T[:, 0] - 0.0, -T[:, 0]], 1)[:-1]
        up = (
            up
            + np.array([0, -1.0, 0])
            * (
                0.42
                * sstep(6, 14, np.arange(nn + ns) * h)
                * (1 - 0.5 * sstep(15, 19, np.arange(nn + ns) * h))
            )[:, None]
        )  # rolls the back a little towards the viewer round the loop
        F = spine_frames(P, up)
        lo.update(legs("ref", t))
        head = R((1, 0, 0), 2 * np.sin(2 * np.pi * t) - 7) @ R((0, 0, 1), -14 + 3 * np.sin(2 * np.pi * t + 1))
        jaw = 0.3 + 0.3 * np.sin(2 * np.pi * t)
        if clip == "Roar":
            e = sstep(0.12, 0.32, t) * sstep(1.0, 0.72, t)
            jaw = 33 * e
            lo.update(face(t * 0.5, ears=e, sneer=e, flare=e, brow=-0.5 * e, wave=1.6, lift=e))
            head = R((1, 0, 0), -7 + 12 * sstep(0, 0.16, t) * sstep(0.36, 0.2, t) - 16 * e) @ R(
                (0, 0, 1), -14 + 2.5 * e * np.sin(t * 70)
            )
            for S, sg in (("L", 1), ("R", -1)):
                for i, a in enumerate((9, 15, 20, 14)):
                    lo[f"frill_{i+1}_{S}"] = R((0, 0.25, 1), -sg * a * e * (1 + 0.12 * np.sin(t * 80 + i)))
            lo["tongue_1"] = R((1, 0, 0), 2 * e)
            lo["tongue_2"] = R((1, 0, 0), -9 * e)
            lo["crest"] = R((1, 0, 0), -9 * e)
        if clip == "Face_test":  # look, blink, ears, brows, sneer, one after the other
            lk = 16 * (pulse(t, 0.02, 0.07, 0.13, 0.17) - pulse(t, 0.17, 0.22, 0.27, 0.32))
            bl = max(pulse(t, 0.36, 0.39, 0.40, 0.43), pulse(t, 0.45, 0.48, 0.49, 0.52))
            er = pulse(t, 0.54, 0.60, 0.66, 0.72)
            sn = pulse(t, 0.76, 0.81, 0.90, 0.96)
            jaw = 0.3 + 5 * sn
            head = R((1, 0, 0), -7) @ R((0, 0, 1), -14)
            lo.update(face(t, blink=bl, ears=er, sneer=sn, flare=sn, brow=0.9 * er - 0.7 * sn, look=(lk, 0)))
    else:
        C = fly_curve(t)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
        P = march(C, np.argmin(np.abs(C[:, 1] - 5.6)), nn, ns, h)
        lat = np.gradient(np.gradient(P[:, 0]))
        up = np.stack([lat * 5.5, 0 * lat, 1 + 0 * lat], 1)[:-1]
        F = spine_frames(P, up)
        lo.update(legs("fly", t))
        mane = dict(T=0.5, L=0.8, R=0.8, BL=1.0, BR=1.0)
        fwd = Ro.from_matrix(F[0]).as_rotvec() * -0.6
        head = Ro.from_rotvec(F[0].T @ fwd).as_matrix()
        jaw = 2 + 2 * np.sin(2 * np.pi * t)
    lo["jaw"] = R((1, 0, 0), jaw)
    return po.solve(P, F, lo, head, mane)


CLIPS = {"Reference_pose": 120, "Fly": 96, "Roar": 72, "Face_test": 168}
