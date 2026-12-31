"""How the dragon moves. The head follows a path in the world and every joint of the body passes through the same points later (follow the leader, as real snakes and eels do),
with a travelling wave on top. Bones are solved by the dragon's own Poser."""

import paths

import poses
from poses import R, nrm, sstep, pulse, Poser, march, spine_frames
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.transform import Rotation as Ro
from world import *

SCL = 1.2
AZ = 55.0
U = azv(AZ)
Rr = azv(AZ + 90.0)
EYE = np.array([*K, ground(*K) + 1.02])
# the path of the head: (second, metres in front of him, metres to the right, height above the sea)
KEYS = np.array(
    [
        (11.0, 26, -14, -6.5),
        (12.0, 20, -9, -5.6),
        (12.8, 15.2, -4.9, -4.6),
        (13.4, 12.7, -1.3, -2.8),
        (13.85, 12.25, -0.25, 0.0),
        (14.35, 12.2, 0.05, 3.9),
        (14.95, 12.5, 0.8, 7.0),
        (15.65, 13.7, 3.1, 8.5),
        (16.4, 15.7, 4.6, 7.6),
        (17.1, 17.7, 3.0, 6.5),
        (17.8, 17.7, -0.5, 5.8),
        (18.45, 15.3, -2.9, 5.3),
        (19.1, 12.4, -2.9, 4.9),
        (19.8, 10.3, -1.9, 4.6),
        (20.9, 9.3, -1.35, 4.35),
        (21.8, 7.0, -0.6, 3.45),
        (22.7, 4.7, -0.40, 2.45),
        (23.5, 3.75, -0.60, 2.14),
        (24.4, 3.5, -0.80, 2.06),
        (26.6, 3.42, -0.82, 2.06),
    ]
)
_p = CubicSpline(
    KEYS[:, 0],
    np.outer(KEYS[:, 1], U)
    + np.outer(KEYS[:, 2], Rr)
    + np.c_[0 * KEYS[:, 1], 0 * KEYS[:, 1], KEYS[:, 3]]
    + np.r_[EYE[:2], 0],
    bc_type="natural",
)
_tt = np.linspace(11.0, 26.6, 8000)
_pp = _p(_tt)
_dir0 = nrm(_pp[0] - _pp[40])
_back = (
    _pp[0] + _dir0 * np.linspace(40, 0.02, 900)[:, None] - np.c_[np.zeros((900, 2)), np.linspace(6, 0, 900)]
)
PATH = np.vstack([_back, _pp])
SS = np.r_[0, np.cumsum(np.linalg.norm(np.diff(PATH, axis=0), axis=1))]


def head_s(t):
    return np.interp(t, _tt, SS[900:])


BURST = float(_tt[np.argmax(_pp[:, 2] > 0.0)])


def pose(po, t):
    """-> rotations L (rest space) per bone, root shift, joints P (metres), head matrix"""
    D = po.D
    nn, ns = D["nneck"], D["nsp"]
    h = D["NB"]
    n = nn + ns
    # follow the leader: joint number i sits where the head was i steps ago
    S = head_s(t)
    s = np.linspace(0, n * h * SCL * 1.12 + 1, 2600)
    q = np.clip(S - s, 0, None)
    C = np.stack([np.interp(q, SS, PATH[:, k]) for k in range(3)], 1)
    T = nrm(np.gradient(C, axis=0))
    side = nrm(np.cross(T, np.array([0, 0, 1.0]) + 1e-3 * U))
    vert = np.cross(side, T)
    # the slow swimming wave on top, stronger towards the tail
    amp = (
        sstep(2.0, 9.0, s)
        * (0.12 + 0.46 * sstep(3, 20, s) * (0.35 + 0.65 * sstep(15.0, 17.5, t)))
        * (1 - 0.45 * sstep(13.2, 14.0, t) * sstep(15.4, 14.6, t))
    )
    ph = 2 * np.pi * (s / 9.5 - t * 0.62)
    C = C + side * (amp * np.sin(ph))[:, None] + vert * (0.6 * amp * np.sin(ph * 0.83 + 1.2))[:, None]
    hov = sstep(18.8, 20.0, t)
    C = C + np.array([0, 0, 1.0]) * (hov * 0.10 * np.sin(2 * np.pi * t * 0.42) * sstep(0, 0.5, 1)) + U * 0
    P = march(C / SCL, 0, 0, n, h)
    T = nrm(np.diff(P, axis=0))  # head to tail
    # dorsal side: carried along the body from the tail, pulled towards the sky where the body lies flat
    up = np.zeros((n, 3))
    a = U.copy()
    for k in range(n - 1, -1, -1):
        a = a - T[k] * (a @ T[k])
        z = np.array([0, 0, 1.0])
        z = z - T[k] * (z @ T[k])
        w = 0.16 * np.linalg.norm(z) ** 2
        a = nrm(nrm(a) * (1 - w) + z * w)
        up[k] = a
    F = spine_frames(P, up)
    # shake: a wave of roll that starts at the head and dies along the neck
    e = pulse(t, 19.35, 19.75, 20.35, 21.0)
    f = 2 * np.pi * 3.3
    roll = lambda d: np.radians(30.0) * e * np.sin(f * (t - 19.35) - d * 0.55) * np.exp(-d * 0.16)
    turn = np.radians(62.0) * sstep(23.35, 24.45, t)
    nk = 5
    for k in range(min(n, 22)):
        r = Ro.from_rotvec(-F[k][:, 1] * roll(k + 1.0)).as_matrix()
        F[k] = r @ F[k]
    for k in range(nk):
        y = turn * 0.45 * (1 - k / nk) ** 1.0 * (1 / 0.6) / nk * 3 * 0.6
        F[k] = Ro.from_rotvec(np.array([0, 0, 1.0]) * y * 1.0).as_matrix() @ F[k]
    # the head: along the path while it rises, towards the man from the hover on
    piv = P[0] * SCL
    look = nrm(EYE + np.array([0, 0, 0.05]) - piv)
    k = sstep(17.6, 19.3, t)
    Tn = -look
    Nn = nrm(np.array([0, 0, 1.0]) - Tn * Tn[2])
    Hl = np.stack([np.cross(Tn, Nn), Tn, Nn], -1)
    H = (
        F[0]
        if k == 0
        else Ro.from_matrix(F[0]).as_matrix()
        @ Ro.from_rotvec(Ro.from_matrix(F[0].T @ Hl).as_rotvec() * k).as_matrix()
    )
    H = Ro.from_rotvec(np.array([0, 0, 1.0]) * turn * 0.62).as_matrix() @ H if k > 0 else H
    nod = (
        7 * pulse(t, 13.9, 14.5, 15.0, 15.8)
        - 3 * np.sin(2 * np.pi * t * 0.42) * hov * 0.5
        + 5 * sstep(22.5, 23.6, t)
        - 6 * sstep(23.5, 24.5, t)
    )
    yaw = 13 * e * np.sin(f * (t - 19.35) + 1.3)
    H = (
        H
        @ R((1, 0, 0), -nod)
        @ R((0, 0, 1), yaw)
        @ R(
            (0, 1, 0),
            -np.degrees(roll(0)) * 0.55 + 4 * np.sin(t * 1.3) * hov * (1 - e) + 7 * sstep(23.8, 24.8, t),
        )
    )
    # hair, fins, whiskers: always a little late
    c = t * 0.55
    lo = poses.soft(c, 1.0 + 0.6 * e)
    hv = e * np.cos(f * (t - 19.35) - 0.9) * f * np.radians(30)
    lk = pulse(t, 24.0, 24.6, 26.5, 27.0)
    bl = max(
        pulse(t, 24.72, 24.82, 24.88, 25.08),
        pulse(t, 25.42, 25.51, 25.55, 25.74),
        pulse(t, 20.0, 20.1, 20.7, 20.9) * 0.55,
        pulse(t, 13.7, 13.8, 14.0, 14.3) * 0.7,
    )
    roar = pulse(t, 14.0, 14.35, 15.1, 15.9)
    sn = 0.12 + 0.10 * np.sin(2 * np.pi * t * 0.5) * hov
    lo.update(
        poses.face(
            c * 1.3,
            blink=bl,
            ears=0.25 * roar + 0.35 * pulse(t, 21.0, 21.6, 22.6, 23.6),
            sneer=0.7 * roar + 0.15 * e,
            flare=0.5 * roar + 0.30 * (0.5 + 0.5 * np.sin(2 * np.pi * t * 0.5)) * hov,
            brow=-0.4 * roar + 0.35 * sstep(23.6, 24.4, t),
            look=(-7 * lk, 2 * lk),
            wave=1.0 + 1.2 * e,
            lift=0.4 * roar,
        )
    )
    # legs: from swimming to hanging
    A, B = poses.legs("fly", c), poses.legs("ref", c)
    m = sstep(15.0, 18.6, t) * 0.75
    for kk in A:
        a_, b_ = Ro.from_matrix(A[kk]), Ro.from_matrix(B[kk])
        lo[kk] = (a_ * Ro.from_rotvec((a_.inv() * b_).as_rotvec() * m)).as_matrix()
    for g in ("T", "L", "R", "BL", "BR"):
        for i in range(1, 5):
            nm = f"mane_{g}_{i}"
            lo[nm] = (
                lo[nm]
                @ R((0, 1, 0), np.clip(-hv * 3.2 * (0.5 + 0.3 * i) * np.cos(i * 0.7), -38, 38))
                @ R((1, 0, 0), -10 * pulse(t, 13.9, 14.3, 15.6, 16.6) * (i < 3))
            )
    lo["jaw"] = R(
        (1, 0, 0),
        1.2 + 26 * roar + 7 * e * (0.5 + 0.5 * np.sin(f * t * 0.5)) + 1.3 * np.sin(2 * np.pi * t * 0.5) * hov,
    )
    lo["tongue_2"] = R((1, 0, 0), -7 * roar)
    L, tr = po.solve(P, F, lo, F[0].T @ H, dict(T=0.35, L=0.7, R=0.7, BL=1.0, BR=1.0))
    return L, tr, P * SCL, H


def data():
    import pickle

    return pickle.load(open(paths.shape("film"), "rb"))


def key(ao, D, t0=11.0, t1=DUR + 0.3, name="Film"):
    import bpy

    po = Poser(D)
    arm = ao.data
    rest = {n: np.array(arm.bones[n].matrix_local.to_3x3()) for n in D["names"]}
    fr = np.arange(int(t0 * FPS), int(t1 * FPS) + 1)
    N = D["names"]
    Q = np.zeros((len(fr), len(N), 4))
    TT = np.zeros((len(fr), 3))
    J = []
    HH = []
    for i, x in enumerate(fr):
        L_, tr, P, H = pose(po, x / FPS)
        J.append(P)
        HH.append(H)
        M = np.stack([rest[n].T @ L_[j] @ rest[n] for j, n in enumerate(N)])
        k = Ro.from_matrix(M).as_quat()[:, [3, 0, 1, 2]]
        if i:
            k *= np.where((k * Q[i - 1]).sum(1, keepdims=True) >= 0, 1, -1)
        Q[i] = k
        TT[i] = rest["root"].T @ tr
    if ao.animation_data is None:
        ao.animation_data_create()
    act = bpy.data.actions.new(name)
    ao.animation_data.action = act
    ao.pose.bones["root"].keyframe_insert("location", frame=1)
    sl = act.slots[0]
    bag = act.layers[0].strips[0].channelbag(sl)
    bag.fcurves.clear()

    def fc(path, idx, v, g):
        c = bag.fcurves.new(path, index=idx, group_name=g)
        c.keyframe_points.add(len(fr))
        c.keyframe_points.foreach_set("co", np.stack([fr, v], 1).ravel().astype(np.float32))
        c.keyframe_points.foreach_set("interpolation", [1] * len(fr))
        c.update()

    for j, n in enumerate(N):
        for c in range(4):
            fc(f'pose.bones["{n}"].rotation_quaternion', c, Q[:, j, c], n)
    for c in range(3):
        fc('pose.bones["root"].location', c, TT[:, c], "root")
    ao.scale = (SCL,) * 3
    return fr, np.array(J), np.array(HH)
