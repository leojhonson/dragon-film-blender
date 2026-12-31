"""The eyes of a man: walks, breathes, looks left, kneels, whistles, looks at the water, then follows the dragon. All moves are eased, never jerky."""

from world import *
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

FP = 240  # worked out ten times finer than the film


def _n(t, s, f):
    r = np.random.default_rng(s)
    return sum(np.sin(2 * np.pi * f * k * t + r.uniform(0, 6.3)) / k**0.8 for k in (1, 1.7, 2.9)) / 2


def path(H=None, Hf=None):
    """-> t, pos, az, el, roll, focus distance (H, Hf: head place and heading for every film frame from second 11)"""
    t = np.arange(-1, DUR + 1, 1 / FP)
    ks = lambda P, s=0.12: gaussian_filter1d(
        PchipInterpolator(*np.array(P).T, extrapolate=True)(np.clip(t, P[0][0], P[-1][0])), s * FP
    )
    # how far he has walked, from 0 to 1. Every ks([...]) is a list of (second, value), smoothed
    walk = ks([(-1, 0), (0.9, 0), (1.7, 0.09), (5.6, 0.86), (6.6, 0.985), (7.1, 1), (28, 1)], 0.22)
    x = C0[0] + (K[0] - C0[0]) * walk + 0.10 * np.sin(walk * np.pi)
    y = C0[1] + (K[1] - C0[1]) * walk
    v = np.gradient(walk, t) * np.hypot(*(K - C0))
    g = np.clip(v / 1.45, 0, 1)
    st = np.cumsum(v) / FP / 0.74  # steps, 0.74 m each
    gz = np.array([ground(a, b) for a, b in zip(x[::24], y[::24])])
    gz = gaussian_filter1d(np.interp(t, t[::24], gz), 0.35 * FP)
    # kneeling and breathing
    kneel = ks([(-1, 0), (6.5, 0), (7.15, 0.55), (7.85, 1), (28, 1)], 0.13)
    br = (
        np.sin(2 * np.pi * (t - 0.1) / 3.3)
        * (1 - 0.5 * g)
        * (1 + 0.9 * ks([(-1, 0), (13.7, 0), (14.4, 1), (22, 0.8), (28, 0.6)]))
    )
    z = gz + 1.66 - 0.64 * kneel + 0.020 * g * np.cos(2 * np.pi * st) + 0.0055 * br
    sway = 0.017 * g * np.sin(np.pi * st)
    d = (K - C0) / np.hypot(*(K - C0))
    x = x + sway * d[1]
    y = y - sway * d[0]
    # where he looks: az = compass direction, el = up and down, in degrees
    az = ks(
        [
            (-1, 2),
            (1.35, 3),
            (2.2, 37),
            (2.6, 38),
            (3.65, -22),
            (4.5, -26),
            (5.55, 38),
            (6.3, 43),
            (7.6, 43),
            (9.9, 44),
            (10.55, 17),
            (11.3, 14),
            (12.05, 52),
            (13.2, 55),
            (28, 55),
        ],
        0.16,
    )
    el = ks(
        [
            (-1, -1.5),
            (1.3, -2.5),
            (2.2, -5),
            (3.65, -1.5),
            (4.5, -1),
            (5.55, -9),
            (6.6, -25),
            (7.2, -24),
            (8.1, -7),
            (9.9, -3),
            (10.7, -6),
            (11.3, -7),
            (12.05, -14),
            (12.7, -14.5),
            (13.5, -7.5),
            (13.9, -6.0),
            (28, -5),
        ],
        0.15,
    )
    # what is sharp, in metres
    fo = ks([(-1, 14), (2.8, 14), (3.8, 40), (4.6, 40), (5.5, 14), (28, 14)], 0.2)
    # from second 13.7 the eyes follow the dragon: aim at the head, a little late (sh), a little ahead of it (lead)
    if H is not None:
        tf = np.arange(len(H)) / FPS + 11.0
        p = np.stack([np.interp(t, tf, H[:, k]) for k in range(3)], 1)
        f = np.stack([np.interp(t, tf, Hf[:, k]) for k in range(3)], 1)
        wn = ks([(-1, 0), (20.5, 0.2), (22.5, 0.75), (28, 0.75)])
        a = p + f * wn[:, None]
        a[:, 2] += -0.05
        dx, dy, dz = a[:, 0] - x, a[:, 1] - y, a[:, 2] - z
        ha = np.degrees(np.arctan2(dx, dy))
        he = np.degrees(np.arctan2(dz, np.hypot(dx, dy)))
        lag = lambda q, s: gaussian_filter1d(q, s * FP, mode="nearest")
        sh = int(0.08 * FP)
        ha = np.r_[np.full(sh, ha[0]), ha[:-sh]]
        he = np.r_[np.full(sh, he[0]), he[:-sh]]
        w = ks([(-1, 0), (13.66, 0), (14.22, 1), (28, 1)], 0.12)
        lead = ks(
            [
                (-1, -1),
                (13.9, -2.0),
                (14.5, -6.0),
                (15.3, -9.0),
                (16.4, -7.5),
                (19, -7.0),
                (20.5, -3.0),
                (22.5, -1),
                (28, 0),
            ]
        )
        cen = ks([(-1, 0.6), (16, 0.55), (18.5, 0.45), (20.5, 0.6), (22.0, 1), (28, 1)])
        az = az * (1 - w) + (55 + (lag(ha, 0.22) - 55) * cen) * w
        el = el * (1 - w) + (lag(he, 0.20) * ks([(-1, 1), (28, 1)]) + lead) * w
        dd = np.sqrt(dx * dx + dy * dy + dz * dz) - ks([(-1, 0), (21, 0.2), (28, 0.55)])
        fw = ks([(-1, 0), (13.7, 0), (14.2, 1), (28, 1)])
        fo = fo * (1 - fw) + dd * fw
    # the flinch when the water breaks, then leaning back a few centimetres
    st_ = np.exp(-np.clip(t - 13.86, 0, 9) / 0.35) * np.clip((t - 13.80) / 0.07, 0, 1)
    el = el + 1.1 * st_ * np.sin((t - 13.8) * 19)
    back = 0.05 * ks([(-1, 0), (13.8, 0), (14.3, 1), (28, 1)], 0.1) + 0.04 * ks(
        [(-1, 0), (22, 0), (23.2, 1), (28, 1)], 0.2
    )
    x = x - back * np.sin(np.radians(55))
    y = y - back * np.cos(np.radians(55))
    # nobody holds his head perfectly still
    az = az + 0.16 * _n(t, 1, 0.23) + 0.05 * _n(t, 2, 0.9)
    el = (
        el
        + 0.13 * _n(t, 3, 0.27)
        + 0.05 * _n(t, 4, 1.0)
        + 0.10 * br
        + 0.25 * g * np.cos(2 * np.pi * st + 0.7)
    )
    ro = (
        0.22 * _n(t, 5, 0.19)
        + 0.45 * g * np.sin(np.pi * st)
        - 1.2 * np.gradient(az, t) / 60
        + 1.0 * kneel * (1 - kneel) * 4
    )
    return t, np.c_[x, y, z], az, el, ro, fo


def key(ob, cam, T, f1=NF + 1):
    import bpy
    from mathutils import Matrix, Vector

    t, P, az, el, ro, fo = T
    fr = np.arange(0, f1 + 1)
    tt = fr / FPS
    L = np.stack([np.interp(tt, t, P[:, k]) for k in range(3)], 1)
    a, e, r, d = [np.interp(tt, t, q) for q in (az, el, ro, fo)]
    ob.rotation_mode = "XYZ"
    ob.animation_data_create()
    act = bpy.data.actions.new("Camera")
    ob.animation_data.action = act
    ob.keyframe_insert("location", frame=0)
    bag = act.layers[0].strips[0].channelbag(act.slots[0])
    bag.fcurves.clear()
    E = np.radians(np.c_[90 + e, r * 0, -a])
    M = [
        (
            Matrix.Rotation(math.radians(-aa), 3, "Z")
            @ Matrix.Rotation(math.radians(90 + ee), 3, "X")
            @ Matrix.Rotation(math.radians(rr), 3, "Z")
        ).to_euler("XYZ")
        for aa, ee, rr in zip(a, e, r)
    ]
    for i in range(1, len(M)):
        M[i].make_compatible(M[i - 1])
    for path_, A in (("location", L), ("rotation_euler", np.array(M))):
        for k in range(3):
            c = bag.fcurves.new(path_, index=k)
            c.keyframe_points.add(len(fr))
            c.keyframe_points.foreach_set("co", np.c_[fr, A[:, k]].ravel().astype(np.float32))
            c.keyframe_points.foreach_set("interpolation", [1] * len(fr))
            c.update()
    return d
