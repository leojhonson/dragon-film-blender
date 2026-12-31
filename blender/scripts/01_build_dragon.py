"""STEP 1. The dragon as pure numbers: shape, bones and skin weights.

    python 01_build_dragon.py film     full detail, for close-ups (about 30 seconds)
    python 01_build_dragon.py light    fewer points, for web viewers and slow computers

Nothing is drawn by hand. The order is always the same:
  1. Points for the bones: where every joint sits, in metres. s=0 is the skull, the body runs back along +y.
  2. The body: a circle swept along that line, its size read from a list of 16 numbers (dragon/body.py).
  3. The head: simple balls and sticks melted together, then turned into a skin (dragon/head.py).
  4. Hard parts, legs, fur, mane and fins.
  5. Weights: how strongly each point of the skin listens to each bone. Never more than four bones per point.
Writes build/dragon_<quality>.pkl, which step 3 turns into a Blender rig.
"""

import paths
import pickle
import time
import numpy as np
from shapes import *
import head as H
import body as B
import paint as K
from head import U, F0, world

q = paths.args("film")[0]
LT = q == "light"
PLAIN = q == "plain"
if PLAIN:
    B.AMP = 0.0
    H.detail = lambda v, f: v
    B.NODET = True
T0 = time.time()
L = B.L
SC = 6.0
NB = 0.5
nneck = int(SC / NB)
nsp = int((L - SC) / NB)
# ---- 1. bones: 12 in the neck, 36 in the body and tail, half a metre each. "chest" is the middle and never bends.
bones = {}  # name -> (head,tail,parent,up)


def bone(n, a, b, p, up=(0, 0, 1)):
    bones[n] = (np.array(a, float), np.array(b, float), p, np.array(up, float))


bone("root", (0, SC, 0), (0, SC, 0.6), None, (0, -1, 0))
bone("chest", (0, SC, 0), (0, SC - 0.3, 0), "root")
for i in range(nneck):
    bone(
        f"neck_{i+1:02d}",
        (0, SC - i * NB, 0),
        (0, SC - (i + 1) * NB, 0),
        "chest" if i == 0 else f"neck_{i:02d}",
    )
for i in range(nsp):
    bone(
        f"spine_{i+1:02d}",
        (0, SC + i * NB, 0),
        (0, SC + (i + 1) * NB, 0),
        "chest" if i == 0 else f"spine_{i:02d}",
    )
hw = lambda *p: world(np.array(p, float))
bone("head", (0, 0, 0), hw(0, 0.35, 0.12), f"neck_{nneck:02d}")
bone("jaw", hw(0, -0.08, 0.02), hw(0, 0.92, -0.09), "head")
bone("tongue_1", hw(0, 0.12, -0.075), hw(0, 0.45, -0.045), "jaw")
bone("tongue_2", hw(0, 0.45, -0.045), hw(0, 0.80, -0.028), "tongue_1")
bone("chinfin_1", hw(0, 0.80, -0.09), hw(0, 0.80, -0.24), "jaw", (0, -1, 0))
bone("chinfin_2", hw(0, 0.80, -0.24), hw(0, 0.84, -0.42), "chinfin_1", (0, -1, 0))
bone("crest", hw(0, 0.24, 0.45), hw(0, -0.15, 0.70), "head")
# the hard parts of the head (horns, plates, teeth...) arrive as one list; each says which bone carries it
hp = H.parts(0.62 if LT else 1.0)
FR = {
    "frill_1": ((0.275, 0.16, 0.20), (0.405, -0.17, 0.375)),
    "frill_2": ((0.300, 0.06, 0.115), (0.490, -0.42, 0.330)),
    "frill_3": ((0.312, -0.045, 0.025), (0.525, -0.60, 0.085)),
    "frill_4": ((0.300, -0.020, -0.095), (0.470, -0.44, -0.150)),
}
for S, sg in (("L", 1), ("R", -1)):
    m = np.array([sg, 1, 1])
    bone(f"eye_{S}", world(H.EYE * m), world((H.EYE + np.array([0.12, 0.05, 0.03])) * m), "head")
    bone(
        f"brow_{S}", world(np.array([0.12, 0.60, 0.28]) * m), world(np.array([0.25, 0.28, 0.43]) * m), "head"
    )
    bone(
        f"horn_{S}",
        world(np.array([0.225, 0.24, 0.415]) * m),
        world(np.array([0.335, -0.33, 0.615]) * m),
        "head",
    )
    for k, (a, b) in FR.items():
        bone(f"{k}_{S}", world(np.array(a) * m), world(np.array(b) * m), "head")


# new face bones: two chains of whiskers, ears, eyelids, nostrils, upper lip
def pick(P, n):
    C = catmull(P, 24)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    x = np.linspace(0, s[-1], n + 1)
    return np.stack([np.interp(x, s, C[:, i]) for i in range(3)], 1)


WB = {"whisker": pick(H.WH1, 8), "barbel": pick(H.WH2, 4)}
OUTV = nrm(np.array([0.86, 0.36, 0.30]))
FWV = nrm(np.array([-0.36, 0.93, -0.12]))
FWV = nrm(FWV - (FWV @ OUTV) * OUTV)
EARP = [np.array([0.320, -0.085, 0.295]), np.array([0.52, -0.27, 0.40]), np.array([0.80, -0.55, 0.52])]
for S, sg in (("L", 1), ("R", -1)):
    m = np.array([sg, 1, 1])
    for k, C in WB.items():
        for i in range(len(C) - 1):
            bone(
                f"{k}_{i+1}_{S}",
                world(C[i] * m),
                world(C[i + 1] * m),
                ("head" if k == "whisker" else "jaw") if i == 0 else f"{k}_{i}_{S}",
            )
    bone(f"ear_1_{S}", world(EARP[0] * m), world(EARP[1] * m), "head")
    bone(f"ear_2_{S}", world(EARP[1] * m), world(EARP[2] * m), f"ear_1_{S}")
    for k, o in (("lid_up", 0.05), ("lid_low", -0.05)):
        bone(f"{k}_{S}", world(H.EYE * m), world((H.EYE + OUTV * 0.13 + np.array([0, 0, o])) * m), "head")
    bone(
        f"nostril_{S}",
        world(np.array([0.10, 0.84, 0.17]) * m),
        world(np.array([0.16, 0.94, 0.15]) * m),
        "head",
    )
    bone(f"lip_{S}", world(np.array([0.15, 0.62, 0.12]) * m), world(np.array([0.19, 0.62, 0.03]) * m), "head")
# mane chains (back of the skull, streaming towards the tail)
MC = {
    "T": ((0, -0.05, 0.62), (0, 0.55, 1.04)),
    "L": ((0.42, -0.05, 0.22), (0.80, 0.60, 0.42)),
    "R": ((-0.42, -0.05, 0.22), (-0.80, 0.60, 0.42)),
    "BL": ((0.24, -0.12, -0.30), (0.42, 0.40, -0.56)),
    "BR": ((-0.24, -0.12, -0.30), (-0.42, 0.40, -0.56)),
}
for k, (a, b) in MC.items():
    a, b = np.array(a), np.array(b)
    for i in range(4):
        bone(
            f"mane_{k}_{i+1}",
            lerp(a, b, i / 4),
            lerp(a, b, (i + 1) / 4),
            "head" if i == 0 else f"mane_{k}_{i}",
        )
legs = {}
for kd in ("front", "hind"):
    g = B.leg(kd, 0.0145 if LT else 0.0072)
    legs[kd] = g
    J = g["J"]
    for S, sg in (("L", 1), ("R", -1)):
        m = np.array([sg, 1, 1.0])
        par = "chest" if kd == "front" else f'spine_{int((J["sh"][1]-SC)/NB)+1:02d}'
        n = lambda x: f"{kd}_{x}_{S}"
        sb = J["sh"] + np.array([-0.14, 0.10, 0.18])
        bone(n("shoulder"), sb * m, J["sh"] * m, par)
        bone(n("upper"), J["sh"] * m, J["el"] * m, n("shoulder"))
        bone(n("lower"), J["el"] * m, J["wr"] * m, n("upper"))
        bone(n("hand"), J["wr"] * m, J["kn"] * m, n("lower"))
        for i, (b0, a1, a2, a3) in enumerate(g["fing"]):
            bone(n(f"toe{i+1}a"), b0 * m, a1 * m, n("hand"))
            bone(n(f"toe{i+1}b"), a1 * m, a2 * m, n(f"toe{i+1}a"))
            bone(n(f"toe{i+1}c"), a2 * m, a3 * m, n(f"toe{i+1}b"))
VE = [("veil_1", 16.6, 1.35, 0.50), ("veil_2", 18.25, 1.75, 0.55)]
for nme, s0, ln, wd in VE:
    ph = 2.55
    o = nrm(np.array([np.sin(ph), 0, np.cos(ph)]))
    a = B.surf(np.array([s0 + wd * 0.5]), np.array([ph]))[0]
    d = nrm(o * 0.55 + [0, 0.85, 0])
    for S, sg in (("L", 1), ("R", -1)):
        m = np.array([sg, 1, 1.0])
        bone(f"{nme}_a_{S}", a * m, (a + d * ln * 0.40) * m, f"spine_{int((s0+wd*.5-SC)/NB)+1:02d}")
        bone(f"{nme}_b_{S}", (a + d * ln * 0.40) * m, (a + d * ln * 0.85) * m, f"{nme}_a_{S}")
names = list(bones)
ID = {n: i for i, n in enumerate(names)}
# ---- 5. weights
# Each point keeps a small table: four bone numbers and four strengths that add up to one.
# wspine() gives a point to the THREE nearest joints with a smooth quadratic curve. That is why the scales
# never crack when the body bends: the strength slides from one bone to the next without a step.


def pack(W):  # W: dict bone-> array
    ks = list(W)
    M = np.stack([np.broadcast_to(W[k], np.shape(W[ks[0]])) for k in ks], 1)
    o = np.argsort(-M, 1)[:, :4]
    w = np.take_along_axis(M, o, 1)
    if w.shape[1] < 4:
        w = np.pad(w, ((0, 0), (0, 4 - w.shape[1])))
        o = np.pad(o, ((0, 0), (0, 4 - o.shape[1])))
    idx = np.array([ID[k] for k in ks])[o]
    w = np.where(w < 1e-4, 0, w)
    return idx, w / w.sum(1, keepdims=True)


def seq(k):  # spine sequence from the skull to the tail tip
    k = np.clip(k, 0, nneck + nsp - 1)
    return np.where(
        k < nneck,
        np.array([ID[f"neck_{max(nneck-i, 1):02d}"] for i in range(nneck + nsp)])[k],
        np.array([ID[f"spine_{max(i-nneck+1, 1):02d}"] for i in range(nneck + nsp)])[k],
    )


def wspine(s):
    s = np.asarray(s, float)
    x = np.clip(s / NB, 0, nneck + nsp - 1e-6)
    i = np.floor(x).astype(int)
    u = x - i
    idx = np.stack([seq(i - 1), seq(i), seq(i + 1), np.full(len(s), ID["head"])], 1)
    h = sstep(0.35, -0.24, s)
    w = np.stack([0.5 * (1 - u) ** 2, 0.5 + u - u * u, 0.5 * u * u], 1) * (1 - h[:, None])
    return idx, np.concatenate([w, h[:, None]], 1)


def mix(a, b, t):  # blend two weight sets: this is how a leg or the jaw grows softly out of the body
    i = np.concatenate([a[0], b[0]], 1)
    w = np.concatenate([a[1] * (1 - t[:, None]), b[1] * t[:, None]], 1)
    n = len(i)
    M = np.zeros((n, len(names)), np.float32)
    np.add.at(M, (np.arange(n)[:, None], i), w)
    o = np.argpartition(-M, 4, 1)[:, :4]
    w = np.take_along_axis(M, o, 1)
    return o, w / w.sum(1, keepdims=True)


one = lambda n, b: (np.tile([ID[b], 0, 0, 0], (n, 1)), np.tile([1.0, 0, 0, 0], (n, 1)))
P = []


def add(name, v, f, mat, w, **k):
    P.append(
        dict(
            name=name,
            v=np.asarray(v, np.float32),
            f=np.asarray(f, np.int32),
            mat=mat,
            wi=w[0].astype(np.int32),
            ww=w[1].astype(np.float32),
            **k,
        )
    )


def flip(f):
    return f[:, ::-1]


# body
g = B.grid(130, B.BR / 5) if LT else B.grid(208, B.BR / 8)
add("Body", g["v"], g["f"], "Body", wspine(g["s"]), uv=g["uv"], belly=g["belly"], tip=g["tip"])
print("body", len(g["v"]), time.time() - T0)
# head skin with a jaw that opens: soft falloff at the corner of the mouth
v, f = H.build(0.0112 if LT else 0.0062)
hv = v.copy()
v = H.detail(v, f)
lip = H.LIP(np.clip(hv[:, 1], -1, 1.1))
fz = hv[:, 1]
wd = lerp(0.16, 0.0015, sstep(-0.12, 0.035, fz))
jw = sstep(-0.42, 0.10, fz) * sstep(wd, -wd, hv[:, 2] - lip)
W = world(v)
W[:, [0, 2]] *= (1 - 0.17 * sstep(0.06, 0.34, W[:, 1]))[:, None]
hs = wspine(W[:, 1])
hw_ = mix(hs, one(len(v), "jaw"), jw)
br = (
    sstep(
        0.17,
        0.06,
        np.linalg.norm(np.stack([np.abs(hv[:, 0]) - 0.20, hv[:, 1] - 0.42, hv[:, 2] - 0.36], 1), axis=1),
    )
    * 0.8
)
bl = (
    np.where((hv[:, 0] > 0)[:, None], np.array([ID["brow_L"], 0, 0, 0]), np.array([ID["brow_R"], 0, 0, 0])),
    np.tile([1.0, 0, 0, 0], (len(v), 1)),
)
hw_ = mix(hw_, bl, br * (1 - jw))
av = hv * np.array([1, 1, 1.0])
sd_ = np.where(hv[:, 0] >= 0, 1.0, -1.0)
av[:, 0] = np.abs(hv[:, 0])
UPV = np.cross(OUTV, FWV)
UPV = UPV if UPV[2] > 0 else -UPV
ev = av - H.EYE
ea, eb, ec = ev @ FWV, ev @ UPV, ev @ OUTV
er = np.linalg.norm(ev, axis=1)
th_ = np.degrees(np.arctan2(eb, ec))
fo = sstep(H.ER + 0.075, H.ER + 0.034, er) * sstep(0.112, 0.080, np.abs(ea))
side2 = lambda nm: (
    np.where((sd_ > 0)[:, None], np.array([ID[nm + "_L"], 0, 0, 0]), np.array([ID[nm + "_R"], 0, 0, 0])),
    np.tile([1.0, 0, 0, 0], (len(v), 1)),
)
hw_ = mix(hw_, side2("lid_up"), fo * np.where(th_ > 4, sstep(92, 46, th_), 0) * (1 - jw))
hw_ = mix(hw_, side2("lid_low"), fo * np.where(th_ <= 4, sstep(-82, -34, th_), 0) * (1 - jw))
abv = (hv[:, 2] > lip) * sstep(-0.12, 0.0, fz)
hw_ = mix(
    hw_,
    side2("nostril"),
    0.85 * np.exp(-((np.linalg.norm(av - np.array([0.145, 0.91, 0.155]), axis=1) / 0.075) ** 2)) * abv,
)
hw_ = mix(
    hw_,
    side2("lip"),
    0.85
    * np.exp(-(((fz - 0.62) / 0.17) ** 2) - ((hv[:, 2] - lip - 0.02) / 0.085) ** 2)
    * sstep(0.02, 0.09, av[:, 0])
    * abv,
)
uv = np.stack([np.arctan2(hv[:, 0], hv[:, 2] - 0.1) / (2 * np.pi) + 0.5, (1.05 - fz) / 2.05], 1)
hc, hwet = K.headcol(hv, H.LASTD, H)
hf = flip(f)
add("Head", W, hf, "Skin", hw_, uv=uv, c=hc, wet=hwet)
headN = vnormals(W, hf)
print("head", len(v), time.time() - T0)
for i, p in enumerate(hp):
    for S, sg in ((("L", 1), ("R", -1)) if p["mir"] else (("C", 1),)):
        w = world(p["v"]) * np.array([sg, 1, 1])
        ff = flip(p["f"]) if sg > 0 else p["f"]
        b = p["bone"]
        n = len(w)
        if b == "nostril":
            wt = mix(one(n, "head"), one(n, f"nostril_{S}"), np.full(n, 0.5))
        elif b == "brow":
            wt = mix(one(n, "head"), one(n, f"brow_{S}"), np.full(n, 0.8))
        elif b in ("eye", "horn"):
            wt = one(n, f"{b}_{S}")
        elif b.startswith("frill"):
            a, c = [np.array(x) for x in FR[b]]
            t = ((p["v"] - a) @ (c - a)) / ((c - a) @ (c - a))
            wt = mix(one(n, "head"), one(n, f"{b}_{S}"), sstep(-0.05, 0.35, t))
        elif b == "crest":
            wt = mix(one(n, "head"), one(n, "crest"), sstep(0.28, 0.0, p["v"][:, 1]))
        elif b == "chinfin":
            t = (-0.09 - p["v"][:, 2]) / 0.33
            wt = mix(
                mix(one(n, "jaw"), one(n, "chinfin_1"), sstep(-0.05, 0.3, t)),
                one(n, "chinfin_2"),
                sstep(0.3, 0.75, t),
            )
        elif b in WB:
            n_ = len(WB[b]) - 1
            x = np.clip(p["t"] * n_, 0, n_ - 1e-6)
            W_ = {f"{b}_{i_+1}_{S}": np.clip(1 - np.abs(x - (i_ + 0.5)), 0, 1) + 1e-4 for i_ in range(n_)}
            wt = mix(one(n, "head" if b == "whisker" else "jaw"), pack(W_), sstep(0, 0.03, p["t"]))
        elif b == "ear":
            wt = mix(
                mix(one(n, "head"), one(n, f"ear_1_{S}"), sstep(0.0, 0.22, p["t"])),
                one(n, f"ear_2_{S}"),
                sstep(0.35, 0.75, p["t"]),
            )
        elif p["mat"] == "Tongue":
            wt = mix(one(n, "tongue_1"), one(n, "tongue_2"), sstep(0.35, 0.6, p["v"][:, 1]))
        else:
            wt = one(n, b)
        ex = dict(uv=p["uv"]) if "uv" in p else {}
        if p["mat"] not in ("Eye", "Cornea"):
            ex["c"] = K.partcol(p, i, p["v"], H, p.get("t"))
        add(f'{p["mat"]}_{b}_{i}_{S}', w, ff, p["mat"], wt, **ex)
# legs


def legw(g, kd, S, vv, bd):
    J = g["J"]
    n = lambda x: f"{kd}_{x}_{S}"
    sb = J["sh"] + np.array([-0.14, 0.10, 0.18])
    segs = [
        ("shoulder", sb, J["sh"], 0.12),
        ("upper", J["sh"], J["el"], 0.13),
        ("lower", J["el"], J["wr"], 0.08),
        ("hand", J["wr"], J["kn"], 0.055),
    ]
    for i, (a, b, c, d) in enumerate(g["fing"]):
        segs += [
            (f"toe{i+1}a", a + (b - a) * 0.35, b, 0.03),
            (f"toe{i+1}b", b, c, 0.03),
            (f"toe{i+1}c", c, d + (d - c), 0.028),
        ]
    D = {}
    for nm, a, b, r in segs:
        ab = b - a
        t = np.clip(((vv - a) @ ab) / (ab @ ab), 0, 1)
        D[n(nm)] = np.linalg.norm(vv - a - t[:, None] * ab, axis=1) - r
    M = np.stack(list(D.values()), 1)
    dm = M.min(1, keepdims=True)
    hh = np.where(np.linalg.norm(vv - J["kn"], axis=1) < 0.55, 0.016, 0.075)[:, None]
    w = np.exp(-((M - dm) / hh))
    i, wt = pack({k: w[:, c] for c, k in enumerate(D)})
    return mix(wspine(vv[:, 1]), (i, wt), sstep(0.02, 0.22, bd))


for kd, g in legs.items():
    for S, sg in (("L", 1), ("R", -1)):
        m = np.array([sg, 1, 1.0])
        add(
            f"Leg_{kd}_{S}",
            g["v"] * m,
            g["f"] if sg > 0 else flip(g["f"]),
            "Skin",
            legw(g, kd, S, g["v"], g["bd"]),
            c=K.legcol(g["v0"], g["d"], g["bd"], g["J"]),
        )
        for i, c in enumerate(g["claws"]):
            add(
                f"Claw_{kd}_{i}_{S}",
                c[0] * m,
                c[1] if sg > 0 else flip(c[1]),
                "Claw",
                one(len(c[0]), f"{kd}_toe{i+1}c_{S}"),
                c=K.mx(K.C("#8d7f80"), K.SOOT, sstep(0.0, 0.45, c[2]))
                * (1 + 0.12 * noise(c[0], 60.0))[:, None],
            )
print("legs", [len(g["v"]) for g in legs.values()], time.time() - T0)
# fur along the back
dv, df, ds, dt = B.dorsal(2600 if LT else 11000)
if LT:  # fewer, thicker hairs
    pass
FURW = wspine(np.clip(lerp(ds, dv[:, 1], 0.55), 0, L))
# (back fur is added below, once its colours are chosen)
# mane: locks of hair that share one curl


def addhair(name, v, f, w, typ, t, rn, root=0.30):
    col = K.haircol(typ, t, rn, root)
    ft = typ[f[:, 0]]
    for ty, nm in enumerate(("White", "Orange", "Purple")):
        fs_ = f[ft == ty]
        if not len(fs_):
            continue
        u_, inv = np.unique(fs_, return_inverse=True)
        add(f"{name}_{nm}", v[u_], inv.reshape(fs_.shape), "Hair_" + nm, (w[0][u_], w[1][u_]), c=col[u_])


rng = np.random.default_rng(21)
y = W[:, 1]
a = np.arctan2(W[:, 0], W[:, 2])
aa = np.abs(a)
lo_ = np.where(aa < 0.74, -0.33, np.where(aa < 2.1, -0.20, -0.20))
hi_ = np.where(aa < 0.8, 0.42, np.where(aa < 2.1, 0.36, 0.16))
lo_ = np.where((aa > 0.60) & (aa < 1.05), -0.06, lo_)
ok = np.where((y > lo_) & (y < hi_) & (aa < 2.9))[0]
pr = np.where(aa[ok] < 0.74, 2.4, np.where(aa[ok] < 2.1, 1.35, 0.55))
pr /= pr.sum()
NL = 105 if LT else 300
NHL = 3 if LT else 13
nc = 9 if LT else 20
cen = []
for c in rng.choice(ok, 4000, p=pr):  # spread the roots evenly
    if all(np.linalg.norm(W[c] - W[k]) > 0.040 for k in cen):
        cen.append(c)
    if len(cen) == NL:
        break
rk = np.random.default_rng(77)
nh = len(dv) // 16
hs_ = ds[::16]
cl = noise(np.stack([hs_ * 5.5, hs_ * 0, hs_ * 0], -1), 1.0, 3) + 0.35 * rk.normal(size=nh)
ty = np.where(cl > 0.72, 1, np.where(cl < -0.68, 2, 0))
addhair("Fur_back", dv, df, FURW, np.repeat(ty, 16), dt, np.repeat(rk.normal(size=nh), 16), 0.42)
MV = []
MF = []
MT = []
MR = []
MCH = []
MTY = []
MRN = []
o_ = 0


def lt():
    x = rk.random()
    return 1 if x < 0.15 else 2 if x < 0.30 else 0


def note(n, ty):
    MTY.append(np.full(n, ty))
    MRN.append(np.full(n, rk.normal()))


for c in cen:
    LTY = lt()
    p0 = W[c]
    al = a[c]
    n0 = nrm(np.array([np.sin(al), 0, np.cos(al)]))
    tp = abs(al) < 0.74
    lo = abs(al) > 2.1
    fwd = 1 - sstep(-0.44, 0.35, p0[1])
    ln = rng.uniform(0.85, 1.35) if tp else rng.uniform(0.38, 0.62) if lo else rng.uniform(0.60, 1.05)
    rise = 0.95 * fwd + 0.38 if tp else 0.42 if lo else 0.34
    nn = 30
    t = np.linspace(0, 1, nn)
    pp = rng.uniform(0, 6.28, 2)
    fr = rng.uniform(0.75, 1.35, 2)
    sd = np.cross(n0, [0, 1, 0])
    ang = np.arctan(rise) * (1 - 0.62 * sstep(0.0, 0.65, t))
    st = np.cos(ang)[:, None] * np.array([0, 1.0, 0]) + np.sin(ang)[:, None] * n0
    wv = 0.055 * ln * t**0.9
    C = (
        p0
        - n0 * 0.035
        + np.cumsum(st, 0) * (ln / nn)
        + sd * (wv * np.sin(pp[0] + t * 6.28 * fr[0] * 1.5) + 0.10 * ln * rng.normal() * t**1.5)[:, None]
        + n0 * (wv * 0.8 * np.sin(pp[1] + t * 6.28 * fr[1] * 1.5))[:, None]
        - np.array([0, 0, 0.10 * ln if not lo else -0.05]) * (t**2)[:, None]
    )
    ch = "T" if tp else ("BL" if al > 0 else "BR") if lo else ("L" if al > 0 else "R")
    C2 = C[np.linspace(0, nn - 1, nc).astype(int)]
    r = rng.uniform(0.026, 0.046) * (0.9 if lo else 1.1)
    vv, ff, tt = B.lock(C2, r, n0, rng.uniform(0, 6.28), 8 if LT else 14)
    MV.append(vv)
    MF.append(ff + o_)
    MT.append(tt)
    MR.append(np.full(len(vv), p0[1]))
    MCH.append(np.full(len(vv), ch))
    o_ += len(vv)
    note(len(vv), LTY)
    # loose hairs that follow the lock and fray at the tip
    for k in range(NHL):
        oa = rng.uniform(0, 6.28)
        q0 = (sd * np.cos(oa) + n0 * np.sin(oa) * 0.6) * r * rng.uniform(0.75, 1.15)
        fray = rng.normal(0, 0.045, 3) * ln
        l2 = rng.uniform(0.80, 1.16)
        tt_ = np.linspace(0, 1, 8 if LT else 13)
        x = np.clip(tt_ * l2, 0, 1)
        CC = (
            np.stack([np.interp(x, t, C[:, i_]) for i_ in range(3)], 1)
            + (C[-1] - C[-3]) * (np.clip(tt_ * l2 - 1, 0, 1) * nn / 2 * 0.5)[:, None]
            + q0 * (1 - tt_ * 0.7)[:, None]
            + fray * (tt_**2)[:, None]
        )
        vv, ff, tt = tube(CC, (0.0050 if not LT else 0.008) * (1 - tt_**1.5) ** 0.8 + 0.0006, n0, 3)
        MV.append(vv)
        MF.append(ff + o_)
        MT.append(tt)
        MR.append(np.full(len(vv), p0[1]))
        MCH.append(np.full(len(vv), ch))
        o_ += len(vv)
        note(len(vv), LTY if rk.random() < 0.85 else lt())
FT = []  # (root local, direction local, length, bone)
for sg, S in ((1, "L"), (-1, "R")):
    for k in range(7):
        u = k / 6
        FT.append(
            (
                np.array([lerp(0.225, 0.335, u) * sg, lerp(0.50, 0.16, u), lerp(0.375, 0.455, u)]),
                np.array([(0.55 + 0.25 * u) * sg, -0.80, 0.62 - 0.25 * u]),
                rng.uniform(0.24, 0.36) * (1 + 0.35 * u),
                f"brow_{S}",
            )
        )
    for k in range(9):
        u = rng.uniform(0, 1)
        FT.append(
            (
                np.array(
                    [rng.uniform(0.03, 0.13) * sg, lerp(0.86, 0.42, u), H.BOT(lerp(0.86, 0.42, u)) + 0.030]
                ),
                np.array([0.25 * sg, -0.75, -0.85 + 0.25 * u]),
                rng.uniform(0.20, 0.36),
                "chinfin_1",
            )
        )
fV = []
fF = []
fW = []
fT = []
fY = []
fR = []
fo_ = 0
for r0, d0, l0, bn in FT:
    p0 = world(r0)
    d0 = nrm(np.array([d0[0], -d0[1], d0[2]]))
    l0 *= U
    t = np.linspace(0, 1, 24)
    sd = nrm(np.cross(d0, [0, 0, 1.0]))
    up_ = np.cross(sd, d0)
    ph = rng.uniform(0, 6.28, 2)
    C = (
        p0
        + d0 * (l0 * t)[:, None]
        + sd * (0.07 * l0 * np.sin(ph[0] + 5.5 * t) * t)[:, None]
        + up_ * (0.09 * l0 * np.sin(ph[1] + 4.5 * t) * t)[:, None]
        + np.array([0, 1.0, 0]) * (0.25 * l0 * t**2)[:, None]
    )
    items = [
        B.lock(
            C[np.linspace(0, 23, 8 if LT else 14).astype(int)],
            rng.uniform(0.013, 0.019),
            up_,
            rng.uniform(0, 6),
            8 if LT else 12,
        )
    ]
    fy = (1 if rk.random() < 0.35 else 0) if bn.startswith("chin") else (2 if rk.random() < 0.5 else 0)
    for k in range(3 if LT else 9):
        q0 = (sd * rng.normal() + up_ * rng.normal()) * 0.010
        f0 = rng.normal(0, 0.05, 3) * l0
        tt_ = np.linspace(0, 1, 8 if LT else 12)
        items.append(
            tube(
                np.stack([np.interp(tt_, t, C[:, i_]) for i_ in range(3)], 1) * 1.0
                + q0 * (1 - tt_ * 0.6)[:, None]
                + f0 * (tt_**2)[:, None]
                + d0 * (rng.uniform(-0.1, 0.18) * l0 * tt_)[:, None],
                (0.0036 if not LT else 0.006) * (1 - tt_**1.5) ** 0.8 + 0.0005,
                up_,
                3,
            )
        )
    for vv, ff, t9 in items:
        fT.append(t9)
        fY.append(np.full(len(vv), fy))
        fR.append(np.full(len(vv), rk.normal()))
        fV.append(vv)
        fF.append(ff + fo_)
        fo_ += len(vv)
        fW.append(one(len(vv), bn))
addhair(
    "Tuft",
    np.vstack(fV),
    np.vstack(fF),
    (np.vstack([w[0] for w in fW]), np.vstack([w[1] for w in fW])),
    np.concatenate(fY),
    np.concatenate(fT),
    np.concatenate(fR),
    0.22,
)
mv, mf, mt, rs, ch = np.vstack(MV), np.vstack(MF), np.concatenate(MT), np.concatenate(MR), np.concatenate(MCH)
mw = wspine(rs)
for k, (p, b) in MC.items():
    s_ = ch == k
    p, b = np.array(p), np.array(b)
    t = np.clip(((mv[s_] - p) @ (b - p)) / ((b - p) @ (b - p)), 0, 0.9999) * 4
    W4 = {f"mane_{k}_{i+1}": np.clip(1 - np.abs(t - (i + 0.5)), 0, 1) + (1e-3) for i in range(4)}
    i4, w4 = pack(W4)
    r = mix((mw[0][s_], mw[1][s_]), (i4, w4), sstep(0.04, 0.30, mt[s_]))
    mw[0][s_] = r[0]
    mw[1][s_] = r[1]
addhair("Mane", mv, mf, mw, np.concatenate(MTY), mt, np.concatenate(MRN), 0.24)
# fins
fcol = lambda v, t: np.clip(
    K.mx(
        K.mx(K.ROSE, K.WHITE, sstep(0.0, 0.35, t + 0.10 * fbm(v, 3.0, 3))),
        K.RED,
        0.98 * sstep(0.40, 0.92, t + 0.28 * fbm(v, 3.0, 3)),
    )
    * (1 + 0.08 * fbm(v, 14.0, 2))[:, None],
    0,
    1,
)
ftt = lambda n, m: np.tile(np.tile(np.linspace(0, 1, m), n), 2)
k = 0.5 if LT else 1.0
fv, ff, fs = B.fin_ribbon(
    18.6,
    L - 0.05,
    1,
    lambda a: 0.10 + 0.20 * sstep(0, 0.5, a) + 0.55 * sstep(0.80, 1, a),
    int(620 * k),
    int(18 * k) + 3,
    3.2,
)
add(
    "Fin_tail_top",
    fv,
    ff,
    "Fin",
    wspine(np.clip(lerp(fs, fv[:, 1], 0.5), 0, L)),
    c=fcol(fv, ftt(int(620 * k), int(18 * k) + 3)),
)
fv, ff, fs = B.fin_ribbon(
    19.6,
    L - 0.05,
    -1,
    lambda a: 0.06 + 0.30 * sstep(0, 0.45, a) + 0.50 * sstep(0.80, 1, a),
    int(620 * k),
    int(18 * k) + 3,
    3.2,
)
add(
    "Fin_tail_bottom",
    fv,
    ff,
    "Fin",
    wspine(np.clip(lerp(fs, fv[:, 1], 0.5), 0, L)),
    c=fcol(fv, ftt(int(620 * k), int(18 * k) + 3)),
)
for nme, s0, ln, wd_ in VE:
    for S, sg in (("L", 1), ("R", -1)):
        vv, ff, sv, tv = B.veil(s0, sg, ln, wd_, n=int(110 * k), m=int(48 * k))
        n = len(vv)
        w = mix(
            mix(wspine(sv), one(n, f"{nme}_a_{S}"), sstep(0.03, 0.35, tv)),
            one(n, f"{nme}_b_{S}"),
            sstep(0.35, 0.70, tv),
        )
        add(f"Fin_{nme}_{S}", vv, ff, "Fin", w, c=fcol(vv, tv))
tv = sum(len(p["v"]) for p in P)
print("parts", len(P), "verts", tv, "bones", len(names), time.time() - T0)
pickle.dump(
    dict(
        parts=P,
        bones=bones,
        names=names,
        L=L,
        SC=SC,
        NB=NB,
        nneck=nneck,
        nsp=nsp,
        legs={k: dict(J=g["J"], fing=g["fing"]) for k, g in legs.items()},
    ),
    open(paths.shape(q), "wb"),
)
