"""Ground, bank, grass, sky light."""

import paths
from blender_tools import *
from world import *

ASH = paths.STONE


def sky():
    s = bpy.context.scene
    w = bpy.data.worlds.new("Sky")
    s.world = w
    t = NT(w)
    im = bpy.data.images.load(paths.SKY)
    im.colorspace_settings.name = "Linear Rec.709"
    e = t.n("TexEnvironment", image=im)
    b = t.n("Background", {0: e.outputs[0], 1: 1.0})
    t.n("OutputWorld", {0: b})
    w.cycles.sampling_method = "MANUAL"
    w.cycles.sample_map_resolution = 1024
    l = bpy.data.lights.new("Sun", "SUN")
    l.energy = float(SUN_E[0])
    l.color = tuple(SUN_E / SUN_E[0])
    l.angle = math.radians(0.9)
    o = bpy.data.objects.new("Sun", l)
    s.collection.objects.link(o)
    o.rotation_euler = Vector(-SUN).to_track_quat("-Z", "Y").to_euler()


def soil_mat():
    m, t = newmat("Soil")
    P = t.n("NewGeometry").outputs["Position"]
    mk = t.n("SeparateXYZ", {0: t.at("masks", "Vector")})
    d, p, _ = mk.outputs

    def box(f, sc, nc=True, rot=0):
        im = bpy.data.images.load(ASH + f, check_existing=True)
        if nc:
            im.colorspace_settings.name = "Non-Color"
        q = t.n(
            "TexImage",
            {0: t.n("Mapping", {0: P, 3: (sc,) * 3, 2: (rot, rot, rot)}).outputs[0]},
            image=im,
            projection="BOX",
            projection_blend=0.25,
        )
        return q.outputs[0]

    n1 = t.noise(P, 1.3, 6)
    n2 = t.noise(P, 9.0, 8, 0.6)
    n3 = t.noise(P, 60.0, 6, 0.65)
    soil = t.mix(n2, lin("#5a4630"), lin("#8f7753"))
    soil = t.mix(t.rng(n3, 0.35, 0.7), soil, lin("#a58f6b"))
    path = t.mix(n1, lin("#8a7050"), lin("#b39a74"))
    path = t.mix(t.rng(n3, 0.3, 0.75, 0, 0.6), path, lin("#6f5a41"))
    turf = t.mix(n2, lin("#26340f"), lin("#4a4a1c"))
    far = t.mix(t.noise(P, 0.5, 8, 0.6), lin("#4c7a1a"), lin("#78962c"))
    L = t.n("CameraData").outputs[1]
    turf = t.mix(t.rng(L, 60, 150), turf, far)
    c = t.mix(t.rng(p, 0.12, 0.36), path, turf)
    bank = t.mix(t.rng(n1, 0.4, 0.6), soil, lin("#4b3f30"))
    Z = t.n("SeparateXYZ", {0: P}).outputs[2]
    rock = t.mix(0.55, box("ashlar.png", 0.55, False), lin("#5b554b"), "MULTIPLY")
    bank = t.mix(t.rng(t.m("ADD", Z, t.m("MULTIPLY", n2, 0.5)), 0.45, 0.05), bank, rock)
    c = t.mix(t.rng(d, 0.02, 0.2), bank, c)
    wet = t.rng(t.m("ADD", Z, t.m("MULTIPLY", n2, 0.2)), 0.38, 0.12)
    c = t.mix(wet, c, t.mix(1.0, c, (0.42, 0.42, 0.40), "MULTIPLY"))
    c = t.mix(t.rng(Z, 0.12, -0.3, 0, 0.65), c, lin("#2c3315"))
    h = t.m("ADD", t.m("MULTIPLY", n2, 0.6), t.m("MULTIPLY", n3, 0.4))
    bp = t.n("Bump", {"Strength": 0.9, "Distance": 0.05, "Height": h})
    # what lies under water loses its light with depth
    b = t.n(
        "BsdfPrincipled",
        {
            "Base Color": c,
            "Roughness": t.m("SUBTRACT", 0.92, t.m("MULTIPLY", wet, 0.6)),
            "Normal": bp.outputs[0],
        },
    )
    t.out(under(t, b.outputs[0]))
    return m


SEA_IN = (0.0085, 0.062, 0.072)  # light coming back out of deep water (radiance under this sky)


def under(t, sh, k=0.55):
    """mixes any surface into the colour of deep water, by its depth below the sea"""
    Z = t.n("SeparateXYZ", {0: t.n("NewGeometry").outputs["Position"]}).outputs[2]
    dp = t.m("MAXIMUM", t.m("MULTIPLY", Z, -1.0), 0.0)
    f = t.m("SUBTRACT", 1.0, t.m("EXPONENT", t.m("MULTIPLY", dp, -k * 2.0)))
    return t.n(
        "MixShader", {0: f, 1: sh, 2: t.n("Emission", {0: (*SEA_IN, 1.0), 1: 1.0}).outputs[0]}
    ).outputs[0]


def terrain(q=1.0):
    na = int(2000 * q)
    a = np.radians(np.linspace(-180, 180, na))
    r = np.r_[0.02, np.geomspace(0.05, 900, int(950 * q))]
    R, A = np.meshgrid(r, a, indexing="ij")
    x = (K[0] - 0.6 + R * np.sin(A)).ravel()
    y = (K[1] - 3.0 + R * np.cos(A)).ravel()
    z = ground_v(x, y)
    m = masks_v(x, y)
    k = np.minimum(1, 1 / (1 + np.hypot(x, y) / 4000))
    o = mesh("Ground", np.c_[x, y, z], quads=grid_faces(len(r), na), mat=soil_mat())
    attr(o.data, "masks", m)
    return o


def grass_mat():
    m, t = newmat("Grass blades")
    s = t.n("SeparateXYZ", {0: t.at("g1", "Vector")}).outputs
    u, r, big = s[0], s[1], s[2]
    s2 = t.n("SeparateXYZ", {0: t.at("g2", "Vector")}).outputs
    dry, cl = s2[0], s2[1]
    a = t.mix(r, lin("#3f6a12"), lin("#6b9423"))
    a = t.mix(t.rng(cl, 0.2, 0.9, 0, 0.55), a, lin("#87a02e"))
    a = t.mix(t.rng(big, -0.35, 0.4, 0.35, 0), a, lin("#2f5a14"))
    tip = t.mix(r, lin("#a9bd45"), lin("#c9c65e"))
    a = t.mix(t.rng(u, 0.45, 1.05, 0, 0.62), a, tip)
    a = t.mix(t.rng(u, 0.55, 0, 0, 0.72), a, lin("#25350d"))
    a = t.mix(dry, a, t.mix(u, lin("#8c7a3f"), lin("#d0b878")))
    P = t.n("NewGeometry").outputs["Position"]
    b = t.n("BsdfPrincipled", {"Base Color": a, "Roughness": 0.42, "Specular IOR Level": 0.35})
    tr = t.n("BsdfTranslucent", {0: t.mix(1.0, a, (1.35, 1.3, 0.55), "MULTIPLY")})
    t.out(t.n("MixShader", {0: 0.42, 1: b.outputs[0], 2: tr.outputs[0]}).outputs[0])
    return m


def tuft(n=420, seed=8):
    """taller grass beside the place where he kneels, so the bank stays in his view"""
    g = np.random.default_rng(seed)
    az = np.radians(g.uniform(4, 36, n))
    r = g.uniform(0.75, 1.95, n)
    x = K[0] + np.sin(az) * r
    y = K[1] + np.cos(az) * r
    k = masks_v(x, y)[:, 0] > 0.04
    x, y, r = x[k], y[k], r[k]
    B = grass_make(np.c_[x, y, np.ones(len(x))])
    B[:, 3] = (0.26 + 0.36 * g.beta(1.6, 2.4, len(x))) * np.clip(1.25 - 0.2 * r, 0.7, 1.1)
    B[:, 4] *= 1.15
    return B


class Grass:
    def __init__(s, rho):
        s.B = np.vstack([grass_make(grass_seed(rho)), tuft()]).astype(np.float32)
        n = len(s.B)
        s.V = np.zeros((n * (2 * NJ + 1), 3), np.float32)
        s.W = np.zeros_like(s.V)
        q, tr = grass_faces(n)
        grass_pose(s.B, 0.0, s.V, s.W, True)
        s.o = mesh("Grass", s.V, q, tr, mat=grass_mat())
        me = s.o.data
        u = np.tile(np.r_[np.repeat(np.arange(NJ) / NJ, 2), 1.0], n)
        k = 2 * NJ + 1
        attr(me, "g1", np.c_[u, np.repeat(s.B[:, 7], k), np.repeat(s.B[:, 8], k)])
        attr(me, "g2", np.c_[np.repeat(s.B[:, 9], k), np.repeat(s.B[:, 11], k), u * 0])
        print("blades", n)

    def pose(s, t):
        grass_pose(s.B, t, s.V, s.W, True)
        setco(s.o.data, s.V)
        attr(s.o.data, "velocity", s.W)
