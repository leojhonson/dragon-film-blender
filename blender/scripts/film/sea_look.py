import paths
from blender_tools import *
from sea import *
from land import SEA_IN


def sea_mat():
    """deep green-blue water: a smooth mirror whose roughness grows with the waves you cannot see, light in the thin crests, and lace-like foam"""
    m, t = newmat("Sea")
    P = t.n("NewGeometry").outputs["Position"]
    L = t.n("CameraData").outputs[1]
    N = t.at("nrm", "Vector")
    fine = t.m("MULTIPLY", t.rng(L, 30, 3), 0.010)
    T = t.n("Value")
    T.label = "time"
    T.name = "time"
    w = t.n(
        "TexNoise", {"Vector": P, "W": T.outputs[0], "Scale": 26.0, "Detail": 3.0}, noise_dimensions="4D"
    ).outputs[0]
    N = t.n("Bump", {"Strength": 1.0, "Distance": fine, "Height": w, "Normal": N}).outputs[0]
    r = t.at("rough")
    fr = t.n("Fresnel", {"IOR": 1.333, "Normal": N})
    gl = t.n("BsdfGlossy", {0: (1, 1, 1, 1), "Roughness": r, "Normal": N})
    d = t.at("depth")
    rf = t.n("BsdfRefraction", {0: (0.96, 0.99, 0.99, 1), "Roughness": 0.0, "IOR": 1.333, "Normal": N})
    em = t.n("Emission", {0: (*SEA_IN, 1.0), 1: 1.0})
    crest = t.at("crest")
    lit = t.n("Emission", {0: (0.012, 0.105, 0.095, 1.0), 1: crest})
    body = t.n("AddShader", {0: em.outputs[0], 1: lit.outputs[0]})
    deep = t.rng(L, 40, 60)
    inner = t.n("MixShader", {0: deep, 1: rf.outputs[0], 2: body.outputs[0]})
    # rays that only carry light through the surface see it as clear, so the ground below is lit
    sh = t.n("LightPath")
    water = t.n("MixShader", {0: fr.outputs[0], 1: inner.outputs[0], 2: gl.outputs[0]})
    # foam: a threshold picture, so more foam opens more lace and never a grey film
    fo = t.at("foam")
    fp = t.at("fpos", "Vector")
    v1 = t.n(
        "TexVoronoi",
        {
            "Vector": t.n(
                "VectorMath",
                {0: fp, 1: t.n("TexNoise", {"Vector": fp, "Scale": 1.6, "Detail": 3.0}).outputs[1]},
                operation="ADD",
            ).outputs[0],
            "Scale": 2.6,
        },
        feature="DISTANCE_TO_EDGE",
    ).outputs[0]
    v2 = t.n(
        "TexVoronoi",
        {
            "Vector": t.n(
                "VectorMath",
                {0: fp, 1: t.n("TexNoise", {"Vector": fp, "Scale": 5.0, "Detail": 3.0}).outputs[1]},
                operation="ADD",
            ).outputs[0],
            "Scale": 8.0,
        },
        feature="DISTANCE_TO_EDGE",
    ).outputs[0]
    bub = t.noise(fp, 55.0, 5, 0.7)
    lace = t.m(
        "SUBTRACT",
        1.0,
        t.m("MINIMUM", t.m("MULTIPLY", t.m("MINIMUM", t.m("MULTIPLY", v1, 0.62), v2), 5.5), 1.0),
    )
    th = t.m("ADD", t.m("MULTIPLY", lace, 0.62), t.m("MULTIPLY", bub, 0.55))
    a = t.rng(t.m("ADD", fo, th), 0.86, 1.22)
    a = t.m("MULTIPLY", a, t.rng(fo, 0.015, 0.10))
    fb_ = t.n("Bump", {"Strength": 0.8, "Distance": 0.03, "Height": a})
    wh = t.n(
        "BsdfPrincipled",
        {
            "Base Color": (0.92, 0.83, 0.73, 1),
            "Roughness": 0.55,
            "Normal": fb_.outputs[0],
            "Subsurface Weight": 0.3,
            "Subsurface Scale": 0.05,
        },
    )
    full = t.n("MixShader", {0: t.m("MULTIPLY", a, 0.93), 1: water.outputs[0], 2: wh.outputs[0]})
    inc = t.n(
        "SeparateXYZ",
        {
            0: t.n(
                "VectorMath",
                {0: t.n("NewGeometry").outputs["Incoming"], 1: (-1, -1, -1)},
                operation="MULTIPLY",
            ).outputs[0]
        },
    ).outputs
    hv = t.n("CombineXYZ", {0: inc[0], 1: inc[1], 2: 0.012}).outputs[0]
    hz = t.n(
        "Emission",
        {
            0: t.n(
                "TexEnvironment",
                {0: hv},
                image=bpy.data.images.load(paths.SKY, check_existing=True),
            ).outputs[0],
            1: 0.96,
        },
    )
    full = t.n(
        "MixShader",
        {
            0: t.m("SUBTRACT", 1.0, t.m("EXPONENT", t.m("MULTIPLY", L, -1 / 2600.0))),
            1: full.outputs[0],
            2: hz.outputs[0],
        },
    )
    clear = t.n("BsdfTransparent", {0: (0.80, 0.93, 0.93, 1)})
    sh_ = t.n(
        "MixShader",
        {0: t.m("MAXIMUM", sh.outputs["Is Shadow Ray"], 0.0), 1: full.outputs[0], 2: clear.outputs[0]},
    )
    t.out(sh_.outputs[0])
    return m


HAZE = (0.42, 0.36, 0.31)


class Sea:
    """the sea in Blender. pose(t) moves it to time t"""

    def __init__(s, q=1.0):
        s.oc = Ocean()
        s.g = SeaGrid(q)
        g = s.g
        s.o = mesh("Sea", np.c_[g.X, g.Y, 0 * g.X], quads=g.f, mat=sea_mat())
        attr(s.o.data, "depth", np.maximum(0, -ground_v(g.X, g.Y)))
        s.o.visible_diffuse = False

    def pose(s, t, ex=None):
        g = s.g
        O = g.make(s.oc, t)
        x = g.X + O[:, 0]
        y = g.Y + O[:, 1]
        z = O[:, 2] - g.curv
        sx, sy = O[:, 3].copy(), O[:, 4].copy()
        foam = np.zeros(len(x), np.float32)
        lift = 0
        foam += 0.22 * np.clip((-O[:, 6] - 0.62) * 3, 0, 1)
        near = np.exp(-np.maximum(g.d, 0) / 0.25)
        foam += near * 0.30 * (0.5 + 0.5 * np.sin(t * 1.1 + g.Y * 0.8))  # the edge breathes
        if ex is not None:
            e = ex(g.X, g.Y, t)
            z = z + e[0]
            sx += e[1]
            sy += e[2]
            foam += e[3]
        n = np.stack([-sx, -sy, np.ones_like(sx)], -1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        me = s.o.data
        setco(me, np.c_[x, y, z])
        attr(me, "nrm", n)
        attr(
            me,
            "rough",
            (
                np.sqrt(np.clip(2 * O[:, 5], 0.0004, 0.3)) ** 0.5 * 0.62
                if False
                else np.clip((2 * O[:, 5]) ** 0.5, 0.02, 0.42)
            ),
        )
        attr(me, "foam", foam)
        attr(me, "fpos", np.c_[g.X, g.Y, 0 * x])
        attr(me, "crest", np.clip(O[:, 2] * 2.2, 0, 1) * np.clip((np.hypot(sx, sy) - 0.05) * 3, 0, 1))
        s.o.active_material.node_tree.nodes["time"].outputs[0].default_value = t * 0.9
