"""Drawing the water that flies: every drop is a small ball of water, the finest spray is soft haze. Wet skin for the dragon."""

from blender_tools import *
from world import *
import water_sim
from land import under


def drop_mat():
    m, t = newmat("Drops")
    fr = t.n("Fresnel", {"IOR": 1.333})
    gl = t.n("BsdfGlossy", {0: (1, 1, 1, 1), "Roughness": 0.02})
    rf = t.n("BsdfRefraction", {0: (0.97, 0.99, 1, 1), "Roughness": 0.0, "IOR": 1.333})
    a = t.at("aer")
    wh = t.n("BsdfTranslucent", {0: (0.86, 0.90, 0.92, 1)})
    w2 = t.n("BsdfDiffuse", {0: (0.86, 0.90, 0.92, 1)})
    ww = t.n("MixShader", {0: 0.5, 1: wh.outputs[0], 2: w2.outputs[0]})
    c = t.n("MixShader", {0: fr.outputs[0], 1: rf.outputs[0], 2: gl.outputs[0]})
    b = t.n("MixShader", {0: a, 1: c.outputs[0], 2: ww.outputs[0]})
    sh = t.n("LightPath")
    tr = t.n("BsdfTransparent", {0: (0.85, 0.88, 0.9, 1)})
    t.out(t.n("MixShader", {0: sh.outputs["Is Shadow Ray"], 1: b.outputs[0], 2: tr.outputs[0]}).outputs[0])
    return m


def mist_mat():
    """a ball of haze: how much it hides follows the length of the way through it"""
    m, t = newmat("Mist")
    g = t.n("NewGeometry")
    d = t.n(
        "VectorMath", {0: g.outputs["Normal"], 1: g.outputs["Incoming"]}, operation="DOT_PRODUCT"
    ).outputs[1]
    c = t.m("ABSOLUTE", d)
    al = t.m("MULTIPLY", t.m("MULTIPLY", c, c), t.at("dens"))
    s = t.n("VectorMath", {0: g.outputs["Incoming"], 1: tuple(-SUN)}, operation="DOT_PRODUCT").outputs[1]
    ph = t.m("POWER", t.m("MAXIMUM", s, 0.0), 6.0)
    k = t.m("ADD", 0.55, t.m("MULTIPLY", ph, 2.2))
    e = t.n("Emission", {0: (0.62, 0.60, 0.60, 1), 1: k})
    tr = t.n("BsdfTransparent", {0: (1, 1, 1, 1)})
    lp = t.n("LightPath")
    al = t.m("MULTIPLY", al, t.m("SUBTRACT", 1.0, lp.outputs["Is Shadow Ray"]))
    t.out(t.n("MixShader", {0: al, 1: tr.outputs[0], 2: e.outputs[0]}).outputs[0])
    return m


class Points:
    def __init__(s, name, mat):
        s.p = bpy.data.pointclouds.new(name)
        s.p.materials.append(mat)
        s.o = bpy.data.objects.new(name, s.p)
        bpy.context.scene.collection.objects.link(s.o)

    def set(s, X, R, V=None, **at):
        p = s.p
        n = len(X)
        s.o.hide_render = n == 0
        if n == 0:
            return
        p.resize(n)
        p.points.foreach_set("co", np.asarray(X, np.float32).ravel())
        A = p.attributes

        def put(nm, ty, k, v):
            q = A.get(nm) or A.new(nm, ty, "POINT")
            q.data.foreach_set(k, np.asarray(v, np.float32).ravel())

        put("radius", "FLOAT", "value", R)
        if V is not None:
            put("velocity", "FLOAT_VECTOR", "vector", V)
        for k, v in at.items():
            put(k, "FLOAT", "value", v)
        p.update_tag()


class Water:
    def __init__(s):
        s.d = Points("Drops", drop_mat())
        s.m = Points("Mist", mist_mat())
        s.m.o.visible_diffuse = False
        s.m.o.visible_glossy = False
        s.d.o.visible_diffuse = False

    def pose(s, f):
        z = water_sim.load(f)
        if z is None:
            s.d.o.hide_render = s.m.o.hide_render = True
            return None
        X, V, R, A = [z[k].astype(np.float32) for k in "XVRA"]
        A = np.where(A > 99, A, A)
        a0 = A - 100 * (A > 99)
        h = np.modf(np.abs(X[:, 0] * 0 + R * 7919.7))[0]
        keep = X[:, 2] > -0.03
        s.d.set(
            X[keep],
            R[keep],
            V[keep],
            aer=np.where(A[keep] > 99, 0.62, np.clip((0.0034 - R[keep]) / 0.0030, 0.0, 0.35)),
        )
        # one drop in forty carries a puff of fine spray that slows down and spreads
        q = np.nonzero(keep & (a0 < 1.4) & (h < 0.12))[0]
        q = q[np.argsort(h[q])[:260]]
        a = a0[q]
        s.m.set(
            X[q] + np.array([WINDV[0], WINDV[1], 0.1]) * a[:, None] * 0.6,
            0.10 + 0.34 * np.sqrt(a + 0.02),
            V[q] * 0.5,
            dens=np.clip(0.045 * np.exp(-a * 1.7), 0, 1),
        )
        return z


def wet_dragon(k=0.30):
    """same dragon, now wet: darker, glossier, a clear water film with beads and little streams that run down"""
    vals = []
    for m in bpy.data.materials:
        if not m.node_tree or m.name in ("Ground",) or m.get("wet"):
            continue
        t = NT(m, False)
        N = t.t.nodes
        out = [n for n in N if n.bl_idname == "ShaderNodeOutputMaterial"]
        if not out:
            continue
        L = t.t.links
        hair = m.name.startswith("Hair")
        eye = m.name.startswith("Eye")
        for b in [n for n in N if n.bl_idname == "ShaderNodeBsdfPrincipled"]:
            if eye:
                b.inputs["Emission Strength"].default_value = 0.35
                continue
            c = b.inputs["Base Color"]
            f = (0.55, 0.53, 0.57) if hair else (0.60, 0.575, 0.57)
            if c.is_linked:
                s_ = c.links[0].from_socket
                L.new(t.mix(1.0, s_, f, "MULTIPLY"), c)
            r = b.inputs["Roughness"]
            if r.is_linked:
                L.new(t.m("MULTIPLY", r.links[0].from_socket, 0.72), r)
            else:
                r.default_value *= 0.62 if hair else 0.72
            b.inputs["Emission Strength"].default_value *= 0.6
            b.inputs["Coat Weight"].default_value = 0.75 if hair else 1.0
            b.inputs["Coat Roughness"].default_value = 0.09 if hair else 0.035
            b.inputs["Coat IOR"].default_value = 1.40
            if hair:
                continue
            has = any(n.bl_idname == "ShaderNodeAttribute" and n.attribute_name == "rest" for n in N)
            p = t.at("rest", "Vector") if has else t.n("TexCoord").outputs["Object"]
            T = t.n("Value")
            T.name = "time"
            vals.append(T)
            fl = t.n(
                "CombineXYZ",
                {1: t.m("MULTIPLY", T.outputs[0], -0.55), 2: t.m("MULTIPLY", T.outputs[0], 0.55)},
            ).outputs[0]
            q = t.n(
                "VectorMath",
                {0: t.n("VectorMath", {0: p, 1: fl}, operation="ADD").outputs[0], 1: (11.0, 3.4, 6.0)},
                operation="MULTIPLY",
            ).outputs[0]
            ri = t.rng(t.noise(q, 1.0, 4, 0.55, 0.6), 0.50, 0.60)
            be = t.n("TexVoronoi", {"Vector": p, "Scale": 34.0, "Randomness": 1.0}).outputs[0]
            be = t.rng(be, 0.30, 0.08)
            be2 = t.rng(t.n("TexVoronoi", {"Vector": p, "Scale": 85.0}).outputs[0], 0.30, 0.10, 0, 0.45)
            h = t.m("MAXIMUM", ri, t.m("MULTIPLY", t.m("MAXIMUM", be, be2), 0.75))
            bp = t.n("Bump", {"Strength": 1.0, "Distance": 0.020, "Height": h})
            nl = b.inputs["Normal"]
            if nl.is_linked:
                L.new(nl.links[0].from_socket, bp.inputs["Normal"])
            L.new(bp.outputs[0], b.inputs["Coat Normal"])
        s0 = out[0].inputs[0]
        s1 = s0.links[0].from_socket
        if m.name != "Eye surface":
            L.new(under(t, s1, k), s0)
        m["wet"] = 1
    return vals
