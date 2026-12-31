import bpy
import numpy as np
import math
from mathutils import Vector, Matrix


def grid_faces(nr, na):
    """the four-cornered faces of a grid with nr rows and na columns"""
    i = (np.arange(nr - 1)[:, None] * na + np.arange(na - 1)[None]).ravel()
    return np.stack([i, i + 1, i + na + 1, i + na], -1).astype(np.int32)


def mesh(name, v, quads=None, tris=None, smooth=True, mat=None, link=True):
    """makes a Blender mesh from plain arrays, quickly"""
    me = bpy.data.meshes.new(name)
    v = np.asarray(v, np.float32)
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", v.ravel())
    L = []
    ls = []
    o = 0
    for f, k in ((quads, 4), (tris, 3)):
        if f is None or len(f) == 0:
            continue
        L.append(np.asarray(f, np.int32).ravel())
        ls.append(o + np.arange(len(f), dtype=np.int32) * k)
        o += len(f) * k
    L = np.concatenate(L)
    ls = np.concatenate(ls)
    me.loops.add(len(L))
    me.loops.foreach_set("vertex_index", L)
    me.polygons.add(len(ls))
    me.polygons.foreach_set("loop_start", ls)
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.full(len(ls), smooth))
    if mat:
        me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    if link:
        bpy.context.scene.collection.objects.link(ob)
    return ob


def attr(me, n, a, kind=None):
    """puts a number on every point, which a material can read"""
    a = np.asarray(a, np.float32)
    kind = kind or ("FLOAT" if a.ndim == 1 else "FLOAT_VECTOR" if a.shape[1] == 3 else "FLOAT_COLOR")
    q = me.attributes.get(n) or me.attributes.new(n, kind, "POINT")
    q.data.foreach_set({"FLOAT": "value", "FLOAT_VECTOR": "vector", "FLOAT_COLOR": "color"}[kind], a.ravel())
    return q


def setco(me, v):
    """moves all points of a mesh at once"""
    me.vertices.foreach_set("co", np.ascontiguousarray(v, np.float32).ravel())
    me.update_tag()


class NT:
    """tiny node writer: n('Type',{input:value or socket},prop=value) -> node"""

    def __init__(s, m, clear=True):
        if getattr(m, "node_tree", None) is None:
            m.use_nodes = True
        s.t = m.node_tree
        if clear:
            s.t.nodes.clear()

    def n(s, ty, inp={}, **pr):
        q = s.t.nodes.new(ty if ty.startswith(("Shader", "NodeG", "Geometry")) else "ShaderNode" + ty)
        for a, b in pr.items():
            setattr(q, a, b)
        for a, b in inp.items():
            k = q.inputs[a]
            if hasattr(b, "is_output"):
                s.t.links.new(b, k)
            elif isinstance(b, bpy.types.Node):
                s.t.links.new(b.outputs[0], k)
            else:
                k.default_value = (
                    b
                    if not (isinstance(b, (tuple, list, np.ndarray)) and len(b) == 3 and k.type == "RGBA")
                    else (*b, 1.0)
                )
        return q

    def m(s, op, a, b=0.0, c=0.0, clamp=False):
        return s.n(
            "Math",
            {0: a, 1: b, 2: c} if op in ("MULTIPLY_ADD", "SMOOTH_MIN", "SMOOTH_MAX") else {0: a, 1: b},
            operation=op,
            use_clamp=clamp,
        ).outputs[0]

    def mix(s, f, a, b, mode="MIX"):
        q = s.t.nodes.new("ShaderNodeMix")
        q.data_type = "RGBA"
        q.blend_type = mode
        q.clamp_factor = True
        for k, v in ((0, f), (6, a), (7, b)):
            if hasattr(v, "is_output"):
                s.t.links.new(v, q.inputs[k])
            else:
                q.inputs[k].default_value = v if k == 0 else (*v[:3], 1.0)
        return q.outputs[2]

    def ramp(s, x, st, interp="LINEAR"):
        q = s.n("ValToRGB", {0: x})
        e = q.color_ramp.elements
        q.color_ramp.interpolation = interp
        e[0].position = st[0][0]
        e[0].color = (*st[0][1], 1)
        e[1].position = st[-1][0]
        e[1].color = (*st[-1][1], 1)
        for p, c in st[1:-1]:
            e.new(p).color = (*c, 1)
        return q.outputs[0]

    def rng(s, x, a, b, c=0.0, d=1.0, smooth=True):
        q = s.n("MapRange", {0: x, 1: a, 2: b, 3: c, 4: d})
        q.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"
        return q.outputs[0]

    def at(s, name, o="Fac"):
        return s.n("Attribute", attribute_name=name).outputs[o]

    def noise(s, v, sc, det=4, ro=0.55, dist=0.0, o=0):
        return s.n(
            "TexNoise", {"Vector": v, "Scale": sc, "Detail": det, "Roughness": ro, "Distortion": dist}
        ).outputs[o]

    def out(s, sh, disp=None):
        o = s.n("OutputMaterial", {0: sh})
        return o


def newmat(n):
    """an empty material"""
    m = bpy.data.materials.new(n)
    return m, NT(m)


def lin(h):
    """a hex colour as Blender wants it (linear light)"""
    h = h.lstrip("#")
    c = np.array([int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)])
    return tuple(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))


def gpu():
    """finds the graphics card and switches it on. Returns None when there is none"""
    c = bpy.context.scene.cycles
    p = bpy.context.preferences.addons["cycles"].preferences
    for k in ("OPTIX", "CUDA"):
        try:
            p.compute_device_type = k
            p.get_devices()
            d = [x for x in p.devices if x.type == k]
            if d:
                for x in p.devices:
                    x.use = x.type == k
                c.device = "GPU"
                print("drawing on", k, [x.name for x in d], flush=True)
                return k
        except Exception as e:
            pass
    c.device = "CPU"
    return False
