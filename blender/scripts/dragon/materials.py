"""Materials. The light file uses only what glTF can carry; the film file adds skin light-scatter, fine bumps and a real cornea."""

import bpy
import paths

O = paths.TEX
#        rough metal coat coat_rough  subsurface emission(strength)
M = dict(
    Scales=(0.40, 0, 0.35, 0.22, 0.10, 0),
    Skin=(0.46, 0, 0.15, 0.25, 0.16, 0),
    Plate=(0.36, 0, 0.35, 0.18, 0.14, 0),
    Horn=(0.50, 0, 0.10, 0.3, 0.05, 0),
    Claw=(0.20, 0, 0.6, 0.1, 0, 0),
    Tooth=(0.24, 0, 0.6, 0.08, 0.15, 0),
    Tongue=(0.30, 0, 0.9, 0.08, 0.25, 0),
    Eye=(0.32, 0, 1.0, 0.02, 0, 1),
    Pearl=(0.14, 0, 1.0, 0.03, 0.35, 1),
    Whisker=(0.34, 0, 0.3, 0.2, 0.12, 0),
    Fin=(0.42, 0, 0.25, 0.2, 0.25, 0),
    Hair_White=(0.42, 0, 0, 0.3, 0, 0),
    Hair_Orange=(0.36, 0, 0, 0.3, 0, 0.10),
    Hair_Purple=(0.32, 0, 0, 0.3, 0, 1.0),
)
NAMES = dict(
    Scales="Body scales",
    Skin="White skin",
    Plate="Plates",
    Horn="Horns",
    Claw="Claws",
    Tooth="Teeth",
    Tongue="Tongue",
    Eye="Eyes",
    Cornea="Eye surface",
    Pearl="Pearl",
    Whisker="Whiskers",
    Fin="Fins",
    Hair_White="Hair white",
    Hair_Orange="Hair orange",
    Hair_Purple="Hair neon purple",
)


def img(n, f, data=False):
    i = bpy.data.images.load(O + f, check_existing=True)
    i.name = n
    i.colorspace_settings.name = "Non-Color" if data else "sRGB"
    i.pack()
    return i


def make(k, film, white=False):
    """white=True: a plain white stand-in with the right name. Step 4 calls this again and paints over it."""
    m = bpy.data.materials.get(NAMES[k])
    if m and white:
        return m
    m = m or bpy.data.materials.new(NAMES[k])
    if m.node_tree is None:
        m.use_nodes = True
    if white:
        i = m.node_tree.nodes["Principled BSDF"].inputs
        i["Base Color"].default_value = (0.8, 0.8, 0.8, 1)
        i["Roughness"].default_value = 0.6
        return m
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1)
    nt = m.node_tree
    N, Lk = nt.nodes, nt.links
    b = N["Principled BSDF"]
    I = b.inputs
    new = lambda t, **a: [[setattr(n, x, y) for x, y in a.items()], n][1] if (n := N.new(t)) else n
    if k == "Cornea":
        out = N["Material Output"]
        g = N.new("ShaderNodeBsdfGlossy")
        g.inputs["Roughness"].default_value = 0.02
        t = N.new("ShaderNodeBsdfTransparent")
        fr = N.new("ShaderNodeFresnel")
        fr.inputs["IOR"].default_value = 1.45
        x = N.new("ShaderNodeMixShader")
        Lk.new(fr.outputs[0], x.inputs[0])
        Lk.new(t.outputs[0], x.inputs[1])
        Lk.new(g.outputs[0], x.inputs[2])
        Lk.new(x.outputs[0], out.inputs["Surface"])
        N.remove(b)
        m.surface_render_method = "BLENDED"
        m.diffuse_color = (1, 1, 1, 0.1)
        return m
    r, me, co, cr, ss, em = M[k]
    I["Roughness"].default_value = r
    I["Metallic"].default_value = me
    I["Coat Weight"].default_value = co
    I["Coat Roughness"].default_value = cr

    def tex(n, f, d=False):
        t = N.new("ShaderNodeTexImage")
        t.image = img(n, f, d)
        return t

    if k in ("Scales", "Eye"):
        t = tex(
            k + " colour",
            "body_color_%s.jpg" % ("film" if film else "light") if k == "Scales" else "eye_color.png",
        )
        src = t.outputs[0]
    else:
        a = N.new("ShaderNodeVertexColor")
        a.layer_name = "Color"
        src = a.outputs[0]
    Lk.new(src, I["Base Color"])
    if k == "Eye":
        t = tex("Eye glow", "eye_glow.png")
        Lk.new(t.outputs[0], I["Emission Color"])
        I["Emission Strength"].default_value = 0.8
        if film:
            I["Coat Weight"].default_value = 0.0
        else:
            t = tex("Eye relief", "eye_normal.png", True)
            n = N.new("ShaderNodeNormalMap")
            n.inputs["Strength"].default_value = 0.45 if k == "Scales" else 1.0
            Lk.new(t.outputs[0], n.inputs["Color"])
            Lk.new(n.outputs[0], I["Normal"])
    if k == "Scales":
        t = tex("Scales roughness", "body_rough_%s.jpg" % ("film" if film else "light"), True)
        s = N.new("ShaderNodeSeparateColor")
        Lk.new(t.outputs[0], s.inputs[0])
        Lk.new(s.outputs[1], I["Roughness"])
        Lk.new(s.outputs[2], I["Metallic"])
        if not film:
            t = tex("Scales relief", "body_normal_light.jpg", True)
            n = N.new("ShaderNodeNormalMap")
            n.inputs["Strength"].default_value = 0.45 if k == "Scales" else 1.0
            Lk.new(t.outputs[0], n.inputs["Color"])
            Lk.new(n.outputs[0], I["Normal"])
    if k == "Hair_Purple":
        I["Emission Color"].default_value = (0.32, 0.006, 1, 1)
        I["Emission Strength"].default_value = 0.22
    if k == "Hair_Orange":
        I["Emission Color"].default_value = (1, 0.14, 0.0, 1)
        I["Emission Strength"].default_value = 0.05
    if k == "Pearl":
        I["Emission Color"].default_value = (0.75, 0.45, 1, 1)
        I["Emission Strength"].default_value = 0.18
    if film:
        if ss:
            I["Subsurface Weight"].default_value = ss
            I["Subsurface Radius"].default_value = (1, 0.35, 0.25)
            I["Subsurface Scale"].default_value = 0.035
        if k in ("Hair_Purple", "Whisker", "Pearl") and k != "Pearl":
            if k == "Hair_Purple":
                Lk.new(src, I["Emission Color"])
                I["Emission Strength"].default_value = 0.28
        if k in ("Skin", "Plate", "Horn", "Scales"):  # pores and fine grain, fixed to the rest shape
            c = N.new("ShaderNodeTexCoord")
            mp = N.new("ShaderNodeAttribute")
            mp.attribute_name = "rest"
            n1 = N.new("ShaderNodeTexNoise")
            n1.inputs["Scale"].default_value = 55 if k != "Scales" else 38
            n1.inputs["Detail"].default_value = 5
            Lk.new(mp.outputs["Vector"], n1.inputs["Vector"])
            v = N.new("ShaderNodeTexVoronoi")
            v.inputs["Scale"].default_value = 95
            Lk.new(mp.outputs["Vector"], v.inputs["Vector"])
            N.remove(c)
            ad = N.new("ShaderNodeMath")
            ad.operation = "MULTIPLY_ADD"
            ad.inputs[1].default_value = 0.5
            Lk.new(v.outputs["Distance"], ad.inputs[0])
            Lk.new(n1.outputs[0], ad.inputs[2])
            bp = N.new("ShaderNodeBump")
            bp.inputs["Strength"].default_value = 0.22
            bp.inputs["Distance"].default_value = 0.006
            Lk.new(ad.outputs[0], bp.inputs["Height"])
            Lk.new(bp.outputs[0], I["Normal"])
        if k == "Skin":
            w = N.new("ShaderNodeAttribute")
            w.attribute_name = "wet"
            mr = N.new("ShaderNodeMapRange")
            mr.inputs["To Min"].default_value = r
            mr.inputs["To Max"].default_value = 0.12
            Lk.new(w.outputs["Fac"], mr.inputs["Value"])
            Lk.new(mr.outputs[0], I["Roughness"])
        if k == "Fin":  # light shines through the fins
            out = N["Material Output"]
            t = N.new("ShaderNodeBsdfTranslucent")
            Lk.new(src, t.inputs["Color"])
            x = N.new("ShaderNodeMixShader")
            x.inputs[0].default_value = 0.35
            Lk.new(b.outputs[0], x.inputs[1])
            Lk.new(t.outputs[0], x.inputs[2])
            Lk.new(x.outputs[0], out.inputs["Surface"])
    m.use_backface_culling = False
    return m
