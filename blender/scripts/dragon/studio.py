import bpy
import math
from mathutils import Vector


def reset():
    """an empty Blender file"""
    bpy.ops.wm.read_factory_settings(use_empty=True)


def clay_mat(c=(0.55, 0.55, 0.56), r=0.55):
    """plain grey clay"""
    m = bpy.data.materials.new("Clay")
    b = m.node_tree.nodes.get("Principled BSDF") if m.node_tree else None
    if b is None:
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*c, 1)
    b.inputs["Roughness"].default_value = r
    m.diffuse_color = (*c, 1)
    return m


def setup(w=960, h=640, spp=24, bg=(0.32, 0.34, 0.38)):
    """quick test lighting"""
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    s.cycles.samples = spp
    s.cycles.use_denoising = True
    s.cycles.max_bounces = 3
    s.render.resolution_x = w
    s.render.resolution_y = h
    s.render.resolution_percentage = 100
    s.render.threads_mode = "AUTO"
    s.view_settings.view_transform = "AgX"
    wd = bpy.data.worlds.new("W")
    s.world = wd
    try:
        wd.use_nodes = True
    except Exception:
        pass
    wd.node_tree.nodes["Background"].inputs[0].default_value = (*bg, 1)
    wd.node_tree.nodes["Background"].inputs[1].default_value = 0.38

    def sun(rot, e, a, c=(1, 1, 1)):
        l = bpy.data.lights.new("S", "SUN")
        l.energy = e
        l.angle = a
        l.color = c
        o = bpy.data.objects.new("S", l)
        o.rotation_euler = [math.radians(x) for x in rot]
        s.collection.objects.link(o)
        return o

    sun((48, 0, 62), 4.2, 0.06, (1, 0.96, 0.9))
    sun((75, 0, -140), 2.2, 0.3, (0.75, 0.85, 1))
    sun((60, 0, -20), 1.1, 0.6, (0.85, 0.9, 1))
    return s


def cam(target, direction, dist, fov=30, roll=0, ortho=None):
    """a camera that looks at a target from a direction"""
    s = bpy.context.scene
    c = bpy.data.cameras.new("C")
    o = bpy.data.objects.new("C", c)
    s.collection.objects.link(o)
    d = Vector(direction).normalized()
    o.location = Vector(target) + d * dist
    o.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    c.angle = math.radians(fov)
    c.clip_end = 1e5
    c.clip_start = dist * 0.001
    if ortho:
        c.type = "ORTHO"
        c.ortho_scale = ortho
    s.camera = o
    return o


def shot(path):
    """draws one picture"""
    s = bpy.context.scene
    s.render.filepath = path
    s.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(write_still=True)


def studio(w, h, spp, bg=(0.07, 0.08, 0.11)):
    """colour look: soft dark backdrop, big warm key, cool rim, faint fill"""
    s = setup(w, h, spp)
    s.cycles.max_bounces = 6
    s.cycles.transparent_max_bounces = 12
    nt = s.world.node_tree
    b = nt.nodes["Background"]
    lp = nt.nodes.new("ShaderNodeLightPath")
    g = nt.nodes.new("ShaderNodeTexGradient")
    m = nt.nodes.new("ShaderNodeMix")
    m.data_type = "RGBA"
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sp = nt.nodes.new("ShaderNodeSeparateXYZ")
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs[1].default_value = -0.6
    mr.inputs[2].default_value = 0.8
    nt.links.new(tc.outputs["Generated"], sp.inputs[0])
    nt.links.new(sp.outputs[2], mr.inputs[0])
    r = nt.nodes.new("ShaderNodeValToRGB")
    r.color_ramp.elements[0].color = (0.05, 0.05, 0.06, 1)
    r.color_ramp.elements[1].color = (0.62, 0.72, 0.92, 1)
    nt.links.new(mr.outputs[0], r.inputs[0])
    m.inputs[6].default_value = (1, 1, 1, 1)
    nt.links.new(lp.outputs["Is Camera Ray"], m.inputs[0])
    nt.links.new(r.outputs[0], m.inputs[6])
    m.inputs[7].default_value = (*bg, 1)
    nt.links.new(m.outputs[2], b.inputs[0])
    b.inputs[1].default_value = 1.0
    for o in [o for o in s.collection.objects if o.type == "LIGHT"]:
        bpy.data.objects.remove(o)

    def sun(rot, e, a, c):
        l = bpy.data.lights.new("S", "SUN")
        l.energy = e
        l.angle = a
        l.color = c
        o = bpy.data.objects.new("S", l)
        o.rotation_euler = [math.radians(x) for x in rot]
        s.collection.objects.link(o)

    sun((50, 0, 62), 2.7, 0.38, (1, 0.94, 0.86))
    sun((66, 0, -150), 2.6, 0.2, (0.68, 0.80, 1))
    s.view_settings.view_transform = "Khronos PBR Neutral"
    b.inputs[1].default_value = 0.55
    s.view_settings.exposure = 0.30
    return s
