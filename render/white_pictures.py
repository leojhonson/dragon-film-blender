"""The white pictures in media/white: what the models look like in Blender before any colour.

    python render/white_pictures.py dragon     needs build/dragon_film_white.blend (step 3)
    python render/white_pictures.py skeleton   the bones, laid over the pictures above
    python render/white_pictures.py weights    how strongly the skin listens to three of the bones
    python render/white_pictures.py wires      the edges of the mesh on the head
    python render/white_pictures.py house      needs assets/props/stone_house.blend (step 2)
    python render/white_pictures.py scene      land, house, sea and dragon together in plain white

They use Blender's own Workbench, the drawing engine behind the normal solid view.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../blender/scripts"))
import paths
import bpy
import cv2
import math
import numpy as np
from mathutils import Vector

OUT = paths.ROOT + "media/white/"
os.makedirs(OUT, exist_ok=True)
HEAD = (
    "Dragon_Head",
    "Dragon_Plates",
    "Dragon_Horns",
    "Dragon_Teeth",
    "Dragon_Eyes",
    "Dragon_Tongue",
    "Dragon_Whiskers",
    "Dragon_Pearl",
)


def solid(w, h, wire=False):
    """the look of the normal solid view: white clay, grey background, dark lines in the creases"""
    s = bpy.context.scene
    s.render.engine = "BLENDER_WORKBENCH"
    s.render.resolution_x, s.render.resolution_y = w, h
    s.render.resolution_percentage = 100
    s.display.render_aa = "8"
    d = s.display.shading
    d.light = "STUDIO"
    d.color_type = "SINGLE"
    d.single_color = (0.86, 0.86, 0.86)
    d.show_cavity = True
    d.cavity_type = "BOTH"
    d.show_shadows = True
    d.shadow_intensity = 0.35
    if s.world is None:
        s.world = bpy.data.worlds.new("Grey")
    s.world.color = (0.052, 0.052, 0.052)
    s.view_settings.view_transform = "Standard"
    s.view_settings.look = "None"
    s.view_settings.exposure = 0
    s.render.film_transparent = False
    s.render.use_motion_blur = False
    return s


def eye(target, direction, dist, fov=30):
    s = bpy.context.scene
    c = bpy.data.cameras.new("See")
    o = bpy.data.objects.new("See", c)
    s.collection.objects.link(o)
    d = Vector(direction).normalized()
    o.location = Vector(target) + d * dist
    o.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    c.angle = math.radians(fov)
    c.clip_start, c.clip_end = dist * 0.01, 1e4
    s.camera = o


def shot(name):
    s = bpy.context.scene
    s.render.image_settings.file_format = "JPEG"
    s.render.image_settings.quality = 92
    s.render.filepath = OUT + name + ".jpg"
    bpy.ops.render.render(write_still=True)


def over(skin, bones):
    """lays the orange bones over a faded picture of the skin taken from the same place"""
    a, b = cv2.imread(OUT + skin + ".jpg").astype(np.float32), cv2.imread(OUT + bones + ".jpg").astype(
        np.float32
    )
    m = np.clip((b[..., 2:] - b[..., :1] - 20) / 40, 0, 1)  # orange: much more red than blue
    cv2.imwrite(
        OUT + bones + ".jpg",
        ((a * 0.55 + 24) * (1 - m) + b * m).astype(np.uint8),
        [cv2.IMWRITE_JPEG_QUALITY, 92],
    )


def only(names):
    for o in bpy.data.objects:
        if o.type == "MESH" and o.name.startswith("Dragon_"):
            o.hide_render = names is not None and o.name not in names


def bones(ao):
    """draws every bone as the usual long diamond, as one orange mesh"""
    V, F = [], []
    for pb in ao.pose.bones:
        if pb.name.startswith(("bend", "grip")) or pb.name == "root":
            continue
        a, b = np.array(pb.head), np.array(pb.tail)
        d = b - a
        l = np.linalg.norm(d)
        d /= l
        u = np.cross(d, [0.3, 0.9, 0.2])
        u /= np.linalg.norm(u)
        w = np.cross(d, u)
        r = min(0.09, 0.16 * l)
        m = a + d * l * 0.2
        o = len(V)
        V += [a, m + u * r, m + w * r, m - u * r, m - w * r, b]
        F += [(o, o + 1, o + 2), (o, o + 2, o + 3), (o, o + 3, o + 4), (o, o + 4, o + 1)]
        F += [(o + 5, o + 2, o + 1), (o + 5, o + 3, o + 2), (o + 5, o + 4, o + 3), (o + 5, o + 1, o + 4)]
    me = bpy.data.meshes.new("Bones drawn")
    me.from_pydata([tuple(v) for v in V], [], F)
    m = bpy.data.materials.new("Bone orange")
    m.diffuse_color = (0.95, 0.35, 0.05, 1)
    me.materials.append(m)
    ob = bpy.data.objects.new("Bones drawn", me)
    ob.color = (0.95, 0.35, 0.05, 1)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def wire(names, part=1.0, thick=0.004):
    """the real edges of the mesh, as thin tubes"""
    for n in names:
        o = bpy.data.objects.get(n)
        if o:
            m = o.modifiers.new("Wire", "WIREFRAME")
            m.thickness = thick
            m.use_replace = True
            m.use_even_offset = False  # "even" throws long spikes where faces are very thin


def open_dragon(clip="Reference_pose", frame=1, quality="film"):
    bpy.ops.wm.open_mainfile(filepath=f"{paths.BUILD}dragon_{quality}_white.blend")
    ao = bpy.data.objects["Dragon_Rig"]
    ao.animation_data.action = bpy.data.actions[clip]
    bpy.context.scene.frame_set(frame)
    return ao


def dragon():
    ao = open_dragon()
    solid(1400, 1700)
    eye((-0.35, 0, -0.05), (0.25, -1, 0.10), 40, 21.5)
    shot("dragon_front")
    hm = ao.matrix_world @ ao.pose.bones["head"].matrix
    solid(1600, 1200)
    eye(hm @ Vector((0, 0.30, 0.02)), (0.62, -1, 0.12), 6.6, 28)
    shot("dragon_face")
    ao.animation_data.action = bpy.data.actions["Fly"]
    bpy.context.scene.frame_set(30)
    solid(1800, 1100)
    eye((0, 10.2, -0.2), (1, -0.6, 0.40), 44, 34)
    shot("dragon_flying")
    # the parts, one group at a time, in the rest pose of the head
    ao.animation_data.action = bpy.data.actions["Roar"]
    bpy.context.scene.frame_set(30)
    hm = ao.matrix_world @ ao.pose.bones["head"].matrix
    solid(1600, 1200)
    eye(hm @ Vector((0, 0.35, -0.05)), (0.75, -1, 0.10), 6.6, 28)
    shot("dragon_roar")


def skeleton():
    """the bones, laid over the white pictures (draw "dragon" first)"""
    ao = open_dragon()
    hm = ao.matrix_world @ ao.pose.bones["head"].matrix
    bones(ao)
    only(())
    s = solid(1400, 1700)
    s.display.shading.color_type = "OBJECT"
    eye((-0.35, 0, -0.05), (0.25, -1, 0.10), 40, 21.5)
    shot("dragon_bones")
    solid(1600, 1200).display.shading.color_type = "OBJECT"
    eye(hm @ Vector((0, 0.30, 0.02)), (0.62, -1, 0.12), 6.6, 28)
    shot("dragon_face_bones")
    over("dragon_front", "dragon_bones")
    over("dragon_face", "dragon_face_bones")


def weights():
    """how strongly the skin listens to one bone: blue nothing, green half, red fully"""
    ao = open_dragon()
    o = bpy.data.objects["Dragon_Body"]
    me = o.data
    n = len(me.vertices)
    w = np.zeros(n)
    keep = {
        o.vertex_groups[f"neck_{i:02d}"].index: k
        for i, k in ((4, 1.0), (8, 1.0), (12, 1.0))
        if f"neck_{i:02d}" in o.vertex_groups
    }
    for v in me.vertices:
        for g in v.groups:
            if g.group in keep:
                w[v.index] = max(w[v.index], g.weight)
    x = np.clip(w / 0.75, 0, 1)
    c = np.stack([np.clip(2 * x - 1, 0, 1), 1 - np.abs(2 * x - 1), np.clip(1 - 2 * x, 0, 1), np.ones(n)], 1)
    a = me.color_attributes.new("Weight", "FLOAT_COLOR", "POINT")
    a.data.foreach_set("color", c.astype(np.float32).ravel())
    me.color_attributes.active_color = a
    only(("Dragon_Body",))
    s = solid(1400, 1700)
    s.display.shading.color_type = "VERTEX"
    eye((-0.35, 0, -0.05), (0.25, -1, 0.10), 40, 21.5)
    shot("dragon_weights")


def wires():
    """the light dragon, because the edges of the film dragon are too fine to see (run steps 1 and 3 with "light" first)"""
    ao = open_dragon(quality="light")
    hm = ao.matrix_world @ ao.pose.bones["head"].matrix
    only(("Dragon_Head", "Dragon_Horns", "Dragon_Plates", "Dragon_Eyes"))
    wire(("Dragon_Head", "Dragon_Horns", "Dragon_Plates", "Dragon_Eyes"), thick=0.0016)
    solid(1600, 1200)
    eye(hm @ Vector((0, 0.36, 0.12)), (0.75, -1, 0.15), 5.2, 28)
    shot("dragon_wire")


def house():
    bpy.ops.wm.open_mainfile(filepath=paths.ASSETS + "props/stone_house.blend")
    bpy.context.scene.frame_set(1)
    solid(1800, 1200)
    eye((0, 0, 1.9), (-0.55, -1, 0.28), 13.5, 38)
    shot("house_front")
    eye((0.2, 0, 1.9), (0.75, 1, 0.35), 13.5, 38)
    shot("house_back")
    eye((-0.8, -2.0, 1.25), (-0.35, -1, 0.10), 4.2, 42)
    shot("house_stones")


def scene():
    import film_scene as film
    import water_sim

    film.build(0.6, 1600.0)
    for f in (1, 346, 440, 594):
        if os.path.exists(f"{OUT}scene_{f:04d}.jpg"):
            continue  # delete a picture to draw it again
        if f < water_sim.F0 or water_sim.load(f):
            film.pose(f)
            film.W.m.o.hide_render = True  # balls of haze: only Cycles can draw them as haze
            d = solid(1920, 1080).display.shading
            d.show_shadows = False  # thousands of drops confuse the quick shadows of the solid view
            d.cavity_type = "WORLD" if f < 400 else "SCREEN"
            shot(f"scene_{f:04d}")


if __name__ == "__main__":
    for w in paths.args("dragon"):
        {
            "dragon": dragon,
            "skeleton": skeleton,
            "weights": weights,
            "wires": wires,
            "house": house,
            "scene": scene,
        }[w]()
