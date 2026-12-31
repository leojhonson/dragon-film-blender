"""The film scene, put together step by step. Steps 5, 6 and 7 all call the pieces below, so there is only one truth.

dragon()     the coloured dragon with its whole move, now wet, plus one soft lamp for the close-up
world()      sky, sun, ground, half a million blades of grass, sea and flying water
camera()     the eyes of a man who walks, breathes, looks and kneels
look()       everything about how the picture is drawn
pose(f)      moves grass, sea and water to picture number f (Blender moves the bones by itself)
"""

import paths
import os
import time
from world import *
from blender_tools import *
import dragon_move
import camera_path
import water_sim
import water_look

T0 = time.time()
DR = paths.BUILD + "dragon_film.blend"


def kicker():
    """a film lamp for the close-up: a soft white cloth high on the left that only makes the wet skin and the eye glint"""
    e = dragon_move.EYE
    l = bpy.data.lights.new("Kicker", "AREA")
    l.shape = "RECTANGLE"
    l.size = 2.2
    l.size_y = 1.1
    l.color = (1.0, 0.86, 0.70)
    l.diffuse_factor = 0.10
    l.specular_factor = 1.0
    l.transmission_factor = 0.0
    o = bpy.data.objects.new("Kicker", l)
    bpy.context.scene.collection.objects.link(o)
    q = e - dragon_move.U * 1.2 - dragon_move.Rr * 3.2 + np.array([0, 0, 3.4])
    o.location = q
    o.rotation_euler = (
        Vector(e + dragon_move.U * 4.0 - dragon_move.Rr * 0.4 - np.array([0, 0, 0.1]) - q)
        .to_track_quat("-Z", "Y")
        .to_euler()
    )
    c = bpy.data.collections.new("Wet dragon")
    [c.objects.link(x) for x in DO]
    o.light_linking.receiver_collection = c
    o.visible_camera = False
    return o


def dragon():
    """opens the coloured dragon, repairs its cheek plates, gives it the film move and makes it wet"""
    global DO, VT, KL
    bpy.ops.wm.open_mainfile(filepath=DR)
    for o in list(bpy.data.objects):
        if o.type in ("CAMERA", "LIGHT") or o.name == "bend_ring":
            bpy.data.objects.remove(o)
    ao = bpy.data.objects["Dragon_Rig"]
    p = bpy.data.objects.get("Dragon_Pearl")
    if p:
        bpy.data.objects.remove(p)
    D = dragon_move.data()
    import plate_fixes

    plate_fixes.plates(D)
    fr, J, H = dragon_move.key(ao, D)
    DO = [o for o in bpy.data.objects if o.type == "MESH"]
    VT = water_look.wet_dragon()
    KL = kicker()
    for m in bpy.data.materials:
        m["wet"] = 1
    return J, H


def world(q=1.0, rho=3500.0, house=True):
    """q: how fine the ground and sea are (1 = film). rho: blades of grass per square metre next to the path"""
    global S, G, W, HR
    import land
    import sea_look

    land.sky()
    land.terrain(max(0.6, q))
    G = land.Grass(rho)
    S = sea_look.Sea(q)
    W = water_look.Water()
    HR = None
    if house:
        import house as hs

        HR = hs.build()


def camera(J=None, H=None):
    """J, H: where the dragon's head is and where it looks, for every picture from second 11. The eyes follow it, a little late."""
    s = bpy.context.scene
    c = bpy.data.cameras.new("Camera")
    o = bpy.data.objects.new("Camera", c)
    s.collection.objects.link(o)
    s.camera = o
    c.angle = math.radians(65)
    c.clip_start = 0.03
    c.clip_end = 3e4
    P = camera_path.path() if J is None else camera_path.path(J[:, 0], -H[:, :, 1])
    d = camera_path.key(o, c, P)
    c.dof.use_dof = True
    c.dof.aperture_blades = 0
    s["focus"] = [float(x) for x in d]
    s.render.fps = FPS
    s.frame_start = 1
    s.frame_end = NF


def look():
    """how the picture is drawn: motion blur like a film camera, soft highlights, no fireflies"""
    s = bpy.context.scene
    r = s.render
    r.engine = "CYCLES"
    r.use_motion_blur = True
    r.motion_blur_shutter = 0.42
    s.view_settings.view_transform = "AgX"
    s.view_settings.look = "AgX - Medium High Contrast"
    s.view_settings.exposure = -0.6
    C = s.cycles
    C.max_bounces = 8
    C.diffuse_bounces = 2
    C.glossy_bounces = 4
    C.transmission_bounces = 6
    C.transparent_max_bounces = 160
    C.sample_clamp_indirect = 6.0
    C.sample_clamp_direct = 40.0
    C.caustics_reflective = False
    C.caustics_refractive = False
    C.use_denoising = True
    C.denoiser = "OPENIMAGEDENOISE"
    C.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    r.use_persistent_data = True


def build(q=1.0, rho=3500.0, house=True):
    """the whole film scene, ready to draw"""
    J, H = dragon()
    world(q, rho, house)
    camera(J, H)
    look()
    print("scene ready after %.0f s" % (time.time() - T0), flush=True)


def pose(f):
    """everything that is not a bone: the wind in the grass, the waves, the drops, the lamp and the focus"""
    s = bpy.context.scene
    t = f / FPS
    s.frame_set(f)
    G.pose(t)
    z = W.pose(f)
    S.pose(t, water_sim.ex_of(z) if z else None)
    for o in DO:
        o.hide_render = t < 11.6
    k = float(np.interp(t, [20.8, 23.2], [0, 1]))
    if KL:  # the lamp for the close-up fades in between seconds 20.8 and 23.2 (340 watts at full)
        KL.data.energy = 340 * k * k * (3 - 2 * k)
        KL.hide_render = k <= 0
    for v in VT:
        v.outputs[0].default_value = t
    d = max(0.4, s["focus"][f])
    c = s.camera.data
    c.dof.focus_distance = d
    c.dof.aperture_fstop = float(np.interp(d, [2.5, 5, 12], [2.8, 2.8, 4.0]))
    c.lens_unit = "FOV"


def settings(w, sm, thr=0.012):
    """w: picture width. sm: light samples per pixel. thr: a pixel stops early once its noise is below this"""
    s = bpy.context.scene
    g = gpu()
    s.render.resolution_x = w
    s.render.resolution_y = w * 9 // 16
    s.cycles.samples = sm
    s.cycles.adaptive_threshold = thr
    s.cycles.use_adaptive_sampling = True
    s.cycles.denoising_use_gpu = bool(g)
    return g


def shot(f, path):
    t = time.time()
    pose(f)
    a = time.time()
    s = bpy.context.scene
    s.render.filepath = path
    s.render.image_settings.file_format = "PNG"
    s.render.image_settings.color_depth = "8"
    bpy.ops.render.render(write_still=True)
    print("frame %d pose %.1f draw %.1f" % (f, a - t, time.time() - a), flush=True)
