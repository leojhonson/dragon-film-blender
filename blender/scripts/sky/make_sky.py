"""The evening sky, made by our own cloud program and turned into the picture Blender uses as its world.

    python blender/scripts/sky/make_sky.py            compiles sky.cpp, draws the clouds (long: it uses every core), saves the sky
    python blender/scripts/sky/make_sky.py 2048 1024  a small, quick one

You do not need to run this: the finished sky is already in assets/textures/sky. It needs g++ and an Intel or AMD processor.
"""

import os
import subprocess
import sys

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths
import numpy as np

W, H = (int(x) for x in paths.args("8192", "4096"))
HERE = paths.SCRIPTS + "sky/"
WORK = paths.BUILD + "sky/"
os.makedirs(WORK, exist_ok=True)
subprocess.run(
    ["g++", "-O3", "-march=native", "-ffast-math", "-pthread", HERE + "sky.cpp", "-o", WORK + "sky"],
    check=True,
)
subprocess.run([WORK + "sky", "bake", str(W), str(H)], cwd=WORK, check=True)
a = np.fromfile(WORK + "sky.bin", np.float16).reshape(H, W, 4)[..., :3].astype(np.float32)
SUN_AZ = 115.0
roll = int(
    round(((SUN_AZ - 228.7 + 180) / 360 + 0.25) * W)
)  # column x is bearing x/W*360+180; Blender column u=(az+90)/360
a = np.roll(a, roll, 1)
y = (np.arange(H) + 0.5) / H * np.pi - np.pi / 2
l = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
k = np.minimum(1, 9.0 / np.maximum(l, 1e-6))
a *= k[..., None]  # no sun disc: the lamp does that
# evening grade of the clear blue: a little more colour, clouds keep their warmth
l = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
blue = np.clip((a[..., 2] - a[..., 0]) / (l + 1e-6) * 1.6 + 0.25, 0, 1)[..., None]
a = np.maximum(0, l[..., None] + (a - l[..., None]) * (1 + 1.15 * blue))
a *= 1 + blue * np.array([-0.22, 0.02, 0.34], np.float32)
h = H // 2
a[: h + 4] = a[h + 4 : h + 5] * np.linspace(0.35, 1, h + 4)[:, None, None]
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
im = bpy.data.images.new("sky", W, H, float_buffer=True, is_data=True)
q = np.ones((H, W, 4), np.float32)
q[..., :3] = a
im.pixels.foreach_set(q.ravel())
r = bpy.context.scene.render.image_settings
r.file_format = "OPEN_EXR"
r.color_mode = "RGB"
r.color_depth = "16"
r.exr_codec = "DWAA"
bpy.context.scene.view_settings.view_transform = "Raw"
OUT = paths.SKY if W == 8192 else WORK + "small_sky.exr"
im.save_render(OUT)
print("saved", OUT)
