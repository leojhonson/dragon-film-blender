"""Where everything lives. Every script starts with "import paths", so nothing depends on the folder you cloned into."""

import os
import sys

SCRIPTS = os.path.dirname(os.path.abspath(__file__)) + "/"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPTS))) + "/"
ASSETS = ROOT + "assets/"
STONE = ASSETS + "textures/stone/"  # stone pictures: Ashen Bridge by Nick, CC BY 4.0
SKY = ASSETS + "textures/sky/evening_sky.exr"  # the evening sky, made by scripts/sky/
TEX = ASSETS + "textures/dragon/"  # the dragon's painted skin, made by 04_textures.py
BUILD = (
    os.environ.get("DRAGON_BUILD", ROOT + "build").rstrip("/") + "/"
)  # big files the scripts make for themselves
WATER = BUILD + "water/"  # one file of drops, waves and foam for every frame

for d in (BUILD, WATER, TEX):
    os.makedirs(d, exist_ok=True)
for d in (SCRIPTS, SCRIPTS + "dragon", SCRIPTS + "film"):
    if d not in sys.path:
        sys.path.insert(0, d)


def shape(quality):
    """the dragon as plain numbers: points, faces, bones and weights"""
    return f"{BUILD}dragon_{quality}.pkl"


def pack(file):
    """puts all pictures inside the .blend that is about to be saved, and forgets which folder of your computer they came from"""
    import bpy

    bpy.ops.file.pack_all()
    for i in bpy.data.images:
        if i.packed_file and i.filepath:
            i.filepath_raw = "//" + os.path.relpath(bpy.path.abspath(i.filepath), os.path.dirname(file))


def args(*defaults):
    """what you typed after the script name. Works for "python script.py film" and for "blender -b -P script.py -- film"."""
    a = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    if any(x.endswith(".py") for x in a) or a[:1] in (["-b"], ["--background"]):
        a = []
    return a + list(defaults)[len(a) :]
