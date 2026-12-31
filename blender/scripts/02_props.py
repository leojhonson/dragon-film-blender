"""STEP 2. The stone house, built like a mason would: every stone, slate and board is its own solid.

    python 02_props.py             writes assets/props/stone_house.blend

  1. Each wall is a grid of 5 cm cells. Stones of random size fill it row by row, around the door and windows (layout).
  2. Each stone is a small rounded block: a flat grid pushed out into a pillow, then roughened with noise (stone).
  3. Slates lie in rows, each row on top of the one below, a little crooked (build, "roof").
  4. The door and four shutter leaves hang on hinge bones, so they can swing.
Only the stone PICTURES on the surface come from outside: Ashen Bridge by Nick, CC BY 4.0. The shape is all in film/house.py.

The grass, ground and sea are not saved as files. They are made fresh from maths each time (film/world.py, film/sea.py).
"""

import paths
import bpy
import house
from world import NF

if __name__ == "__main__":
    out = paths.args(paths.ASSETS + "props/stone_house.blend")[0]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rig = house.build()
    rig.location = (0, 0, 0)  # in the film it stands on the hill; as a prop it stands at zero
    rig.rotation_euler = (0, 0, 0)
    house.hinge(rig, 240)  # press play: the wind moves a shutter and the door
    bpy.context.scene.frame_end = 240
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
    print("saved", out)
