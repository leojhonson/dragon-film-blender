"""STEP 6. The camera is a person. This makes a light preview you can play inside Blender.

    python 06_camera.py            writes build/animatic.blend. Open it and press the space bar.

film/camera_path.py holds the whole performance as short lists of (second, value):
  walk    1.66 m eyes, steps of 0.74 m, a small bob and sway in time with the feet
  az, el  where he looks: straight, left, back, down, whistle, left again, then into the water
  kneel   the eyes drop 0.64 m between seconds 6.5 and 7.9
  breath  one breath every 3.3 seconds, stronger after the dragon appears
From second 13.7 the eyes follow the dragon's head, about a tenth of a second late. That delay is what makes it feel human.
Every list is smoothed, so nothing starts or stops with a jerk.
"""

import paths
import film_scene as film
import bpy
import numpy as np
from blender_tools import mesh, grid_faces

if __name__ == "__main__":
    J, H = film.dragon()
    film.land = __import__("land")
    film.land.sky()
    film.land.terrain(0.3)
    x = np.linspace(-150, 400, 60)
    X, Y = np.meshgrid(x, x, indexing="ij")
    mesh("Flat sea", np.c_[X.ravel(), Y.ravel(), 0 * X.ravel()], quads=grid_faces(60, 60))
    import house

    house.build()
    film.camera(J, H)
    s = bpy.context.scene
    for n in ("Dragon_Mane", "Dragon_Back_fur", "Dragon_Face_hair"):  # hair is slow to play
        bpy.data.objects[n].hide_viewport = True
    s.frame_set(330)
    bpy.ops.wm.save_as_mainfile(filepath=paths.BUILD + "animatic.blend", compress=True)
    print("saved", paths.BUILD + "animatic.blend")
