"""STEP 5. Light. An evening by the sea, with nothing in it yet but sky, sun, water, land and the house.

    python 05_lighting.py [width] [samples]      writes build/light_test.png (default 960 64)

There are only three lights in the whole film:
  1. The sky: one picture of the evening sky wrapped round the world (assets/textures/sky/evening_sky.exr).
  2. The sun: a lamp 15 degrees above the sea, warm orange, a little soft at the edge (SUN_AZ, SUN_EL and SUN_E in film/world.py).
  3. The kicker: one soft lamp that fades in at second 20.8, touches only the dragon, and makes the wet skin and the eye glint.
Always light an empty scene first. If the empty sea does not look like evening, no dragon will save it.
"""

import paths
import film_scene as film
import bpy

if __name__ == "__main__":
    w, spp = [int(x) for x in paths.args("960", "64")]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    film.DO, film.VT, film.KL = [], [], None
    film.world(q=min(1, w / 1920), rho=3500 * min(1, w / 1600))
    film.camera()
    film.look()
    film.settings(w, spp)
    film.shot(
        96, paths.BUILD + "light_test.png"
    )  # second 4: the first look to the left, over the grass to the house
