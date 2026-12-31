"""STEP 7. Draw the film.

    python 07_render.py 1                      one picture, film quality
    python 07_render.py 1-624                  the whole film
    python 07_render.py 300-420 960 64         pictures 300 to 420, 960 wide, 64 samples
    python 07_render.py save 440               writes blender/dragon_film.blend, frozen at picture 440

Pictures land in build/frames. Finished ones are skipped, so you can stop and start again at any time.
Pictures 293 and later need the water. If it is missing it is worked out first (about ten minutes, 3 GB on disk).
render/render.py is the same thing with friendlier options.
"""

import paths
import os
import film_scene as film
import water_sim
from world import NF


def frames(text):
    """turns 1-624, or 1,96,330, or 7, into a list of picture numbers"""
    out = []
    for part in str(text).split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return [f for f in out if 1 <= f <= NF]


def need_water(fr):
    """the drops, rings and foam, worked out once and kept in build/water"""
    if max(fr) > water_sim.F0 and water_sim.load(min(max(fr) + 1, NF + 1)) is None:
        print("working out the water first")
        water_sim.run(0.4)


def draw(fr, width=1920, samples=256, noise=0.012, fine=1.0, grass=3500.0, out=None):
    out = out or paths.BUILD + "frames/"
    os.makedirs(out, exist_ok=True)
    need_water(fr)
    film.build(fine, grass)
    card = film.settings(width, samples, noise)
    print("drawing on", card or "the processor")
    for f in fr:
        p = f"{out}{f:04d}.png"
        if not os.path.exists(p):
            film.shot(f, p)


if __name__ == "__main__":
    a = paths.args("1", "1920", "256")
    if a[0] == "save":
        import bpy

        f = int(a[1]) if a[1] != "1920" else 440
        need_water([f])
        film.build(0.4, 900.0)  # a lighter sea and thinner grass, so the file stays small enough to share
        film.settings(1920, 128)
        film.pose(f)
        out = paths.ROOT + "blender/dragon_film.blend"
        paths.pack(out)
        bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
    else:
        w = int(a[1])
        draw(frames(a[0]), w, int(a[2]), fine=min(1.0, w / 1600), grass=3500.0 * min(1.0, w / 1600))
