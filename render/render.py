"""Draw the film, or any part of it, from the command line.

    python render/render.py --frames 1                            one picture, film quality
    python render/render.py --frames 1-624                        the whole film, film quality
    python render/render.py --frames 1-624 --preset low           for a computer without a strong graphics card
    python render/render.py --frames 1,96,346,440,594 --preset preview    a quick look at five moments
    python render/render.py --join --preset low                   turns the finished pictures into a film with ffmpeg

Pictures land in build/frames_<preset>. Finished pictures are skipped, so you can stop at any time and start again.
Two computers can share the work: give one --frames 1-312 and the other --frames 313-624.
The numbers behind the presets are explained in render/settings.md.
"""

import argparse
import glob
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../blender/scripts"))
import paths

#            width  samples  noise  sea+ground  grass per square metre near the path
PRESETS = {
    "film": (1920, 256, 0.012, 1.0, 3500),
    "medium": (1920, 96, 0.03, 1.0, 3500),
    "low": (960, 64, 0.04, 0.6, 2100),
    "preview": (640, 24, 0.10, 0.4, 1200),
}


def join(folder, name):
    """24 pictures per second, high quality, and the sound if build/mix.wav exists"""
    n = len(glob.glob(folder + "*.png"))
    if not n:
        sys.exit("no pictures in " + folder)
    first = min(int(os.path.basename(p)[:4]) for p in glob.glob(folder + "*.png"))
    cmd = ["ffmpeg", "-y", "-framerate", "24", "-start_number", str(first), "-i", folder + "%04d.png"]
    snd = paths.BUILD + "mix.wav"
    if os.path.exists(snd) and first == 1:
        cmd += ["-i", snd, "-c:a", "aac", "-b:a", "320k", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", "14", "-pix_fmt", "yuv420p", name]
    subprocess.run(cmd, check=True)
    print(n, "pictures joined:", name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", default="1", help="1, 1-624 or 1,96,346")
    p.add_argument("--preset", default="film", choices=PRESETS)
    p.add_argument("--width", type=int, help="picture width, if you want another than the preset")
    p.add_argument("--samples", type=int, help="light samples per pixel, if you want another number")
    p.add_argument("--out", help="folder for the pictures")
    p.add_argument("--join", action="store_true", help="join finished pictures into a film")
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else None)
    w, spp, noise, fine, grass = PRESETS[a.preset]
    out = os.path.join(a.out or f"{paths.BUILD}frames_{a.preset}", "")
    if a.join:
        join(out, f"{paths.BUILD}dragon_film_{a.preset}.mp4")
        sys.exit()
    if not os.path.exists(paths.BUILD + "dragon_film.blend"):
        sys.exit("The dragon is not built yet. Run steps 01, 03 and 04 first (see README.md).")
    import importlib

    step7 = importlib.import_module("07_render")
    step7.draw(step7.frames(a.frames), a.width or w, a.samples or spp, noise, fine, grass, out)
