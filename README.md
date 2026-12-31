# Dragon Film, made in Blender with code

**A 26-second dragon film made with only Blender and AI-written code. No video generator and no image generator touched a single frame.**

![Preview of the film](media/preview.gif)

It is one unbroken shot, seen through a man's eyes. He walks along a green cliff in the evening, kneels at the edge and whistles. The calm sea breaks open, his dragon rises out of it, coils in the air, shakes itself dry and comes down to look at him, face to face.

Everything you see is built from numbers: the dragon, its 199 bones, the water running off its skin, the stone house, the waves, and about half a million blades of grass that each bend in the wind. This repo gives you all of it, so you can draw the same film, change it, or take the dragon and make your own.

![The same dragon three times: plain white model, skeleton, finished film](media/from_white_to_film.jpg)

*The same dragon three times: the plain white model, its skeleton, and the finished film.*

**Watch the full film:** TODO: add the link here

## The real numbers

| | |
|---|---|
| Length | 26 seconds, one shot, 624 pictures at 24 per second |
| Size | 1920 x 1080 |
| Building the dragon | about 1 hour 15 minutes, from the first point to the finished colours |
| Building the scene, camera, water and sound | about 2 hours, with all test pictures and fixes |
| Final render | 1 hour 53 minutes on two NVIDIA RTX 4090 cards working together |
| One picture | 13 to 25 seconds on one card |
| Cost of the graphics cards | $3.33 in total ($3.15 for the film, $0.18 for tests) |
| Drawn with | Blender 5.3.1, Cycles, 256 samples |
| Code written with | [Claude Code](https://claude.com/claude-code) |

The sounds and the music were made with ElevenLabs. They are not in this repo. More on that in [CREDITS.md](CREDITS.md).

## Quick start

You need a computer with Python 3.13, about 10 GB of free space, and [Git LFS](https://git-lfs.com), which fetches the big files.

1. Get the repo and its textures:
   ```
   git lfs install --skip-smudge
   git clone https://github.com/leojhonson/dragon-film-blender
   cd dragon-film-blender
   git lfs pull --include "assets/textures"
   ```
2. Install Blender as a Python package, plus the maths helpers:
   ```
   python -m pip install -r requirements.txt
   ```
3. Build the dragon (about 3 minutes in all):
   ```
   python blender/scripts/01_build_dragon.py film
   python blender/scripts/03_rig.py film
   python blender/scripts/04_textures.py film
   ```
4. Draw the first picture, small and quick:
   ```
   python render/render.py --frames 1 --preset low
   ```
5. Open `build/frames_low/0001.png`. If you see a house on a green hill, everything works. Now draw the rest with `--frames 1-624`, or pick a better preset in [render/settings.md](render/settings.md).

**You only want to look around?** Run `git lfs pull` to fetch the finished Blender files too. Open `blender/dragon_film.blend` in Blender 5.3 or newer. That is the scene frozen at second 18, with the dragon hanging over the sea. For the dragon alone, open `assets/characters/dragon.blend`.

## Where to go next

| File | What it gives you |
|---|---|
| [WORKFLOW.md](WORKFLOW.md) | How the film was built, step by step, with pictures of the plain white models |
| [PROMPTS.md](PROMPTS.md) | Ready prompts you can fill in to build your own creature, prop or film |
| [SKILL.md](SKILL.md) | The same knowledge as a skill, so your AI coding tool can work this way too |
| [render/settings.md](render/settings.md) | Every render setting, plus advice for slow computers and rented graphics cards |
| [CREDITS.md](CREDITS.md) | Whose work is in here and what you must credit |

## What is in the box

```
blender/dragon_film.blend     the final scene, ready to open
blender/scripts/              01 to 08, one script per step
    dragon/                   the maths of the dragon: body, head, colours, poses, skin
    film/                     the maths of the world: land, grass, sea, house, water, camera
    sky/                      the program that drew the evening sky
assets/characters/            the dragon: .blend for films, .glb for games and web pages
assets/props/                 the stone house
assets/textures/              stone, sky and painted dragon skin
render/                       render.py, settings, and the script for the white pictures
media/                        the GIF, the stills and the white model pictures
```

## Licence

The code is MIT, so do what you like with it. The stone pictures come from Ashen Bridge by Nick and stay under CC BY 4.0: if you share a film with this house in it, you must credit him. The words to use are in [CREDITS.md](CREDITS.md).
