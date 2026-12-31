---
name: code-film-in-blender
description: Build creatures, props, worlds and short photoreal films in Blender with Python code only, without image or video generation models. Use when someone wants a rigged creature, a building, grass, a sea, wet skin, a splash, or a whole one-shot film made from maths and rendered with Cycles, or wants to reuse the dragon, house, sea or grass from this repo.
---

# Making a film in Blender with code

You are building a film where every shape is a list of numbers plus a rule. The person you work for may not be a coder. Talk to them about what they see, and keep the maths in the scripts.

This repo is a finished example. Read `WORKFLOW.md` for the reasons, and reuse the scripts rather than writing them again.

## The order never changes

1. **Plan** the film as a table: second, camera, character, sound. Sort everything you must build by how close the audience gets to it.
2. **White shape.** No colour, no bones. Show it. Get a yes.
3. **Bones, weights, test moves.** Bend it hard and look for cracks.
4. **Colour and skin.**
5. **Props and world,** white first, then colour.
6. **Light the empty scene.**
7. **Movement, then camera.** The camera reacts to the character, so it comes second.
8. **Water, dust, smoke:** anything that reacts to the movement.
9. **Three test pictures at full quality.** Fix. Repeat until there is nothing left to say.
10. **Tell them the time and the price from those real tests.** Wait for a yes. Then draw everything.
11. **Check every picture, join, add sound.**

Going back is cheap before step 5 and expensive after step 8. Say so when someone asks to skip ahead.

## What to reuse from here

| Need | File | Start with |
|---|---|---|
| Melt simple shapes into a head or a leg | `blender/scripts/dragon/shapes.py` | `Box`, `.cap()`, `.ell()`, `.chain()`, `.mesh()` |
| A long body with real scales | `blender/scripts/dragon/body.py` | the list `RP` (thickness), `scales()` |
| Smooth skin weights | `blender/scripts/01_build_dragon.py` | `wspine()`, `mix()`, `pack()` |
| Bones, rings, foot handles, keyframes from arrays | `blender/scripts/03_rig.py` | sections 1 to 4 |
| Painting that matches the shape | `blender/scripts/dragon/paint.py` | `bodycol()`, `eyetex()` |
| Skin, eye and fin materials | `blender/scripts/dragon/materials.py` | the table `M` |
| Make anything wet | `blender/scripts/film/water_look.py` | `wet_dragon()` |
| Follow-the-leader movement | `blender/scripts/film/dragon_move.py` | `KEYS`, `pose()` |
| A stone building | `blender/scripts/film/house.py` | `layout()`, `stone()`, `slab()` |
| Wind-blown grass | `blender/scripts/film/world.py` | `grass_seed()`, `grass_make()`, `grass_pose()` |
| An ocean | `blender/scripts/film/sea.py`, `sea_look.py` | `CAS`, `U10`, `Sea` |
| Splash, drops, foam, rings | `blender/scripts/film/water_sim.py` | `run()` |
| A camera that is a person | `blender/scripts/film/camera_path.py` | `path()` |
| Render with stop and resume | `render/render.py` | `--preset`, `--frames` |

To make a different creature, keep `shapes.py`, `studio.py` and `03_rig.py`, and write new numbers for `body.py` and `head.py`. To make a different scene, copy `film/film_scene.py` and swap the pieces in `build()`.

## Rules that keep it looking real

- **Real size, in metres.** Light, depth of field and water only look right at the true scale.
- **Shape before texture.** If it is closer than ten metres, model it. Scales, stones and slates are solid here.
- **One formula, two uses.** Paint from the same function that made the shape, so colour and relief always agree.
- **Three sizes of variation** on every surface: big and soft, middle, and fine grain.
- **Few lights, each with a reason.** Sky, sun, and one lamp for the close-up.
- **Wet means four things:** darker (about 0.6), smoother (about 0.7 of the roughness), a clear coat (roughness about 0.035, IOR 1.40), and beads and streams that bump the coat only.
- **Skin weights:** three nearest joints with `0.5(1-u)²`, `0.5+u-u²`, `0.5u²`. At most four per point, adding up to one.
- **Nothing moves alone.** Hair, whiskers and fins arrive late. A gaze follows about 0.1 seconds behind.
- **Every frame stands on its own.** Work positions out from the time, not from the last frame. Then you can draw frames in any order, on many machines. If something must be worked out in order, like water, save one file per frame first.

## Working rules for you, the AI

- Look at every picture you make, at full size, and name its worst fault before you show it.
- Fix random seeds. Same input, same picture.
- Use numpy for whole arrays and numba for loops over many things. A Python loop over a million points is too slow.
- Fill Blender meshes with `foreach_set`, never point by point.
- Say the time and the price before anything long or paid, and wait for a yes. Prices come from a measured test picture.
- Keep keys, personal names and private paths out of files. Paths come from `paths.py`.
- Write the credit for a borrowed asset on the day you use it.

## Check before you say it is done

- [ ] The white model was approved before colour was added.
- [ ] The tightest bend, the open mouth and the closed eyelids have no cracks or stretched skin.
- [ ] Nothing cuts through anything else in the closest shot.
- [ ] The character's face is never dark by accident and never leaves the picture by accident.
- [ ] The number of pictures is right, with none missing, repeated or out of order.
- [ ] Two machines gave the same picture for the same frame.
- [ ] `CREDITS.md` lists every asset, idea and tool that is not yours.
- [ ] A fresh clone in an empty folder runs from the first script to the first picture.

## Quick commands

```
python blender/scripts/01_build_dragon.py film     shape, bones, weights
python blender/scripts/02_props.py                 the house
python blender/scripts/03_rig.py film              white rig
python blender/scripts/04_textures.py film         colour
python blender/scripts/05_lighting.py 960 64       the empty evening
python blender/scripts/06_camera.py                a preview to play in Blender
python render/render.py --frames 1,346,594 --preset preview
python render/white_pictures.py dragon             plain white pictures
```
