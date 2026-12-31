# How the film was made, step by step

This is the whole road, from an empty Blender file to the finished film. You do not need to be a coder to follow it. Every step says what we did, why we did it, how long it took, what went wrong, and which script does it.

There is one idea behind everything here, and it is worth knowing before you start. In this project **nothing was modelled by hand**. No clicking, no sculpting brush. Each thing is a short list of numbers plus a rule. The dragon's body is a list of 16 widths and the rule "sweep a ring along a line". The house is a rule for how a mason lays stones. The grass is a rule for one blade, used half a million times. That is what lets an AI write it, and what lets you change it: you change a number, run the script again, and the whole dragon is a little fatter.

## What you need

| Tool | Version we used | What it does |
|---|---|---|
| Blender | 5.3.1, as the Python package `bpy` | Builds and draws everything |
| Python | 3.13, with numpy, scipy, numba, scikit-image and OpenCV | The maths |
| Claude Code | | Writes the scripts from plain English, runs them, looks at the pictures and fixes them |
| ffmpeg | any recent one | Turns 624 pictures into a film |
| A graphics card | NVIDIA RTX 4090 for the final film | Only the final drawing needs one. All the building was done on an ordinary 4-core processor |

You can run each script with plain Python (`python blender/scripts/01_build_dragon.py film`). That is how we did it. The scripts are also written so the normal Blender program can run them (`blender -b -P blender/scripts/05_lighting.py -- 960 64`), but then you must first install the maths packages into Blender's own Python, and we have not tested that way.

## The clock

These are the real times from the day the film was made.

| Part | Time |
|---|---|
| Dragon, first white version: shape, bones, weights, test moves | 34 minutes |
| Dragon, second version: thicker body, more face, 199 bones | 14 minutes |
| Dragon, colours and eyes | 25 minutes |
| House, land, grass, sea, sky light, dragon's film move, water, camera, sound, test pictures | 1 hour 36 minutes |
| Fixing what the test pictures showed | 18 minutes |
| Final render on two cards | 1 hour 53 minutes |

The middle block was one long stretch of work, so we have no honest number for the house alone or the sea alone.

---

## Step 1. The shape: from points to a white dragon

Scripts: `01_build_dragon.py`, with `dragon/body.py` and `dragon/head.py`

![The dragon in plain white, before any colour](media/white/dragon_front.jpg)

**First, the points.** Before there is any skin there is only a line in space with marks on it. Zero is the back of the skull. From there the body runs back 24 metres, and we put a joint every half metre. (In the film the finished dragon is made 1.2 times bigger, so it is about 30 metres long.) The head has its own small ruler: 0 is the corner of the mouth, 1 is the tip of the nose. Measuring the face this way means you can say "the eye sits at 0.425 of the way to the nose" and it stays right whatever size the dragon is.

**The body is a ring that travels.** Take one ring, slide it along the line, and change its size as it goes. The sizes come from a list of 16 numbers: 0.4 metres at the neck, 0.66 at the shoulders, then thinner and thinner down to one and a half centimetres at the tail. The ring is not quite round. It is a little deeper than it is wide, with a soft keel along the back, because a perfect tube looks like a garden hose.

**Every scale is real.** The scales are not a picture. Each one is a small shield with a raised tip, pushed out of the surface. Where two scales overlap, the higher one wins, and that single rule is what gives the roof-tile look. Their size follows the thickness of the body, so they shrink towards the tail by themselves. The belly gets wide plates instead, like a snake.

**The head is melted together.** We start with simple balls and sticks: one for the skull, one for each cheek, a few for the brow, the snout, the jaw. A formula called a smooth minimum melts neighbours into each other the way two drops of water join. The melted shape is still only a formula, so a last pass called marching cubes walks through it in small steps and lays a skin over it.

![The face, plain white](media/white/dragon_face.jpg)

**Then the hard parts.** Horns, cheek plates, spikes, 58 teeth, claws, eyes and a tongue. After that the hair: 300 thick locks in the mane, each with loose hairs around it, and 11,000 hairs along the back. All together the film dragon is 165 parts and about 1.75 million points.

![The edges of the mesh on the head](media/white/dragon_wire.jpg)

**What went wrong.** The first dragon looked thin and a bit ordinary. We made the body 28 percent thicker at the shoulders and gave the face things you remember: long whiskers, fan ears, brows that roll into spirals, tusks that show even when the mouth is shut. All of it was changing numbers and running the script again.

*The script takes about 30 seconds.*

## Step 2. The house and the world around it

Scripts: `02_props.py`, with `film/house.py`, `film/world.py`, `film/land.py` and `film/sea.py`

![The stone house, plain white](media/white/house_front.jpg)

![The back of the house](media/white/house_back.jpg)

**The house is laid like a mason would do it.** Each wall is a grid of 5 centimetre squares, with holes for the door and windows. The script walks along the grid and drops stones of random length and height into the empty squares until the wall is full, with bigger stones at the corners. Then every stone becomes its own solid block: a flat patch pushed out like a pillow and roughened with noise, so no two are alike. There are 806 of them.

![A close look at the wall](media/white/house_stones.jpg)

The roof has 538 slates in rows. Each row lies on top of the one below and every slate is turned a tiny bit wrong, because a perfect roof looks fake. The door and the four shutter leaves hang on hinge bones, and in the film the wind moves one of them slightly.

![The first second of the film in plain white: house, grass, path and sea](media/white/scene_0001.jpg)

**The grass has a skeleton too.** One blade is a thin strip with four joints. A wind made of slow gusts and quick flutter runs across the hill, and each blade bends at its joints, later at the tip than at the root. There are about 500,000 of them. They stand close together near the path and thin out in the distance, where you could not see them anyway.

**The sea is a sum of waves.** We never draw a single wave. We say how strong the wind is and how far it has blown over open water, and a wave formula used by oceanographers tells us how much energy sits in long swells and how much in small ripples. Four layers are added together, from waves 200 metres long down to ripples of a few centimetres. The computer adds up all those waves at once with a trick called the Fourier transform.

![The whole scene in plain white, dragon up](media/white/scene_0440.jpg)

The four layers have different sizes and each is turned at its own angle. That matters more than it sounds: with one layer, or four lined up, you would see the same pattern repeat all the way to the horizon.

## Step 3. Bones, weights and movement

Scripts: `03_rig.py`, with `dragon/poses.py` and `film/dragon_move.py`

![The skeleton: 199 bones](media/white/dragon_bones.jpg)

**199 bones.** This is where they go:

| Where | Bones |
|---|---|
| Neck | 12 |
| Body and tail | 36 |
| Legs and toes | 64 |
| Head, jaw, tongue, eyes, eyelids, lips, nostrils, whiskers, ears, horns, mane, fins, root and chest | 87 |

![The bones of the face](media/white/dragon_face_bones.jpg)

The face has so many because small things sell a creature. The eyelids are bones, so it can blink. Each long whisker is a chain, so it trails behind when the head turns.

**Skin weights are the secret of a good bend.** Each point on the skin has to know which bones it belongs to. If it listens to one bone only, the skin cracks at every joint. So each point on the body listens to the three nearest joints, and its loyalty slides from one to the next along a smooth curve. For a point that is a fraction *u* of the way between two joints, the three strengths are

```
before:   0.5 x (1 - u)²
nearest:  0.5 + u - u²
after:    0.5 x u²
```

They always add up to exactly one. That is all the maths there is, and it is why so many metres of scales can coil without tearing.

![Three neck bones and the skin that follows them. Red follows fully, green half, blue not at all](media/white/dragon_weights.jpg)

In the picture above you can see it: three neck bones, each with a red band that fades through green into nothing. No point listens to more than four bones, so the dragon also works in game engines.

**Movement: follow the leader.** A real snake does not swing its body about. The head picks a path, and every part of the body passes through the same place a moment later. We do the same. The film has a list of 20 places for the head, each with a time. The joints are then laid along the path the head has already travelled, with a slow wave on top. That is the whole swimming motion.

![Flying, plain white](media/white/dragon_flying.jpg)

On top of that come the things a living animal does. When it shakes itself, a twist starts at the head and dies out along the neck, and the hair arrives a little late. The jaw opens for the roar. It blinks twice in the last two seconds.

![The roar, plain white](media/white/dragon_roar.jpg)

The rig also has 12 orange rings above the back. Each one turns four bones at once, so you can pose the dragon by hand in seconds.

*The script takes about 15 seconds.*

## Step 4. Colours and wet skin

Scripts: `04_textures.py`, with `dragon/paint.py`, `dragon/materials.py` and `film/water_look.py`

**The dragon paints itself.** The skin picture is 4096 by 8192 pixels, and each pixel asks the same scale formula as step 1: which scale am I on, and how close to its edge? So the dark creases and red tips land exactly on the real scales. You could never line that up so well by hand.

The colours are pearl white, deep red, and strands of orange and neon purple in the mane. All the codes are in [assets/textures/PALETTE.md](assets/textures/PALETTE.md).

**The stone comes from Ashen Engine.** The limestone, wall and paving pictures on the house are from Ashen Bridge, the free art pack of the [Ashen Engine](https://github.com/nkieswetter/ashen-engine) by Nick. We turned them warmer and added lichen, moss and damp near the ground. That is the only artwork in the film that we did not make.

**Skin is not paint.** Real skin lets light in. The light goes a few centimetres under the surface, bounces around and comes out a little redder, so the white scales look soft and not like plastic. The fins let light straight through. The eye is a hollow dish with a clear dome over it, so the light bends in it the way it does in a real eye.

**Making it wet.** This is the part people ask about, and it is only four things stacked up:

1. Everything gets darker, to about 60 percent. Wet things are darker than dry things. Skip this and it looks like varnish.
2. The skin itself gets smoother, about 30 percent less rough.
3. A second, clear layer goes on top, almost as smooth as glass. This is the film of water.
4. That clear layer gets its own bumps: round beads of two sizes, and little streams that slide down the body as time passes. The bumps are on the water only, never on the skin under it.

*Painting takes about two and a half minutes on a normal processor.*

## Step 5. Light

Scripts: `05_lighting.py`, with `sky/make_sky.py`

The whole film has three lights. The **sky** is one big picture wrapped around the world, drawn by our own cloud program. The **sun** is a warm lamp 15 degrees above the sea, which gives long shadows and a gold edge to everything. The **kicker** is one soft lamp that fades in at second 21, touches only the dragon, and puts a glint on the wet skin and in the eye.

We lit the scene while it was still empty. If the bare sea does not feel like evening, a dragon will not save it.

**What went wrong.** In the first test of the close-up, the face came towards us and went dark, because the sun was behind it. That is where the kicker came from. Film crews use the same lamp for the same reason.

## Step 6. The camera is a man

Script: `06_camera.py`, with `film/camera_path.py`

There is no drone and no crane. The camera is a pair of eyes 1.66 metres above the ground. It walks in steps of 74 centimetres and bobs with each one. It breathes once every 3.3 seconds. It looks left, then back, kneels, whistles, and waits.

| Seconds | What happens |
|---|---|
| 0 to 6 | Walks along the cliff, glances at the sea, then left to the house |
| 6 to 8 | Kneels at the edge |
| 8 to 9 | Whistles twice |
| 9 to 13.5 | Glances left again, then down into the calm water |
| 13.5 | The sea bulges and breaks |
| 14 to 18 | The dragon climbs out and coils in the air |
| 19 to 21 | It shakes itself dry |
| 21 to 26 | It comes down to him, turns its head, blinks |

![Second 24.7, plain white: face to face](media/white/scene_0594.jpg)

The moment the dragon breaks the water, the eyes flinch for a third of a second. After that they follow its head, always a tenth of a second late. Nobody notices that delay, but without it the shot feels like a machine made it.

**What went wrong.** When the dragon shot upwards, its head left the top of the picture, because our eyes were too slow. We let them follow faster in those two seconds.

To watch the move inside Blender, run the script and open `build/animatic.blend`.

## Step 7. The water

Script: `film/water_sim.py`. It runs by itself the first time you draw a picture after second 12.

![The burst, plain white](media/white/scene_0346.jpg)

Two things happen at once. The **surface** bulges before the head breaks through, because the head pushes water up in front of it. Rings then spread out, and long waves run faster than short ones, as they do in a real pond. The **drops** come from three places: thrown up where the body cuts the surface, running off the skin, and flung off by the shake. Each drop falls with air slowing it down, and when it lands it leaves foam and a small ring of its own. At the busiest moment there are 750,000 drops in the air.

**What went wrong.**

- The splash was far too polite for an animal that size. We added 460 thick jets of water that break up as they fall.
- Drops were falling off the top of the back, which looked like the dragon was leaking. Now a drop can only let go where the skin faces down.
- The cheek and jaw plates cut slightly through the skin in the close-up. We sank their roots under it. The first try lifted them the wrong way, because on that part of the head the computer had inside and outside swapped.

*Working out all the water takes about 4 minutes on a 4-core processor and 3 GB of disk space.*

## Step 8. Drawing the film

Scripts: `render/render.py`, or `07_render.py`

Before spending money on 624 pictures we drew three and looked at them for a long time. Only when those were right did we draw the rest. If you remember one thing from this page, let it be that. The tests cost 18 cents.

| Setting | Value |
|---|---|
| Size | 1920 x 1080, 24 pictures per second |
| Engine | Cycles, which follows real light rays |
| Samples | up to 256 per pixel, stopping early where a pixel is already clean |
| Graphics cards | 2 x NVIDIA RTX 4090 |
| Time per picture | 13 to 25 seconds |
| Total | 1 hour 53 minutes on the clock, about 3.5 hours of card time, $3.33 with the tests |

Two cards drew at the same time, one from the first picture forwards and one from the last picture backwards, until they met at picture 432. That is safe because nothing in this film depends on the picture before it. To be sure, we drew picture 594 on both cards and compared them: every pixel was the same.

Then we checked the whole row. 624 pictures, no two alike, none missing, all in order. After that ffmpeg joined them.

![Finished picture: out of the sea](media/stills/02_out_of_the_sea.jpg)

![Finished picture: the eye](media/stills/05_the_eye.jpg)

**One small flaw we know about.** If you stop the film near second 17, the motion blur on the fast legs shows faint steps. You cannot see it while the film plays.

## Step 9. Sound

Script: `08_sound.py`

Eleven sounds and one piece of music were made with ElevenLabs: breath, steps in grass, the sea, two whistles, the rumble, the burst, the roar, the pouring water, the shake and a low purr. The script puts each one at its second, makes the quiet part quiet enough for the burst to hurt, and holds the loudest moment just under the limit.

The sound files are not in the repo. Put your own in the `sound/` folder with the names listed at the top of the script, and it mixes them the same way.

---

## How these white pictures were made

They are drawn by Workbench, the part of Blender that draws the normal grey solid view you see when you open the program. `render/white_pictures.py` makes all of them again.

## If you want to change something

| You want | Change this |
|---|---|
| A fatter or thinner dragon | The list `RP` in `dragon/body.py` |
| Another face | The lists `top`, `bot` and `wid` in `dragon/head.py` |
| Other colours | The numbers at the top of `dragon/paint.py` |
| Another path for the dragon | The list `KEYS` in `film/dragon_move.py` |
| The camera to look elsewhere | The lists `az` and `el` in `film/camera_path.py` |
| A rougher sea | `U10`, the wind speed, in `film/sea.py` |
| Noon in place of evening | `SUN_EL` and `SUN_E` in `film/world.py` |

After a change to the dragon, run steps 1, 3 and 4 again. After a change to its path, also delete `build/water`, so the splash is worked out again.
