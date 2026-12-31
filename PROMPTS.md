# Prompts you can use

These are planned prompts for making a film like this one with Claude Code and Blender, or with any AI coding tool that can run Python. They are not a copy of our chat. We took what worked, put it in the right order and cleaned it up, so you can fill in the brackets and start.

**How to use them**

- Go in order, one prompt at a time. Do not paste them all at once.
- Replace everything in `[brackets]`. If you do not know an answer, delete the line and the AI will choose.
- After every prompt, look at the picture it gives you before you go on. A wrong shape is quick to fix in white. It is slow to fix after the colours, the bones and the water are done.
- Give it reference pictures if you have them. Two or three beat a long description.

---

## 0. Set the rules first

```
We are going to build a short film in Blender using only Python code (the bpy module).

Rules for the whole project:
- No image or video generation models. No downloaded 3D models. Every shape is made from maths in our own scripts.
- One script per step, numbered, each one runs from the command line by itself.
- Keep every number I might want to change (sizes, colours, times) at the top of the file with a plain comment.
- Fixed random seeds, so the same script always gives the same result.
- After each step, render a small test picture, look at it yourself, and tell me honestly what is wrong before I do.
- Never start a long or paid render without telling me the time and the cost, and waiting for my yes.

First, check that Blender runs here. Tell me the version and whether there is a graphics card.
```

**You get:** a working setup and a promise you can hold it to.
**Check:** it really ran Blender, and did not only say that it would.

## 1. Plan the film

```
Here is my film idea: [two or three sentences: who, where, what happens, how it ends].

Length: [20 to 30] seconds. Style: [photoreal / painted / toy-like]. Shots: [one unbroken shot / a list].
The camera is [a person walking / a drone / a fixed tripod].

Write me a shot plan as a table with the second, what the camera does, what the main character does, and what we hear.
Then list everything we must build, sorted from "the audience stares at it" to "only seen from far away",
and say how much detail each one needs. Do not build anything yet.
```

**You get:** a one-page plan. It saves hours, because detail goes only where people look.

## 2. Build the creature in plain white

```
Build [a long-bodied eastern dragon] as a mesh, from code, in plain white. No colours and no bones yet.

Body: sweep a ring along a centre line. Take the thickness from a short list of numbers so I can edit it.
Total length [25] metres, thickest at [the shoulders].
Surface: real raised scales, not a texture. Each scale has a lifted tip and the higher one wins where two overlap.
Scale size should follow the thickness of the body.
Head: sculpt it from simple shapes melted together with a smooth minimum, then turn it into a mesh with marching cubes.
Special features on the face: [long whiskers, fan ears, curled brows, tusks].
Hard parts as separate pieces: [horns, cheek plates, teeth, claws, eyes, tongue].

Show me four plain white pictures: the whole body, the face from the front, the face from the side, and a close-up of the scales.
```

**You get:** the white model. This is the most important picture of the project.
**Follow-ups that help:** `Make the body [28] percent thicker at the shoulders and keep the head the same.` or `The face looks ordinary. Suggest five features that would make it easy to recognise, and add the two best.`

## 3. Give it a skeleton

```
Add a full skeleton to the white model.

- One bone every [half metre] along the neck, body and tail.
- Proper chains for legs and toes. Bones for the jaw, tongue, eyes, upper and lower eyelids, ears and [whiskers, mane, fins].
- Skin weights: every point on the body listens to its three nearest joints with a smooth quadratic falloff.
  Never more than four bones per point, and the strengths must add up to one.
- Add big, easy controls that each bend a group of four bones, and handles that pull the feet.

Test it with four short moves: [rest pose, flying, roar, blink and look around].
Bend it hard on purpose and check for cracks, collapsed joints and skin that stretches too far. Tell me what you find.
Show me one picture with the bones drawn, and one with the weights of three bones in colour.
```

**You get:** a creature you can pose.
**Check:** the inside of the tightest bend, the corners of the mouth, and the closed eyelids.

## 4. Paint it

```
Colour the model. Main colour [pearl white], second colour [deep red] on [the belly, the eye line and the fin tips],
and [a few strands of orange and neon purple] in the hair.

- Paint the skin picture from the same formula that made the scales, so every line sits exactly on a real scale edge.
- Use at least three layers of variation: large soft patches, a small difference from scale to scale, and fine grain.
- Let light pass a little way into the skin, and straight through thin parts like the fins.
- The eye is the most important thing in the close-up. Give it a hollow iris, fibres, a [slit] pupil and a clear, wet dome on top.

Write all colours in one small table with their hex codes. Show me the whole body, the face, and the eye filling the picture.
```

## 5. Build a prop or a building

```
Build [a small stone cottage] in Blender from code. We only see it from outside.

Build it the way a real [mason] would: every stone, slate and board is its own solid piece with worn edges.
Lay the stones with a rule that fills the wall with random sizes, bigger ones at the corners, no long straight joints.
Hang the slates row over row, each a tiny bit crooked. Real size: [6.6] by [4.4] metres.
Age it: [lichen on the roof, moss and damp near the ground, faded shutters].
Put the door and shutters on hinges so the wind can move them later.

Show it in plain white first. Add colour only after I say the shape is right.
For the stone surface use [these pictures, with their licence: ...] and write the credit into CREDITS.md now, not later.
```

## 6. Build the world

```
Build the place where the film happens: [a green cliff with a footpath above a calm evening sea].

Grass: about [500,000] real blades. Each blade has four joints and bends in a wind made of slow gusts and quick flutter.
Thick near the camera path, thinner far away.
Sea: a real wave spectrum worked out with the Fourier transform, in four layers from long swells to small ripples,
turned at different angles so the pattern never repeats. Wind speed [5.6] metres per second.
Everything uses metres and one shared "world" file, so the grass, the ground and the camera agree on where the path is.

Show me the empty place from the camera's height. No character yet.
```

## 7. Light it

```
Light the empty scene for [early evening, warm, a little hazy].
Use as few lights as you can: the sky, the sun at [15] degrees above the horizon, and nothing else unless you can explain why.
Give me three versions with different sun heights next to each other and tell me which one you would choose and why.
```

**Then, once the character is in:** `The face is dark in the close-up. Add one soft lamp that touches only the character, and fade it in so nobody sees it arrive.`

## 8. Make it move

```
Animate [the dragon] for the shot plan.

Movement rule: follow the leader. The head follows a path in the world and every part of the body passes through the same
points a moment later, with a slow wave on top. Keep the path as a short list of (second, distance, side, height).
Add life: breathing, blinks, hair and whiskers that arrive late, a twist that starts at the head and dies along the neck in the shake.
Give me a contact sheet with one small picture per second, and a list of any second where it looks stiff, slides,
or passes through something.
```

## 9. Be the camera

```
The camera is the eyes of [a man, 1.66 metres eye height]. We never see him.

Steps of [74] centimetres with a small bob and sway, one breath about every [3.3] seconds, and tiny drift in the hands-free gaze.
Follow this list: [0 to 6 walks and glances left, 6 to 8 kneels, 8 to 9 whistles, 13.5 flinches when the water breaks].
When the creature appears, the eyes follow its head about a tenth of a second late. Never perfectly.
Blur like a film camera, and focus on what a person would look at.

Check every frame: does the head ever leave the picture when we need to see it? Fix that before you show me.
```

## 10. Add water, and make the skin wet

```
[The dragon] bursts out of the sea at second [13.8]. Work out the water.

- The surface bulges before the head breaks through. Rings spread out, long waves faster than short ones.
- Drops come from three places: thrown up where the body cuts the surface, running off wet skin, flung away by the shake.
- A drop may only let go where the skin faces down. Falling drops slow down in the air and leave foam and a small ring.
- The splash must fit the weight of the animal. If it looks polite, it is too small.

Wet skin: darken the colours to about 60 percent, make the skin smoother, add a clear, glassy layer on top,
and put beads and slowly sliding streams on that clear layer only.
```

## 11. Test before you pay

```
Do not render the film yet. Choose the three frames most likely to go wrong and draw them at full quality:
[the wide opening, the splash, the closest close-up].

Look at them at full size and write down every fault you can find, even small ones. Fix them and draw the same three again.
Then tell me, from the real times of those frames: how long the whole film takes, on which card, and what it costs.
Wait for my yes.
```

**This is the prompt that saves the most money.** Our tests cost 18 cents. They caught a dark face, water falling from the wrong places and a splash that was far too small.

## 12. Draw the film and check it

```
Render all [624] frames as separate pictures. Skip any that already exist, so we can stop and go on.
If two machines share the work, let one start at the beginning and one at the end, and draw one frame on both to prove they match.

Afterwards check the whole set: the right number, none missing, none repeated, all in order, no black frames,
and no jump where the two halves meet. Look at a contact sheet with your own eyes as well.
Then join them with ffmpeg at [24] frames per second in high quality, and compare the length with the plan.
```

## 13. Share it

```
Turn this project into a public repo that a beginner can follow. Plain English, no jargon without an explanation.
Put a moving preview at the top and the real numbers under it: time, graphics card, cost.
Only use times and settings that we can prove from the logs. If you do not know something, write TODO.
Remove keys, personal paths and names. List every borrowed picture, idea and tool with its licence.
Then clone the repo into an empty folder, follow your own instructions, and fix whatever breaks.
```

---

## Small prompts that fixed big problems

| When you see this | Say this |
|---|---|
| It looks like plastic | `Let light into the skin, add small differences in roughness, and break up every flat colour with three sizes of variation.` |
| It looks like a game | `Lower the sun, warm it up, add haze in the distance and motion blur, and remove any light you cannot explain.` |
| Everything is too perfect | `Add the marks of age and use: crooked, chipped, faded, damp. Nothing should be perfectly straight or evenly spaced.` |
| The movement looks like a robot | `Nothing starts or stops at once. Offset every part by a few frames and let the light parts arrive last.` |
| It says "done" but it is not | `Open the picture you just made and describe what you really see, starting with the worst part.` |
| It keeps changing things you liked | `Change only [this]. Compare the old and new picture and show me that the rest is the same.` |
