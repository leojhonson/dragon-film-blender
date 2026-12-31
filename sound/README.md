# Your sounds go here

The sounds of our film were made with ElevenLabs and are not part of this repo.

Put 12 stereo `.wav` files here (48 kHz), named as in the list at the top of `blender/scripts/08_sound.py`: `sea`, `breath`, `steps`, `wh1`, `wh2`, `rise`, `burst`, `roar`, `pour`, `shake`, `purr` and `music`. Then run:

```
python blender/scripts/08_sound.py
```

It writes `build/mix.wav`, and `render/render.py --join` adds that to the film by itself.
