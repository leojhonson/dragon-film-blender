# Render settings

These are the exact settings of the finished film.

| Setting | Value |
|---|---|
| Blender | 5.3.1 |
| Engine | Cycles |
| Size | 1920 x 1080 |
| Frame rate | 24 pictures per second |
| Length | 624 pictures, 26 seconds |
| Samples | 256 per pixel at most |
| Noise threshold | 0.012 (a pixel stops early once it is this clean) |
| Light bounces | 8 in total: 2 soft, 4 shiny, 6 through clear things, 160 see-through layers for the hair and spray |
| Brightest light allowed | 40 direct, 6 bounced, which stops single white sparkles |
| Denoiser | Open Image Denoise, guided by colour and surface direction |
| Motion blur | On, shutter open for 0.42 of each frame |
| Lens | 65 degrees wide, f/2.8 close up to f/4 far away |
| Colour | AgX, Medium High Contrast, exposure -0.6 |
| Graphics cards | 2 x NVIDIA RTX 4090 |
| Time per picture | 13 to 25 seconds on one card |
| Whole film | 1 hour 53 minutes with both cards, about 3.5 hours of card time |
| Final video | H.264, quality (CRF) 14, about 32 Mbit per second, sound AAC 320 kbit, loudness -14.7 LUFS |

## Presets

`render/render.py` has four. Pick one with `--preset`.

| Preset | Size | Samples | For what |
|---|---|---|---|
| `film` | 1920 x 1080 | 256 | The finished film |
| `medium` | 1920 x 1080 | 96 | Full size on one good card, a little softer in the hair and spray |
| `low` | 960 x 540 | 64 | A computer with a weak graphics card, or none |
| `preview` | 640 x 360 | 24 | Checking your changes in a hurry |

Blender finds your graphics card by itself. With no card it uses the processor, and the picture looks the same but takes much longer.

## If your computer is not strong

We measured it: on a 4-core processor with no graphics card at all, the first picture took 76 seconds with the `low` preset. At that speed the whole film would need about 13 hours, so let it run overnight. Pictures with a lot of water can take longer than the first one.

- **Start with one picture:** `python render/render.py --frames 1 --preset low`. Multiply its time by 624 before you decide to draw everything.
- **Draw fewer pictures.** `--frames 330-420 --preset low` is the dragon coming out of the sea, less than four seconds of film.
- **Not enough memory?** Use `--preset preview`. It has less grass and a simpler sea, and those two take the most memory.
- **Stop whenever you like.** Finished pictures are kept. Start the same command again and it carries on.
- **Do not lower the samples first.** Make the picture smaller. A small clean film looks better than a big noisy one.

## On a rented graphics card

You do not need to own a card. You can rent one by the second from a cloud service such as RunPod, and the whole film costs a few dollars.

1. **Prepare everything at home.** Building the dragon and working out the water need no graphics card, so do not pay for one while they run. Run steps 1, 3 and 4 first, and draw any picture after number 293 once, so the water is saved in `build/water`.
2. **Rent one RTX 4090** (24 GB) with 60 GB of disk and a plain Ubuntu and CUDA image. Set a time when it must stop by itself, in case you forget it.
3. **Copy the repo folder with `build/` to it,** then run `pip install -r requirements.txt`.
4. **Draw three test pictures:** `python render/render.py --frames 1,346,594`. Look at them. Work out the price: seconds per picture x 624 / 3600 x price per hour.
5. **Draw the film:** `python render/render.py --frames 1-624`. To halve the waiting, rent two cards and give one `--frames 1-312` and the other `--frames 313-624`. It costs about the same, because you pay for the same work.
6. **Join the pictures:** `python render/render.py --join`, and copy the video home.
7. **Delete the machine,** not only stop it. A stopped machine can still cost money for its disk.

Our own numbers: $3.15 for the film and $0.18 for the test pictures, at $0.89 per hour for each card. Prices change, so check before you start.
