# Credits

## Artwork that is not ours

**Stone pictures: Ashen Bridge 0.1.0rc6 by Nick, © 2026 Nick, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).**

- Files: `ashlar.png` (limestone), `facades.png` (walls) and `flagstones.png` (paving) in `assets/textures/stone/`. The three files themselves are unchanged.
- Source: the [Ashen Engine](https://github.com/nkieswetter/ashen-engine) by Nick, @mansfieldrv6. The engine's code is Apache 2.0 and its artwork is CC BY 4.0. We used only these three pictures and none of its code.
- What we changed on the house: we cut the pictures up stone by stone, turned the colours warmer, and added lichen, moss, damp and wear.
- The pictures come without any warranty, and Nick has not endorsed this film.

If you share a film or picture that shows this house, please add this line:

> Stone textures: Ashen Bridge by Nick, CC BY 4.0 (creativecommons.org/licenses/by/4.0), changed.

## Sound and music

The eleven sounds and the music in the finished film were made with [ElevenLabs](https://elevenlabs.io). They are not included in this repo and are not covered by its licence. `08_sound.py` shows how they were mixed. Please bring your own.

## Maths and methods we learned from

The code here is our own, but good ideas come from somewhere:

| Idea | Where it comes from |
|---|---|
| Melting balls and sticks into a head with a smooth minimum | Standard formulas. The approach follows [Leonxlnx/ink-dragon](https://github.com/Leonxlnx/ink-dragon) (MIT) |
| Adding up ocean waves with the Fourier transform | Jerry Tessendorf, "Simulating Ocean Water" |
| The wave energy numbers (JONSWAP) | As used in [gasgiant/FFT-Ocean](https://github.com/gasgiant/FFT-Ocean) and [2Retr0/GodotOceanWaves](https://github.com/2Retr0/GodotOceanWaves) (both MIT) |
| Turning waves too small for a pixel into roughness | [NeoHotaru/storm-wave-blender](https://github.com/NeoHotaru/storm-wave-blender) (MIT) |
| When water turns into spray | Ihmsen and others, "Unified Spray, Foam and Air Bubbles for Particle-Based Fluids", 2012 |

## Tools

| Tool | Licence |
|---|---|
| [Blender](https://www.blender.org) 5.3.1, with Cycles and Workbench | GPL |
| [Intel Open Image Denoise](https://www.openimagedenoise.org), inside Blender | Apache 2.0 |
| numpy, scipy, numba, scikit-image, OpenCV | Their own open licences |
| [ffmpeg](https://ffmpeg.org) | LGPL / GPL |
| [Claude Code](https://claude.com/claude-code), which wrote the scripts with us | Commercial tool |

The dragon, the shape of the house, the sky picture, the land, the grass and the sea were made for this project with the scripts you find here.
