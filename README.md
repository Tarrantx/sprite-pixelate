# sprite-pixelate

A Claude Code skill that turns AI videos (or raw frames) of a character into clean pixel-art sprite frames.

1. Checks the files: canvas, background, size of an art pixel, and whether the colour key alone is clean enough.
2. Asks for the settings: resize scale, pixel density (x1 / x2 / x4), colour key or BiRefNet, palette. Warns when a scale breaks the pixel grid.
3. Runs one test frame for approval, then everything: nearest-neighbour shrink, background off, density, outline clean-up, repairs by hand,
   one shared palette, and a new folder with only the finished frames.

`SKILL.md` has the full workflow, `scripts/pixelate.py --help` the commands.

## Install

    git clone https://github.com/Tarrantx/sprite-pixelate.git "%USERPROFILE%\.claude\skills\sprite-pixelate"

The folder has to be called `sprite-pixelate`. Then ask Claude Code to pixelate a clip.

## Needs

- Python 3.12 with `numpy`, `scipy`, `Pillow`, and `ffmpeg` / `ffprobe` on the PATH.
- For BiRefNet only: `bg_engine.py` (PyTorch, `transformers`). Its folder is `BG_ENGINE` at the top of `scripts/pixelate.py`.
- For the Aseprite clean-up only: Aseprite and aseprite-mcp, see below.

The paths in `SKILL.md` (Python, palette) are those of the PC it was made on. Change them on another one.

## Aseprite clean-up (optional)

Three clean-ups run inside Aseprite, on pictures that are already pixel art. The scripts are in `aseprite/`:

| Script | Clears |
|---|---|
| `clean_outline.lua` | light pixels a green screen left on a sprite's outline; claws, horns, teeth and chains stay |
| `clean_vine_gaps.lua` | flat dark background shut in by vines or moss on a tile sheet. Its colour test fits one tileset; for another, change `isDark` at the top |
| `clean_effect.lua` | a sword slash, trail, burst or glow painted into a character's frame, step by step as you list it; repairs what it covered and can redraw the sword |

They require:

- [Aseprite](https://www.aseprite.org/) (paid program)
- [aseprite-mcp](https://github.com/diivi/aseprite-mcp), connected to Claude Code. Claude runs the scripts with its `run_lua_script` tool.

`check_vine_gaps.py` checks a cleaned tile sheet and draws it before and after. It is plain Python.

Turning videos into frames needs neither: the outline step in `scripts/steps.py` is the same rule in Python.

## Licence

MIT, see `LICENSE`.
