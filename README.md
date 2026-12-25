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
- For tile sheets only: `clean_vine_gaps.lua` and `check_vine_gaps.py`, which are not in this repo.

The paths in `SKILL.md` (Python, palette, tile sheet tools) are those of the PC it was made on. Change them on another one.

## Licence

MIT, see `LICENSE`.
