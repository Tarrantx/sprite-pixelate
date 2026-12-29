---
name: sprite-pixelate
description: Turn AI videos or raw frames of a character into clean pixel-art sprite frames - nearest-neighbour resize, background removal (colour key, BiRefNet when needed), pixel density x1/x2/x4, outline clean-up, frame repairs, shared palette (64 colours) - and clear leftover background from finished sprites and tile sheets. Use it whenever the user asks to pixelate, resize or scale down a clip, sprite or animation, key out or remove the green / grey background of a character clip, reduce frames to 64 colours or a palette, clean light pixels or a green fringe off a sprite's outline, or turn Wan / MiniMax H3 / other AI video output into sprites or game frames, even when they only say "pixelate both", "do the pixel step" or "clean up the edges". Also for a sword slash, trail, glow or other effect that is painted into a character's frames and has to come out, and for black or dark background trapped between vines or moss on a tile sheet.
---

# Sprite pixelate

Raw AI video in, a folder of finished pixel-art frames out. The user has settled this process; several earlier versions were rejected
because a step was swapped for something "equivalent" (averaging instead of nearest neighbour, blocks where none were wanted). So follow the
steps as written, let the user choose the five settings, and show one frame before running the rest.

Program: `scripts/pixelate.py` (steps in `scripts/steps.py`). Run it with `E:/Scripts/ps1-tex/venv/Scripts/python.exe`, which has
everything including BiRefNet. Sources are only read. Below, `PX` = that python + the full path of `pixelate.py`.

**Tile sheet instead of a character?** Go to "Tile sheets" at the end; none of the steps or questions below apply.

## Before anything runs

### 1. Get the files
Needed: the videos or frame folders, and a name for the output folder. Ask for what is missing. Use the untouched originals, not a GIF,
a preview or frames that were resized already. If the user has the picture the video was started from, take it too (`--start`): it gives a
better art-pixel reading and the character's true colours.

### 2. Check them
    PX check --out <new folder> [--start <picture>] <video or folder> ...
Seconds per clip, CPU. It prints size, background, art-pixel size (video pixels per art pixel), which scale x density fits, and tries the
colour key alone on every frame. It creates the work folder `_<name>_work` beside the output, with `job.json` (= JOB below).

**Look at `check_colour_key.png`** (worst frames of all clips, on light blue) before suggesting anything about BiRefNet:
- needed: holes in armour, steel or skin, missing limbs, haze or shadow left around him, an uneven background. Usual on GREY.
- not needed: body whole, only real gaps see-through. Usual on flat GREEN. Loose pieces that are effects or dust are fine.

### 3. Ask the user
One AskUserQuestion call with these four questions, the suggested answer first with "(Recommended)" and the reason from the check in its
description. Always ask, also for a known character; skip only what the user already said in this request.

| Question | Options | Suggest |
|---|---|---|
| Resize scale | 50%, 25%, 12.5%, 100% (Other = any) | the FITS line that matches the character's earlier frames; the table below |
| Pixel density after the resize | x1, x2, x4 (x2 = 2x2 blocks on the same canvas, NOT a bigger picture) | goes with the scale: scale and density together must FIT |
| Background removal | Colour key alone / BiRefNet, the graphics card is free / BiRefNet, but wait: card is busy / BiRefNet on the CPU (slow) | what the check picture showed |
| Final palette | 64 colours, full colour, an existing palette file, another number | the character's own palette file if there is one, so new clips match old ones |

- **BiRefNet always asks for the graphics card first**, and the CPU is only used when the user picks it. The other steps are light CPU work.
- **Warn before going on** when the answer gives `WARN` (`set` prints it): say what breaks in plain words, e.g. "10% of 1280x896 is 128x89.6,
  so pixels come out in mixed sizes", and offer the nearest scale that fits. `OK ... coarser` = detail is lost, `finer` = AI noise stays:
  mention it, no need to stop.
- Art pixel "2 or 4 (unclear)": blurry video reads the same either way. Say so and let the test frame decide.

Known characters (suggestions, still ask):

| Character | Scale, density | Background | Palette |
|---|---|---|---|
| Rock demon | 50% x1, no blocks | green: colour key alone (BiRefNet gave the same cut-out, 39 of 39 frames of one clip) | 64: `E:\Scripts\pixel-animation-toolkit\wan_lora_training\rock_demon_64_palette.png` |
| Red hood | 50% x2 | grey: BiRefNet (steel armour) | full colour |

Store the answers: `PX set JOB scale=50 density=1 birefnet=no palette=64` (palette = number incl. transparent, `full`, or a file).

## The process

Steps 4 to 10 run on ONE frame first (`test`), then on everything (`build`, `finish`).

4. **Raw, full-size frames.** Nothing is resized beforehand. Videos are read with ffmpeg, never `cv2.VideoCapture`: it ignores the BT.709 tag
   and shifts greens and browns.
5. **Shrink with nearest neighbour** to the chosen scale: at 50 % the top-left pixel of every 2x2 is kept. No averaging, no smoothing.
6. **Remove the background.** BiRefNet finds the character, then the colour key catches what it missed; without BiRefNet the colour key does
   it alone. Green mixed into the edges is taken out, green light reflected on him is held to what his clean picture shows, specks go.
   On grey, edge pixels blended with the grey are cleared or take the body colour.
7. **Pixel density.** x1 leaves the pixels alone. For x2 / x4 the centre pixel of each block is kept, and a block counts as ONE pixel until
   it is saved, so that the outline rule sees art pixels, not blocks.
8. **Clean the outline.** A pixel on the outline goes when it is much lighter than the body right behind it. Claws, horns, studs, teeth and
   chains are protected. Specks this cuts loose go too. (Same rule and result as `clean_outline.lua`, but no Aseprite needed.)
9. **Repair frames** by hand where needed. Stop and ask; see below.
10. **Reduce to the palette.** One palette for all clips of the character, so colours do not flicker. No dithering. 64 = 63 + transparent.
11. **Save to a new folder** with nothing but the finished frames in it. Originals stay untouched.

### The test frame
    PX masks JOB --sample --card-is-free        (only with BiRefNet, only after the user said the card is free)
    PX test JOB [--frame CLIP:N]
Look at `test/before_after.png` yourself first: red = what the outline step takes. Red on claws, teeth, a blade or a light trim means it eats
art; so does a warning that the removed pixels are "NOT clearly more" background. Then `set JOB outline=no`, or a higher `contrast=` (default
30). The rule was tuned on the rock demon; red hood was fine as well; anyone new needs this look. For effects-only clips use
`birefnet=no outline=no`, glows are light at the edge by nature.
Then send the picture to the user, say what you saw, and **wait for the OK**. If the look is wrong, ask for one frame as the user would do it
in Alpha-Tools (hand over `test/raw.png`) and match that pixel for pixel; guessing cost several rounds before.

### All frames
    PX masks JOB --card-is-free                  (only with BiRefNet)
    PX build JOB
Look at the sheets in `review/` (frames marked ! stood out; a jump in size can just be a big move) and list what looks broken: missing horn or
hand, melted face, a frame that jumps, effects cut off. Show the user and ask which to repair, which to drop, or none.
Repairs are made in `frames/<clip>/frame_NNN.png`: one pixel per art pixel, full colour, before the palette. Copy the part from a good
neighbouring frame rather than inventing it, keep edges hard (alpha 0 or 255), delete a file to drop that frame. `build` refuses to
overwrite repaired frames. A clip judged from stills has not been watched in motion: say so, or point to `review/<clip>.gif`.

    PX finish JOB
Reads every file back and prints CHECKS. The palette is saved beside the folder as `<name>_palette.png`; use that file for later clips
of the same character.

### Wrapping up
Give the full path of the finished folder. The user mixes up versions that lie side by side, so offer to delete the work folder (never
without a yes; repairs live there). Do not put frames into a Godot project unless asked. The art is private: nothing is uploaded or published.

## Finished frames that only need one step
Point `check` at the folder of cut-out PNGs (transparent background is kept, no keying) and set `scale=100`:
- outline only: `density=` as the frames are, `palette=` their own palette file (or `full`)
- palette only: `outline=no palette=64`

## Aseprite clean-up (requires Aseprite and aseprite-mcp)
For the tile sheets below, when the user wants a finished sprite's outline cleaned in Aseprite, or when an effect painted into the frames has to
come out (next section). The video steps above never need it.
Requires Aseprite and the aseprite-mcp server (https://github.com/diivi/aseprite-mcp). If its `run_lua_script` tool is not there, also not as
a deferred tool, tell the user what is missing; with Aseprite alone the same lines work from a file: `Aseprite.exe -b --script run.lua`.
The scripts are in `aseprite/` in this skill's folder; the notes at the top of each say how it decides. With `run_lua_script`, absolute paths
with forward slashes (SKILL = this skill's folder):

    dofile("SKILL/aseprite/clean_outline.lua")     print(clean("C:/.../in.png", "C:/.../out.png"))
    dofile("SKILL/aseprite/clean_vine_gaps.lua")   print(cleanGaps("C:/.../in.png", "C:/.../out.png", 64))      -- tile size; 128 px tiles: 128, 32, 16

Both write a new file and only clear pixels. Never give the same path for in and out.

## Painted-in effects (slash, trail, burst, glow)
A character's frames often come with an effect drawn into them. Before laying new effects over a character, look for one: a recoloured old
slash under a new one still reads as two slashes, so clear it. `aseprite/clean_effect.lua` does it, from a list of steps per frame:

    dofile("SKILL/aseprite/clean_effect.lua")
    print(cleanEffect("C:/.../swing_07.png", "C:/.../clean/swing_07.png", {
      { "erase", { 140,62, 240,62, 240,120, 199,91 } },                                 -- the slash beside him
      { "paint", { 54,157, 116,177 }, "cloth" },                                       -- where it crossed his trousers
      { "copy", "C:/.../swing_12.png", { 60,126, 172,174 }, 2, -1, true },              -- legs it hid, from a neighbour
      { "blade", 204,94, 182,63, -2 }, { "specks", 12 } },                              -- his sword, from hand to tip
      { colours = { cloth = function(r, g, b) return b - r >= 16 and r < 70 end } }))   -- the character's own colours

1. List the frames from the animations the game plays, not from file names, and look at EVERY one enlarged with rulers (`view_sprite`, scale 4).
   White effects hide among white sleeves and blades. Effects outside the attacks count too (landing dust, breath).
2. Tell the user how many frames have it and which need more than erasing.
3. Put all frames' lists in one Lua file next to the project and write to a new folder; the originals are only read. Start with one frame.
4. Repair in this order: `paint` for a thin line across cloth, `copy` for a hidden limb or legs, the neighbour's whole frame when a burst
   hid his chest (same pose only). `paint` keeps to the colours named: give the cloth's own, or dark edge pixels of the effect get spread.
5. A slash often stands in for the sword. Once it is gone he swings an empty hand: draw the `blade` in the hand that swings, and only one sword.
   Default colours, 4 px width and guard are a katana's on a character about 110 px tall; change them with `set`.
6. Look at every result enlarged on a mid-tone background, fix, run again. Then see them in motion, with the new effect on top.
- `main` keeps the biggest piece, and a big slash can be bigger than the character. Use `keep` with a rough shape round him first.
- Same picture size, same place, same frame count, or he jumps in the game. Check that no hit box is measured from the picture.
- The `run_lua_script` tool stops after 60 s: about 100 frames at a time.

## Tile sheets
Flat dark background shut in by vines or moss. No resize, no palette, no questions about them. Use `clean_vine_gaps.lua` as above, then
`check_vine_gaps.py` beside it. `C:\Scripts\aseprite\README.md` (this PC only) lists which sheets are done. What matters:
- The colour test fits Mossy Ruins only. For another sheet look at its darkest colours first.
- Mossy Ruins Block 2, `sheet_*` and `packed_*` fade to black on purpose. The script stops on them; leave it so.
- Work on a copy, show before and after on a light background, back up before replacing a sheet in use (Godot closed), rebuild the
  plant-sway mask if the layer has one.
