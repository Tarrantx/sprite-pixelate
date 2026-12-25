"""AI video of a character -> clean pixel-art frames. The program behind the sprite-pixelate skill (SKILL.md has the workflow).

  python pixelate.py check  --out OUT_FOLDER [--start PICTURE] SOURCE [SOURCE ...]
                                                                     measure the files, try the colour key alone, write the job file
  python pixelate.py set    JOB key=value ...                        store the user's answers (scale density birefnet palette outline ...)
  python pixelate.py masks  JOB [--sample] --card-is-free            BiRefNet on the GPU (or --cpu, only when the user asked for the CPU)
  python pixelate.py test   JOB [--frame CLIP:N]                     one frame, before and after
  python pixelate.py build  JOB                                      all frames up to the outline step -> editable PNGs + review sheets
  python pixelate.py finish JOB [--replace]                          palette, blocks, the finished folder, checks

SOURCE = a video, a folder of PNG frames, or a folder of videos / frame folders. JOB = the job.json that check prints.
Everything except the finished frames goes to the work folder beside OUT_FOLDER. Sources are only ever read.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import steps as S  # noqa: E402

BG_ENGINE = r"E:\Scripts\ps1-tex\gui"       # bg_engine.py = BiRefNet, models cached in ps1-tex\models
LIGHT, SLATE = (190, 225, 255), (52, 56, 74)
WORKERS = 6


# ------------------------------------------------------------------ job file
def load(path):
    job = json.load(open(path, encoding="utf-8"))
    job["work"] = os.path.dirname(os.path.abspath(path))
    return job


def save(job):
    json.dump({k: v for k, v in job.items() if k != "work"}, open(os.path.join(job["work"], "job.json"), "w", encoding="utf-8"), indent=1)


def answered(job):
    miss = [k for k in ("scale", "density", "birefnet", "palette") if job.get(k) is None]
    if miss:
        sys.exit(f"STOP: not answered yet: {', '.join(miss)}. Ask the user, then: pixelate.py set JOB {' '.join(m + '=...' for m in miss)}")


def find_clips(sources):
    found = []
    for s in sources:
        s = os.path.abspath(s)
        if os.path.isfile(s):
            found.append(s)
            continue
        if not os.path.isdir(s):
            sys.exit(f"STOP: {s} does not exist")
        inside = sorted((os.path.join(s, n) for n in os.listdir(s)), key=S.natural)
        clips = [p for p in inside if p.lower().endswith(S.VIDEO)] + [p for p in inside if os.path.isdir(p) and S.pngs(p)]
        if S.pngs(s) and clips:
            sys.exit(f"STOP: {s} holds loose PNGs as well as {len(clips)} clips. Name the clips or the frame folder you want.")
        found += [s] if S.pngs(s) else clips
    if not found:
        sys.exit("STOP: no videos or PNG frames found")
    names, out = {}, []
    for p in found:
        n = re.sub(r"_\d{5}_?$", "", os.path.splitext(os.path.basename(p))[0] if os.path.isfile(p) else os.path.basename(p))
        n = re.sub(r"[^\w\-.]+", "_", n)
        if n in names:
            n = os.path.basename(os.path.dirname(p)) + "_" + n
        while n in names:
            n += "_b"
        names[n] = p
        out.append(dict(name=n, src=p))
    return out


# ------------------------------------------------------------------ pictures
def on(a, colour=LIGHT):
    im = Image.fromarray(a, "RGBA")
    return Image.alpha_composite(Image.new("RGBA", im.size, colour + (255,)), im).convert("RGB")


def box_of(solid, pad=8):
    ys, xs = np.nonzero(solid)
    if not len(ys):
        return 0, 0, solid.shape[1], solid.shape[0]
    return max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad + 1, solid.shape[1]), min(ys.max() + pad + 1, solid.shape[0])


def sheet(rows, path, height=520):
    """rows of (label, picture); every picture enlarged by a whole number, never smoothed, except big ones that must shrink to fit."""
    font, out = None, []
    for row in rows:
        cells = []
        for label, im in row:
            k = height // im.height
            im = im.resize((im.width * k, im.height * k), Image.NEAREST) if k >= 1 else im.resize((max(1, im.width * height // im.height), height), Image.LANCZOS)
            c = Image.new("RGB", (max(im.width, 8 * len(label)) + 10, height + 24), (24, 24, 24))
            c.paste(im, (5, 20))
            ImageDraw.Draw(c).text((5, 4), label, fill=(255, 220, 130), font=font)
            cells.append(c)
        r = Image.new("RGB", (sum(c.width for c in cells), height + 24), (24, 24, 24))
        x = 0
        for c in cells:
            r.paste(c, (x, 0))
            x += c.width
        out.append(r)
    full = Image.new("RGB", (max(r.width for r in out), sum(r.height for r in out)), (24, 24, 24))
    y = 0
    for r in out:
        full.paste(r, (0, y))
        y += r.height
    full.save(path)
    print("picture:", path)


# ------------------------------------------------------------------ check
def look(clip):
    """One clip: size, background, art pixel size, and how the colour key does without BiRefNet, frame by frame."""
    fr = S.read_clip(clip["src"])
    n, h, w = fr.shape[:3]
    art = S.art_pixel(fr[0])
    fps, tag = S.probe(clip["src"])[2:] if os.path.isfile(clip["src"]) else (None, "png")
    r = dict(name=clip["name"], frames=n, w=w, h=h, fps=fps, tag=tag, art=art)
    if fr.shape[3] == 4:
        return dict(r, kind="cut out already", bg=None, bad=[])
    bg = S.background(fr[0])
    k = S.kind(bg)
    scale = 50 if w % 2 == 0 and h % 2 == 0 else 100
    bad, areas = [], []
    for i, f in enumerate(fr):
        small, b = S.nearest(f, scale), S.background(f)
        a = S.character(None, S.for_mask(f, scale))
        if k in ("grey", "colour"):
            _, a = S.grey_edges(small, a, b)
            tint = (np.abs(small.astype(np.float32) - b).max(2) < 40)
        else:
            sh = S.share(small, b, k)
            a &= sh <= S.HALF
            tint = sh > 0.15
        a = S.drop_specks(a)
        total = max(int(a.sum()), 1)
        lab, m = ndimage.label(a, S.N8)
        loose = total - int(np.bincount(lab.ravel())[1:].max()) if m else 0
        deep = ndimage.binary_erosion(a, iterations=3)
        holes = ndimage.binary_fill_holes(a) & ~a
        off = np.abs(S.border(f) - b).max(1)
        uneven = float(np.percentile(off[off <= S.NOT_BG], 95))             # the background itself, not him touching the edge
        rim = [bool(v.sum() >= 3) for v in (a[0], a[-1], a[:, 0], a[:, -1])]
        areas.append(total)
        bad.append(dict(frame=i, loose=round(100 * loose / total, 1), haze=round(100 * float((tint & deep).sum()) / total, 1),
                        holes=round(100 * float(holes.sum()) / total, 1), uneven=round(uneven, 1), cut=rim))
    med = np.median(areas)
    for b_, s in zip(bad, areas):
        b_["size"] = round(100 * s / med)
    return dict(r, kind=k, bg=[int(v) for v in bg], bad=bad)


def worst(rs, n=8):
    """The frames that look most suspicious, a couple for each way a colour key goes wrong."""
    rows = [(r["name"], b) for r in rs for b in r["bad"]]
    pick = []
    for key in (lambda b: b["haze"], lambda b: b["loose"], lambda b: b["holes"], lambda b: abs(b["size"] - 100)):
        got = 0
        for name, b in sorted(rows, key=lambda t: -key(t[1])):
            if got == n // 4 or key(b) == 0:
                break
            if not any(p[0] == name and abs(p[1]["frame"] - b["frame"]) < 4 for p in pick):
                pick.append((name, b))
                got += 1
    return pick


def check(o):
    out = os.path.abspath(o.out)
    clips = find_clips(o.sources)
    for c in clips:
        if os.path.normcase(out) in (os.path.normcase(c["src"]), os.path.normcase(os.path.dirname(c["src"]))):
            sys.exit("STOP: the output folder is the source folder. Finished frames get a new folder of their own.")
    work = os.path.join(os.path.dirname(out), f"_{os.path.basename(out)}_work")
    if os.path.exists(os.path.join(work, "job.json")) and not o.again:
        sys.exit(f"STOP: {work} already holds a job. Carry on with its job.json, or pass --again to start over (its frames and repairs go).")
    if os.path.isdir(work):
        shutil.rmtree(work)
    os.makedirs(work)
    t0 = time.time()
    with Pool(min(WORKERS, len(clips))) as pool:
        rs = pool.map(look, clips, chunksize=1)
    job = dict(work=work, out=out, clips=clips, scale=None, density=None, birefnet=None, palette=None, outline=True, contrast=30, specks=8, spill="auto")
    sizes = sorted({(r["w"], r["h"]) for r in rs})
    start = None
    if o.start:
        st = np.asarray(Image.open(o.start).convert("RGB"))
        start = S.art_pixel(st)
        job["spill"] = os.path.abspath(o.start) if S.kind(S.background(st)) == "green" else "auto"
        print(f"start picture {st.shape[1]}x{st.shape[0]}: art pixel {' or '.join(map(str, start[0])) or '-'} ({start[1]})")
    print(f"{len(clips)} clip(s), {sum(r['frames'] for r in rs)} frames, checked in {time.time() - t0:.0f} s")
    for r in rs:
        print(f"  {r['name']}: {r['frames']} frames {r['w']}x{r['h']}, {r['fps']} fps, colours {r['tag']}, background {r['kind']} {r['bg'] or ''}, "
              f"art pixel {' or '.join(map(str, r['art'][0])) or '-'} ({r['art'][1]}){'' if r['art'][2] else ', its grid does NOT start at 0,0'}")
        if r["tag"] in ("untagged", "unknown"):
            print("    ! no colour tag: ffmpeg assumes BT.601, compare the colours of the test frame with the video")
    if os.path.isdir(out) and os.listdir(out):
        print(f"  ! {out} already has files in it: pick another name, or finish needs --replace")
    print("\nSCALE x DENSITY (art pixel = video pixels per art pixel, all clips of one size taken together)")
    for w, h in sizes:
        art, sure = S.pool_art([r["art"] for r in rs if (r["w"], r["h"]) == (w, h)] + ([start] if start and (st.shape[1], st.shape[0]) == (w, h) else []))
        for c, r in zip(clips, rs):
            if (r["w"], r["h"]) == (w, h):
                c.update(w=w, h=h, frames=r["frames"], art=art)
        print(f"  {w}x{h}: art pixel {' or '.join(map(str, art)) or 'not found'} ({sure})")
        rest = {}
        for s in S.SCALES:
            for d in S.DENSITIES:
                lv, why = S.grid(w, h, s, d, art)
                if lv == "FITS":
                    print(f"    FITS  {s:g}% x{d}: {w * s / 100:g}x{h * s / 100:g}, {why}")
                else:
                    rest.setdefault((lv, why if art or lv == "WARN" else "no art grid to compare with"), []).append(f"{s:g}% x{d}")
        for (lv, why), who in rest.items():
            print(f"    {lv:5} {', '.join(who)}: {why}")
    save(job)
    if all(r["kind"] == "cut out already" for r in rs):
        print("\nCOLOUR KEY: not needed, the frames are cut out already -> birefnet=no")
        return
    print("\nCOLOUR KEY ALONE, worst frames (loose = in pieces off the body, haze = background colour inside him, holes = see-through "
          "inside the outline, all % of his area; size = area against the clip's median, %)")
    pick = worst(rs)
    rows, by = [], {c["name"]: c for c in clips}
    for name, b in pick:
        f = S.read_clip(by[name]["src"])[b["frame"]]
        sc = 50 if f.shape[0] % 2 == 0 and f.shape[1] % 2 == 0 else 100
        a = S.frame_art(f, dict(scale=sc, density=1, outline=False))
        x0, y0, x1, y1 = box_of(a[..., 3] > 0, 12)
        z = round(100 / sc)
        raw = Image.fromarray(f[y0 * z:y1 * z, x0 * z:x1 * z, :3]).resize((x1 - x0, y1 - y0), Image.LANCZOS)
        rows.append([(f"{name} f{b['frame']}", raw), ("colour key alone", on(a[y0:y1, x0:x1]))])
        print(f"  {name} frame {b['frame']}: loose {b['loose']}, haze {b['haze']}, holes {b['holes']}, size {b['size']}")
    un = max(b["uneven"] for r in rs for b in r["bad"])
    print(f"  background evenness: worst frame's border strays {un:g} levels from flat" + (" (uneven or lit: BiRefNet is safer)" if un > 24 else ""))
    for r in rs:
        cut = {side: [b["frame"] for b in r["bad"] if b["cut"][j]] for j, side in enumerate(("top", "bottom", "left", "right"))}
        for side, fr in cut.items():
            if fr:
                print(f"  ! {r['name']}: something runs off the {side} edge in {len(fr)} frame(s), from f{fr[0]}: cut off in the video itself")
    if any(r["kind"] in ("grey", "colour") for r in rs):
        print("  the background is not a screen colour: art of a similar grey can go with it, BiRefNet first is the standing rule")
    if rows:
        sheet([sum(rows[i:i + 2], []) for i in range(0, len(rows), 2)], os.path.join(work, "check_colour_key.png"), max(im.height for r in rows for _, im in r))
    print("\nJOB:", os.path.join(work, "job.json"))


# ------------------------------------------------------------------ set
def set_(o):
    job = load(o.job)
    for kv in o.values:
        k, v = kv.split("=", 1)
        if k == "scale":
            v = float(v.strip("%"))
        elif k in ("density", "specks", "contrast"):
            v = int(v.lower().lstrip("x"))
        elif k == "art":                                                    # the user knows the art pixel size better than the check
            v = [int(v)]
        elif k in ("birefnet", "outline"):
            v = v.lower() in ("yes", "true", "on", "1")
        elif k == "palette":
            v = "full" if v.lower() in ("full", "none") else int(v) if v.isdigit() else os.path.abspath(v)
            if isinstance(v, int) and not 2 <= v <= 256:
                sys.exit("STOP: palette = 2 to 256 colours, 'full', or a palette file")
            if isinstance(v, str) and v != "full":
                print(f"palette file: {len(S.load_palette(v))} colours + transparent")
        elif k == "spill":
            v = v if v in ("auto", "off") else os.path.abspath(v)
        elif k.startswith("masks:"):                                        # masks:CLIP=folder = masks that exist already
            c = next(c for c in job["clips"] if c["name"] == k[6:])
            c["masks"] = os.path.abspath(v)
            continue
        else:
            sys.exit(f"STOP: no setting called {k}")
        job[k] = v
    save(job)
    print({k: job[k] for k in ("scale", "density", "birefnet", "palette", "outline", "contrast", "specks", "spill")})
    if job["scale"] and job["density"]:
        for w, h, art in sorted({(c["w"], c["h"], tuple(job.get("art") or c["art"])) for c in job["clips"]}):
            lv, why = S.grid(w, h, job["scale"], job["density"], art)
            print(f"  {w}x{h}: {lv} {why}")


# ------------------------------------------------------------------ frames
def ready(job):
    """The job with the green-reflection limits worked out (green backgrounds only)."""
    job = dict(job)
    if job["spill"] == "off":
        job["spill"] = None
    elif isinstance(job["spill"], str):
        if job["spill"] == "auto":
            ref = [f for f in (S.read_clip(c["src"])[0] for c in job["clips"][:12]) if f.shape[2] == 3]
        else:
            ref = [np.asarray(Image.open(job["spill"]).convert("RGB"))]
        green = [f for f in ref if S.kind(S.background(f)) == "green"]
        job["spill"] = S.spill_limits(green) if green else None
        if green:
            print("green light on him:", f"held to G-R <= {job['spill'][0]:g}, B-R <= {job['spill'][1]:g}" if job["spill"] else
                  "left alone, he has green or blue of his own")
    return job


def mask_dir(job, c):
    return c.get("masks") or os.path.join(job["work"], "masks", c["name"])


def mask_of(job, c, i):
    if not job["birefnet"]:
        return None
    f = os.path.join(mask_dir(job, c), f"frame_{i:03d}.png")
    if not os.path.exists(f):
        sys.exit(f"STOP: no BiRefNet mask for {c['name']} frame {i}. Run masks first (ask the user whether the card is free).")
    return np.asarray(Image.open(f).convert("L")).astype(np.float32)


def test_frame(job, arg=None):
    if arg:
        name, i = arg.rsplit(":", 1)
        c = next((c for c in job["clips"] if c["name"] == name), None)
        if not c or not 0 <= int(i) < c["frames"]:
            sys.exit(f"STOP: no frame {arg}. Clips: {', '.join(x['name'] for x in job['clips'])}")
        return c, int(i)
    c = job["clips"][0]
    return c, c["frames"] // 2


def sample(job, arg=None, n=24):
    """The test frame + frames spread over all clips, so the test's palette is close to the final one."""
    c, i = test_frame(job, arg)
    want = {(c["name"], i)}
    k = len(job["clips"])
    for j, x in enumerate(job["clips"] if k <= n else job["clips"][::-(-k // n)]):
        m, per = x["frames"], max(1, n // k)
        want |= {(x["name"], int((q + 0.5) * m / per)) for q in range(per)}
    return want


def masks(o):
    job = load(o.job)
    answered(job)
    if not job["birefnet"]:
        sys.exit("STOP: this job has birefnet=no")
    if not (o.card_is_free or o.cpu):
        sys.exit("STOP: ask the user whether the GPU is free, then pass --card-is-free. --cpu only when the user asked for the CPU.")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")                            # the models are cached; online it re-downloads when the repo moves
    sys.path.insert(0, BG_ENGINE)
    import bg_engine
    dev = "cpu" if o.cpu else bg_engine.pick_device()
    if dev == "cpu" and not o.cpu:
        sys.exit("STOP: no GPU found. Not falling back to the CPU; ask the user.")
    want, t0, n = sample(job, o.frame) if o.sample else None, time.time(), 0
    print("BiRefNet Lite on", dev, flush=True)
    for c in job["clips"]:
        if c.get("masks"):
            continue
        fr, od = S.read_clip(c["src"]), mask_dir(job, c)
        os.makedirs(od, exist_ok=True)
        size = f"{job['scale']}"
        note = os.path.join(od, "scale.txt")                                # masks belong to one resize scale
        if os.path.exists(note) and open(note).read() != size:
            shutil.rmtree(od)
            os.makedirs(od)
        open(note, "w").write(size)
        for i, raw in enumerate(fr):
            f = os.path.join(od, f"frame_{i:03d}.png")
            if os.path.exists(f) or (want and (c["name"], i) not in want):
                continue
            im = Image.fromarray(S.for_mask(raw[..., :3], job["scale"]).astype(np.uint8))
            m = bg_engine.segment(im, "Lite (fast)", dev, 1024)
            bg_engine.postprocess_mask(m, threshold=0, min_alpha=16, feather=0, grow=-1).save(f)
            n += 1
        print(f"  {c['name']}: {n} masks so far, {time.time() - t0:.0f} s", flush=True)
    print(f"masks done: {n} in {time.time() - t0:.0f} s")


def palette_for(job, frames=None, counts=None):
    p = job["palette"]
    if p == "full":
        return None
    if isinstance(p, str):
        return S.load_palette(p)
    k, c = counts if counts else S.count_colours(frames)
    return S.make_palette(k, c, p - 1)                                      # one of the colours is transparent


def green_note(before, after, green):
    """Did the outline step take leftovers or art? Leftovers still hold clearly more of the screen colour than the outline that stays."""
    gone = (before[..., 3] > 0) & (after[..., 3] == 0)
    stay = S.rim(before) & ~gone
    if not gone.any() or not green.any():
        return int(gone.sum()), None, None
    return int(gone.sum()), 100 * float(green[gone].mean()), 100 * float(green[stay].mean())


def test(o):
    job = load(o.job)
    answered(job)
    c, i = test_frame(job, o.frame)
    run, by = ready(job), {x["name"]: x for x in job["clips"]}
    raw = S.read_clip(c["src"])[i]
    art, before, green = S.frame_art(raw, run, mask_of(job, c, i), full=True)
    pool, cache = [art], {}
    if isinstance(job["palette"], int):
        for name, j in sorted(sample(job, o.frame)):
            if name not in cache:
                cache = {name: S.read_clip(by[name]["src"])}
            pool.append(S.frame_art(cache[name][j], run, mask_of(job, by[name], j)))
    pal, d = palette_for(job, pool), job["density"]
    fin = art if pal is None else np.dstack([np.vstack([[[0, 0, 0]], pal]).astype(np.uint8)[S.to_index(art, cKDTree(S.oklab(pal)))], art[..., 3]])
    od = os.path.join(job["work"], "test")
    os.makedirs(od, exist_ok=True)
    Image.fromarray(raw[..., :3]).save(os.path.join(od, "raw.png"))
    Image.fromarray(S.grow(fin, d), "RGBA").save(os.path.join(od, "finished_frame.png"))
    gone = (before[..., 3] > 0) & (art[..., 3] == 0)
    mark = np.asarray(on(before)).copy()
    mark[gone] = (255, 0, 0)
    x0, y0, x1, y1 = box_of(before[..., 3] > 0, 6)
    z = 100 / job["scale"] * d
    crop = Image.fromarray(raw[int(y0 * z):int(y1 * z), int(x0 * z):int(x1 * z), :3])
    sheet([[(f"raw video, {c['name']} f{i}", crop), ("background off, outline pixels to go in red", Image.fromarray(mark[y0:y1, x0:x1]))],
           [("outline cleaned, all colours", on(art[y0:y1, x0:x1])), ("finished: " + ("full colour" if pal is None else f"{len(pal)} colours + transparent"), on(fin[y0:y1, x0:x1]))]],
          os.path.join(od, "before_after.png"), 760)
    print("finished frame at true size:", os.path.join(od, "finished_frame.png"), f"({fin.shape[1] * d}x{fin.shape[0] * d})")
    n, g, s = green_note(before, art, green)
    print(f"outline: {n} pixels removed of {int((before[..., 3] > 0).sum())}" + ("" if g is None else
          f"; they still hold {g:.0f} % background colour, the outline that stays {s:.0f} %" + ("" if g > 1.5 * s else "  <- NOT clearly more: it may be eating art, look at the red pixels")))
    if pal is not None and isinstance(job["palette"], int):
        print("the palette here comes from sample frames; the final one from every frame, so shades can move slightly")


def digest(a):
    return hashlib.md5(a.tobytes() + str(a.shape).encode()).hexdigest()


def build_one(args):
    c, job = args
    fr, od = S.read_clip(c["src"]), os.path.join(job["work"], "frames", c["name"])
    os.makedirs(od)
    seq, st = [], []
    for i, raw in enumerate(fr):
        a, before, green = S.frame_art(raw, job, mask_of(job, c, i), full=True)
        Image.fromarray(a, "RGBA").save(os.path.join(od, f"frame_{i:03d}.png"))
        lab, n = ndimage.label(a[..., 3] > 0, S.N8)
        big = np.sort(np.bincount(lab.ravel())[1:])[::-1] if n else [0]
        st.append(dict(area=int((a[..., 3] > 0).sum()), loose=int(sum(big[1:])), pieces=int(n), gone=green_note(before, a, green)))
        seq.append(a)
    ar = np.array([s["area"] for s in st], float)
    flags = []
    mid = np.array([np.median(ar[max(0, i - 2):i + 3]) for i in range(len(ar))])
    usual = np.percentile(np.abs(ar - mid) / np.maximum(mid, 1), 80)             # a run or a big swing changes size all the time
    for i, s in enumerate(st):
        near = mid[i]
        lo = np.median([x["loose"] for x in st[max(0, i - 2):i + 3]])
        if s["area"] == 0:
            flags.append((i, "empty"))
        elif abs(ar[i] - near) > max(0.08, 2 * usual) * near:
            flags.append((i, f"size jumps {100 * (ar[i] / near - 1):+.0f} %"))
        elif s["loose"] > lo + 40:
            flags.append((i, f"{s['loose']} px in loose pieces"))
    x0, y0, x1, y1 = box_of(np.any([a[..., 3] > 0 for a in seq], 0), 2)
    cells = [(f"f{i}" + (" !" if any(f[0] == i for f in flags) else ""), on(a[y0:y1, x0:x1])) for i, a in enumerate(seq)]
    cols = max(1, min(8, 2400 // (x1 - x0 + 10)))
    import contextlib
    import io
    rv = os.path.join(job["work"], "review")
    with contextlib.redirect_stdout(io.StringIO()):
        for p in range(0, len(cells), cols * 4):
            part = cells[p:p + cols * 4]
            sheet([part[j:j + cols] for j in range(0, len(part), cols)], os.path.join(rv, f"{c['name']}_{p // (cols * 4) + 1}.png"), max(y1 - y0, 160))
    big = np.stack([np.asarray(on(a[y0:y1, x0:x1], SLATE)) for a in seq])
    fps = S.probe(c["src"])[2] if os.path.isfile(c["src"]) else 24
    g = [Image.fromarray(x).resize((x.shape[1] * 2, x.shape[0] * 2), Image.NEAREST) for x in big]
    g[0].save(os.path.join(rv, c["name"] + ".gif"), save_all=True, append_images=g[1:], duration=max(20, round(1000 / (fps or 24))), loop=0)
    return c["name"], len(seq), flags, [s["gone"] for s in st], [digest(a) for a in seq]


def repaired(job):
    """Frames changed or taken out by hand since the build."""
    f = os.path.join(job["work"], "built.json")
    if not os.path.exists(f):
        return {}
    out = {}
    for name, ds in json.load(open(f))["frames"].items():
        for i, h in enumerate(ds):
            p = os.path.join(job["work"], "frames", name, f"frame_{i:03d}.png")
            if not os.path.exists(p):
                out.setdefault(name, []).append((i, "dropped"))
            elif digest(np.asarray(Image.open(p).convert("RGBA"))) != h:
                out.setdefault(name, []).append((i, "changed"))
    return out


def build(o):
    job = load(o.job)
    answered(job)
    rep = repaired(job)
    if rep and not o.discard_repairs:
        sys.exit(f"STOP: these frames were repaired by hand and a new build would lose them: {rep}. --discard-repairs if that is meant.")
    for s in ("frames", "review"):
        shutil.rmtree(os.path.join(job["work"], s), ignore_errors=True)
        os.makedirs(os.path.join(job["work"], s))
    run, t0 = ready(job), time.time()
    if job["birefnet"]:
        for c in job["clips"]:
            have = len(S.pngs(mask_dir(job, c)))
            if have != c["frames"]:
                sys.exit(f"STOP: {c['name']} has {have} masks for {c["frames"]} frames. Run masks without --sample first (GPU: ask).")
    with Pool(min(WORKERS, len(job["clips"]))) as pool:
        rs = pool.map(build_one, [(c, run) for c in job["clips"]], chunksize=1)
    json.dump(dict(frames={r[0]: r[4] for r in rs}, settings={k: job[k] for k in ("scale", "density")}), open(os.path.join(job["work"], "built.json"), "w"))
    print(f"{sum(r[1] for r in rs)} frames in {time.time() - t0:.0f} s, one pixel per art pixel, full colour")
    for name, n, flags, gone, _ in rs:
        g = [x for x in gone if x[1] is not None]
        t = sum(x[0] for x in gone)
        ev = f", removed {np.average([x[1] for x in g], weights=[x[0] for x in g]):.0f} % background colour, kept {np.mean([x[2] for x in g]):.0f} %" if g else ""
        print(f"  {name}: {n} frames; outline {t} px removed{ev}; look at: " + ("; ".join(f"f{i} {w}" for i, w in flags) or "nothing stood out"))
    print("frames to repair:", os.path.join(job["work"], "frames"), "\nsheets + GIFs to look at:", os.path.join(job["work"], "review"))


def finish_one(args):
    name, job, pal = args
    src, od, d = os.path.join(job["work"], "frames", name), os.path.join(job["out"], name), job["density"]
    os.makedirs(od)
    tree = cKDTree(S.oklab(pal)) if pal is not None else None
    full = np.vstack([[[0, 0, 0]], pal]).astype(np.uint8) if pal is not None else None
    bad, err, px, used = [], 0.0, 0, set()
    for n, f in enumerate(S.pngs(src)):
        a = np.asarray(Image.open(f).convert("RGBA")).copy()
        half = (a[..., 3] > 0) & (a[..., 3] < 255)
        a[..., 3] = np.where(a[..., 3] >= 128, 255, 0)
        a[a[..., 3] == 0] = 0
        p = os.path.join(od, f"frame_{n:03d}.png")
        if pal is None:
            Image.fromarray(S.grow(a, d), "RGBA").save(p)
        else:
            im = Image.fromarray(S.grow(S.to_index(a, tree), d), "P")
            im.putpalette(full.tobytes())
            im.save(p, transparency=0, optimize=False)
        b = np.asarray(Image.open(p).convert("RGBA"))                       # read back what was written
        s = b[::d, ::d]
        if (S.grow(s, d) != b).any() or ((s[..., 3] > 0) != (a[..., 3] > 0)).any() or half.any():
            bad.append((n, "soft edges in a repair, made hard" if half.any() else "blocks or cut-out differ"))
        m = a[..., 3] > 0
        used |= set(map(tuple, np.unique(s[m][:, :3], axis=0)))
        err += float(np.abs(s[m][:, :3].astype(int) - a[m][:, :3]).mean(1).sum())
        px += int(m.sum())
    return name, len(S.pngs(od)), len(S.pngs(src)), bad, err, px, used


def one_count(f):
    a = np.asarray(Image.open(f).convert("RGBA"))
    return S.count_colours([a])


def finish(o):
    job = load(o.job)
    answered(job)
    bf = os.path.join(job["work"], "built.json")
    if not os.path.exists(bf):
        sys.exit("STOP: nothing built yet")
    built = json.load(open(bf))
    if built["settings"] != {k: job[k] for k in ("scale", "density")}:
        sys.exit("STOP: scale or density changed since the build. Build again.")
    out, t0 = job["out"], time.time()
    if os.path.isdir(out) and os.listdir(out):
        if not o.replace:
            sys.exit(f"STOP: {out} is not empty. Ask the user before passing --replace.")
        stray = [n for n in os.listdir(out) if n not in built["frames"]]
        if stray:
            sys.exit(f"STOP: {out} holds things this job did not make ({', '.join(stray[:6])}). Pick another folder.")
        shutil.rmtree(out)
    os.makedirs(out)
    names = [c["name"] for c in job["clips"]]
    files = [f for n in names for f in S.pngs(os.path.join(job["work"], "frames", n))]
    pal, pal_file = None, None
    with Pool(WORKERS) as pool:
        if isinstance(job["palette"], int):
            total = {}
            for k, c in pool.imap_unordered(one_count, files, chunksize=8):
                for a, b in zip(k.tolist(), c.tolist()):
                    total[a] = total.get(a, 0) + b
            ks = np.array(sorted(total), np.int64)
            pal = palette_for(job, counts=(ks, np.array([total[k] for k in ks.tolist()], np.int64)))
        elif job["palette"] != "full":
            pal = palette_for(job)
        rs = pool.map(finish_one, [(n, job, pal) for n in names], chunksize=1)
    if pal is not None:
        pal_file = out.rstrip("\\/") + "_palette.png"
        S.save_swatch(pal, pal_file)
    rep = repaired(job)
    used = set().union(*(r[6] for r in rs))
    others = [f for _, _, fs in os.walk(out) for f in fs if not f.endswith(".png")]
    print(f"{len(rs)} clip(s), {sum(r[1] for r in rs)} frames -> {out} ({time.time() - t0:.0f} s)")
    print(f"  blocks {job['density']}x{job['density']}, " + ("full colour" if pal is None else f"palette {len(pal)} colours + transparent, {len(used)} used, one for all clips -> {pal_file}"))
    print(f"  mean colour change {sum(r[4] for r in rs) / max(sum(r[5] for r in rs), 1):.2f} of 255; repaired by hand: {rep or 'none'}")
    problems = [f"{r[0]}: {r[1]} of {r[2]} frames" for r in rs if r[1] != r[2]] + [f"{r[0]} f{n}: {w}" for r in rs for n, w in r[3]] + others
    print("  CHECKS: " + ("; ".join(problems) if problems else "every frame there, cut-outs unchanged, blocks on the grid, nothing but PNG frames in the folder"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check"); p.add_argument("--out", required=True); p.add_argument("--start"); p.add_argument("--again", action="store_true"); p.add_argument("sources", nargs="+")
    p = sub.add_parser("set"); p.add_argument("job"); p.add_argument("values", nargs="+")
    p = sub.add_parser("masks"); p.add_argument("job"); p.add_argument("--sample", action="store_true"); p.add_argument("--frame")
    p.add_argument("--card-is-free", action="store_true"); p.add_argument("--cpu", action="store_true")
    p = sub.add_parser("test"); p.add_argument("job"); p.add_argument("--frame")
    p = sub.add_parser("build"); p.add_argument("job"); p.add_argument("--discard-repairs", action="store_true")
    p = sub.add_parser("finish"); p.add_argument("job"); p.add_argument("--replace", action="store_true")
    o = ap.parse_args()
    {"check": check, "set": set_, "masks": masks, "test": test, "build": build, "finish": finish}[o.cmd](o)
