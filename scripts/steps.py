"""The picture steps of the sprite-pixelate skill. pixelate.py is the program; nothing here writes files except save_swatch.

Order for one frame (frame_art): shrink (nearest neighbour) -> background off -> density -> outline clean. The result holds ONE pixel per
art pixel. The palette and the enlarging to x2 / x4 blocks happen at the very end (pixelate.py finish), after any repairs.
Where the numbers come from: rock demon and red hood clips, 2026-11 to 2026-12 (E:/Scripts/pixel-animation-toolkit).
"""
import glob
import json
import os
import re
import subprocess

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

VIDEO = (".mp4", ".webm", ".mov", ".mkv", ".avi", ".gif")
N8 = np.ones((3, 3), bool)
HALF = 0.5              # a pixel with over half of the background's green in it is background
NEAR, NOT_BG = 2, 40    # colour key beside BiRefNet's mask: within 2 px of it, and this far from the background colour
SCALES, DENSITIES = (100, 50, 25, 12.5), (1, 2, 4)


# ------------------------------------------------------------------ reading
def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,color_space,r_frame_rate", "-of", "json", path], capture_output=True, text=True, check=True)
    s = json.loads(r.stdout)["streams"][0]
    n, d = (s.get("r_frame_rate") or "0/1").split("/")
    return s["width"], s["height"], round(float(n) / float(d or 1), 2), s.get("color_space", "untagged")


def natural(p):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", os.path.basename(p))]


def pngs(folder):
    return sorted(glob.glob(os.path.join(glob.escape(folder), "*.png")), key=natural)


def read_clip(src):
    """All frames, untouched and full size: uint8 (n, h, w, 3), or (n, h, w, 4) when a frame folder is already cut out.
    Videos go through ffmpeg: it obeys the BT.709 tag, cv2.VideoCapture reads those files as BT.601 (greens and browns shift)."""
    if os.path.isdir(src):
        ims = [Image.open(f) for f in pngs(src)]
        assert ims, f"no PNG frames in {src}"
        assert len({i.size for i in ims}) == 1, f"frames of different sizes in {src}"
        a = np.stack([np.asarray(i.convert("RGBA")) for i in ims])
        return a if (a[..., 3] < 255).any() else a[..., :3]
    w, h = probe(src)[:2]
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", src, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


# ------------------------------------------------------------------ the grid
def art_pixel(frame):
    """Video pixels per art pixel, from where the hard edges sit. -> (candidates, how sure, grid starts at 0?)
    Tried on 30 red hood clips (4) and 17 demon clips (2), 2026-12-25: a crisp 4 shows clearly, a blurred 4 reads just like a 2. So the
    answer is only 'clear' for the crisp case; pool the clips of one character, or measure the start picture."""
    f = frame[..., :3].astype(np.float32)
    ds = [np.abs(np.diff(f, axis=ax)).max(2) for ax in (1, 0)]

    def score(p, thr):
        out, ph = [], []
        for d, ax in zip(ds, (0, 1)):
            e = np.where(d > thr, d, 0).sum(ax)
            s = [e[k::p].sum() / max(e.sum(), 1) for k in range(p)]
            out.append((max(s) - 1 / p) / (1 - 1 / p))
            ph.append((int(np.argmax(s)) + 1) % p)
        return float(np.mean(out)), not any(ph)

    size = max((2, 3, 5), key=lambda p: score(p, 24)[0])
    base, zero = score(size, 24)
    if base < 0.3 or sum(int((d > 48).sum()) for d in ds) < 200:
        return (), "no grid found", True
    if size != 2:
        return (size,), "clear" if base > 0.6 else "probably", zero
    if score(4, 48)[0] >= 0.75 * score(2, 48)[0]:
        big = 8 if score(8, 48)[0] >= 0.75 * score(4, 48)[0] else 4
        return (big,), "clear", score(big, 48)[1]
    if score(2, 80)[0] >= 0.8 and score(4, 80)[0] <= 0.5 * score(2, 80)[0]:
        return (2,), "probably", zero
    return (2, 4), "unclear", zero


def pool_art(readings):
    """Readings of clips of one character -> one answer. A clear one beats the rest; clear ones that disagree are all kept."""
    for level in ("clear", "probably", "unclear"):
        got = {r[0] for r in readings if r[1] == level}
        if got:
            c = tuple(sorted({v for t in got for v in t}))
            return c, level if len(got) == 1 else "unclear"
    return (), "no grid found"


def grid(w, h, scale, density, art=()):
    """-> (level, reason): FITS / OK / WARN for this canvas, scale (%), density and art pixel size (a tuple of candidates, () = unknown)."""
    step = 100 / scale
    out = (w * scale / 100, h * scale / 100)
    if step < 1:
        return "WARN", "that enlarges the picture; this process only shrinks"
    if abs(step - round(step)) > 1e-9:
        return "WARN", f"keeps one pixel every {step:.4g}: uneven steps, art pixels come out in mixed sizes"
    step = round(step)
    if any(abs(v - round(v)) > 1e-9 for v in out):
        return "WARN", f"{w}x{h} becomes {out[0]:g}x{out[1]:g}: not whole pixels"
    if any(round(v) % density for v in out):
        return "WARN", f"{out[0]:g}x{out[1]:g} does not divide into {density}x{density} blocks"
    if step not in (1, 2, 4, 8) or density not in (1, 2, 4, 8):
        return "WARN", "off the 1 / 2 / 4 / 8 grid the other art uses"
    total = step * density                                                  # video pixels per finished art pixel
    if not art:
        return "OK", f"one finished pixel per {total}x{total} video pixels, no art grid to compare with"
    if total in art:
        return "FITS", f"one finished pixel for each {total}x{total} art pixel of the video" + (f", IF its art pixel is {total}" if len(art) > 1 else "")
    if all(total % a and a % total for a in art):
        return "WARN", f"{total} against an art pixel of {' or '.join(map(str, art))}: does not divide, mixed sizes"
    return ("OK", "finer than the art, AI noise inside the art pixels stays") if total < min(art) else ("OK", "coarser than the art, detail is lost")


def nearest(a, scale):
    """Nearest neighbour, one pixel kept, the top-left of each block (= cv2.INTER_NEAREST, matched on the user's own frame)."""
    h, w = a.shape[:2]
    nh, nw = max(1, int(h * scale / 100)), max(1, int(w * scale / 100))
    y = np.minimum((np.arange(nh) * (100 / scale)).astype(int), h - 1)
    x = np.minimum((np.arange(nw) * (100 / scale)).astype(int), w - 1)
    return a[y][:, x]


def for_mask(raw, scale):
    """The picture BiRefNet and the colour key look at: block median at the shrunk size (steadier than single pixels). Never used for colours."""
    s = 100 / scale
    if s == 1 or abs(s - round(s)) > 1e-9:
        return nearest(raw, scale).astype(np.float32)
    s = round(s)
    h, w = raw.shape[0] // s, raw.shape[1] // s
    b = raw[:h * s, :w * s].reshape(h, s, w, s, 3).transpose(0, 2, 1, 3, 4).reshape(h, w, s * s, 3)
    return np.median(b, axis=2).astype(np.float32)


# ------------------------------------------------------------------ the background
def border(f):
    return np.concatenate([f[0], f[-1], f[:, 0], f[:, -1]]).astype(np.float32)


def background(raw):
    return np.median(border(raw), 0)


def kind(bg):
    r, g, b = (float(v) for v in bg)
    for name, s in (("green", g - max(r, b)), ("blue", b - max(r, g)), ("magenta", min(r, b) - g)):
        if s > 60:
            return name
    return "grey" if max(bg) - min(bg) <= 20 else "colour"


def stick(f, k):
    """How far a pixel stands out in the screen colour."""
    if k == "green":
        return f[..., 1] - np.maximum(f[..., 0], f[..., 2])
    if k == "blue":
        return f[..., 2] - np.maximum(f[..., 0], f[..., 1])
    return np.minimum(f[..., 0], f[..., 2]) - f[..., 1]


def share(f, bg, k):
    """0 = none of the screen colour in the pixel, 1 = as much as the background."""
    return np.clip(stick(f.astype(np.float32), k) / max(float(stick(bg, k)), 1), 0, 1)


def unmix(rgb, bg, k):
    """Takes the screen colour out of blended pixels: c = (1 - s) art + s background, solved for the art, then the colour held level."""
    f = rgb.astype(np.float32)
    s = np.minimum(share(f, bg, k), HALF)[..., None]
    out = np.clip((f - s * bg) / (1 - s), 0, 255)
    if k == "green":
        out[..., 1] = np.minimum(out[..., 1], np.maximum(out[..., 0], out[..., 2]))
    elif k == "blue":
        out[..., 2] = np.minimum(out[..., 2], np.maximum(out[..., 0], out[..., 1]))
    else:
        over = np.maximum(np.minimum(out[..., 0], out[..., 2]) - out[..., 1], 0)
        out[..., 0] -= over
        out[..., 2] -= over
    return out.round().astype(np.uint8)


def spill_limits(frames):
    """Green light on the character: how green / blue his greys may be, from clean pictures of him on the green (start picture, or
    frame 0 of the clips: the reflection grows over a clip). None = he has green or blue of his own, so nothing may be held back."""
    gr, br, both = [], [], []
    for st in frames:
        bg = background(st)
        if kind(bg) != "green":
            continue
        f = unmix(st, bg, "green").astype(np.float32)
        solid = ndimage.binary_erosion(share(st, bg, "green") <= HALF, iterations=3)
        grey = solid & (f.max(-1) - f.min(-1) < 60)
        d = np.stack([f[..., 1] - f[..., 0], f[..., 2] - f[..., 0]], -1)
        gr.append(d[grey][:, 0]), br.append(d[grey][:, 1]), both.append(d[solid])
    if not gr or not sum(map(len, gr)):
        return None
    lim = float(np.percentile(np.concatenate(gr), 99)), float(np.percentile(np.concatenate(br), 99))
    own = np.concatenate(both)
    return None if ((own[:, 0] > lim[0] + 12) | (own[:, 1] > lim[1] + 12)).mean() > 0.02 else lim


def spill_clamp(rgb, lim):
    f = rgb.astype(np.float32)
    w = np.array([0.299, 0.587, 0.114], np.float32)
    out = np.stack([f[..., 0], np.minimum(f[..., 1], f[..., 0] + lim[0]), np.minimum(f[..., 2], f[..., 0] + lim[1])], -1)
    out += (f @ w - out @ w)[..., None]                                     # same brightness as before
    return np.clip(out, 0, 255).round().astype(np.uint8)


def drop_specks(a, keep=8):
    lab, n = ndimage.label(a)
    if n > 1:
        a = np.isin(lab, 1 + np.flatnonzero(ndimage.sum(a, lab, np.arange(1, n + 1)) >= keep))
    return a


def key_alpha(f, thr=16, hole=4):
    """Background = pixels near the border colour that connect to the border, plus shut-in patches of it of `hole` px or more."""
    near = np.abs(f - np.median(border(f), 0)).max(2) < thr
    lab, n = ndimage.label(near)
    edge = np.unique(border(lab[..., None]).astype(int))
    holes = 1 + np.flatnonzero(ndimage.sum(near, lab, np.arange(1, n + 1)) >= hole) if n else []
    return drop_specks(~np.isin(lab, np.union1d(edge[edge > 0], holes)))


def character(mask, small):
    """BiRefNet's mask, plus what it missed: clearly not background, beside the mask or found by the colour key. mask None = colour key alone."""
    b = np.zeros(small.shape[:2], bool) if mask is None else mask >= 128
    far = np.abs(small - np.median(border(small), 0)).max(2) > NOT_BG
    return drop_specks(b | (ndimage.binary_dilation(b, iterations=NEAR) & far) | (key_alpha(small) & far))


def _inside(a):
    """1 px deep mask, the nearest pixel 2 deep in the sprite (else 1 deep), and whether that is near enough."""
    none = (np.full(a.shape, 1e9), (np.zeros(a.shape, int), np.zeros(a.shape, int)))
    in1, in2 = ndimage.binary_erosion(a), ndimage.binary_erosion(a, iterations=2)
    d2, (y2, x2) = ndimage.distance_transform_edt(~in2, return_indices=True) if in2.any() else none
    d1, (y1, x1) = ndimage.distance_transform_edt(~in1, return_indices=True) if in1.any() else none
    use2 = d2 <= 3
    return in1, np.where(use2, y2, y1), np.where(use2, x2, x1), use2 | (d1 <= 2)


def _wide(a):
    """Parts wider than about 7 px. Blades, thin trails and fingers are not."""
    y, x = np.ogrid[-3:4, -3:4]
    return ndimage.binary_dilation(ndimage.binary_opening(a, structure=x * x + y * y <= 9), iterations=2) & a


def grey_edges(rgb, a, bg):
    """Grey or other flat backgrounds have no screen colour to unmix. Edge pixels on the line background -> body colour are blends: under half
    body they go, over it they take the body colour. Thin parts (blades) and real dark outlines are left alone. Then lone spurs and notches."""
    s = rgb.astype(np.float32)
    lab, n = ndimage.label(np.abs(s - bg).max(2) <= 6)                      # flat background patches BiRefNet took for him: gaps, not steel
    if n:
        ix = np.arange(1, n + 1)
        thick = ndimage.maximum(ndimage.distance_transform_cdt(np.pad(lab > 0, 1), "chessboard")[1:-1, 1:-1], lab, ix)
        a = a & ~np.isin(lab, 1 + np.flatnonzero((ndimage.sum(lab > 0, lab, ix) >= 8) & (thick >= 3)))
    dark = s.max(2) < bg.min() - 45
    for _ in range(2):
        in1, y, x, have = _inside(a)
        ring = a & ~in1 & have & _wide(a) & ~dark
        solid = s[y, x]
        v, w = solid - bg, s - bg
        vv = (v * v).sum(-1)
        t = (w * v).sum(-1) / np.maximum(vv, 1)
        off = np.sqrt(((w - t[..., None] * v) ** 2).sum(-1))
        ok = ring & (vv > 40 ** 2)
        blend = ok & (off < 24) & (t < 0.85)
        halo = ok & (np.abs(w).max(-1) < 56) & ((w * w).sum(-1) < ((s - solid) ** 2).sum(-1))
        fix = blend & (t >= 0.5) & ~halo
        s[fix] = solid[fix]
        a = a & ~((blend & (t < 0.5)) | halo)
    in1, y, x, have = _inside(a)
    wide = _wide(a)
    n8 = ndimage.convolve(a.astype(int), np.ones((3, 3), int), mode="constant") - a
    a2 = a & ~((n8 <= 1) & have & ~in1 & wide)
    n4 = ndimage.convolve(a2.astype(int), ndimage.generate_binary_structure(2, 1).astype(int), mode="constant") - a2
    notch = ~a2 & (n4 >= 3) & have & ndimage.binary_dilation(wide)
    s[notch] = s[y, x][notch]
    return s.astype(np.uint8), a2 | notch


# ------------------------------------------------------------------ the outline
def clean_outline(a, contrast=30):
    """Leftover light pixels on the outline (1 px = 1 art px). An outline pixel goes when it is over `contrast` lighter than the body within
    2 px of it, unless a pixel nearly as light lies next to it further in (claw, horn, stud), it is strongly coloured (chain, lava), or it is
    bright and warm or nearly white (teeth). Up to three rounds; then the specks this cut loose. Same rule, pixel for pixel, as
    C:/Scripts/aseprite/clean_outline.lua."""
    a = a.copy()
    r, g, b = (a[..., i].astype(float) for i in range(3))
    light, top = 0.299 * r + 0.587 * g + 0.114 * b, np.maximum(np.maximum(r, g), b)
    sat = top - np.minimum(np.minimum(r, g), b)
    stays = ((sat > 45) & (sat > 0.45 * top)) | (light > 200) | ((light > 120) & (r - b > 40)) | ((light > 140) & (r - b > 20))
    solid = a[..., 3] > 0

    def sizes():
        lab, _ = ndimage.label(solid, N8)
        return np.where(solid, np.bincount(lab.ravel())[lab], 0)

    before = sizes()
    for _ in range(3):
        inside = ndimage.binary_erosion(solid, N8)
        gone = []
        for y, x in np.argwhere(solid & ~inside & ~stays):
            box, touch = (np.s_[max(y - n, 0):y + n + 1, max(x - n, 0):x + n + 1] for n in (2, 1))
            body = light[box][inside[box]]
            if body.size and light[y, x] - np.median(body) > contrast and light[touch][inside[touch]].max(initial=0) < 0.62 * light[y, x]:
                gone.append((y, x))
        if not gone:
            break
        solid[tuple(np.transpose(gone))] = False
    solid &= ~((sizes() < 12) & (before >= 12))
    a[~solid] = 0
    return a


# ------------------------------------------------------------------ one frame, steps shrink to outline
def frame_art(raw, job, mask=None, full=False):
    """raw full-size frame -> RGBA with one pixel per art pixel. full=True also returns what the outline step saw and how green each pixel was."""
    scale, d = job["scale"], job["density"]
    small = nearest(raw, scale)
    green = np.zeros(small.shape[:2], np.float32)
    if raw.shape[2] == 4:                                                   # already cut out: keep its own alpha
        a, rgb = small[..., 3] >= 128, small[..., :3]
    else:
        bg = background(raw)
        k = kind(bg)
        a = character(mask, for_mask(raw, scale))
        if k in ("grey", "colour"):
            rgb, a = grey_edges(small, a, bg)
        else:
            green = share(small, bg, k)
            a &= green <= HALF
            rgb = unmix(small, bg, k)
            if k == "green" and job.get("spill"):
                rgb = spill_clamp(rgb, job["spill"])
    a = drop_specks(a, job.get("specks", 8) * d * d)                       # pieces under 8 finished pixels
    out = np.dstack([rgb, (a * 255).astype(np.uint8)])
    out[~a] = 0
    if d > 1:                                                               # one pixel per block = Alpha-Tools' "Centre sample"
        h, w = out.shape[0] // d * d, out.shape[1] // d * d
        out, green = out[d // 2:h:d, d // 2:w:d].copy(), green[d // 2:h:d, d // 2:w:d]
    clean = clean_outline(out, job.get("contrast", 30)) if job.get("outline", True) else out
    return (clean, out, green) if full else clean


def rim(a):
    s = a[..., 3] > 0
    return s & ~ndimage.binary_erosion(s, N8)


# ------------------------------------------------------------------ the palette
def oklab(rgb):
    """Hue counts double: with plain OKLab the demon's blue-grey stone turned neutral / purple."""
    c = np.asarray(rgb, np.float64).reshape(-1, 3) / 255
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    lms = np.cbrt(c @ np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                                [0.0883024619, 0.2817188376, 0.6299787005]]).T)
    return lms @ np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                           [0.0259040371, 0.7827717662, -0.8086757660]]).T * np.array([1, 2.0, 2.0])


def count_colours(frames):
    c = np.concatenate([a[a[..., 3] > 0][:, :3] for a in frames]).astype(np.int64)
    return np.unique(c[:, 0] << 16 | c[:, 1] << 8 | c[:, 2], return_counts=True)


def make_palette(k, count, n):
    """n colours (transparent not counted) from colour codes k and their pixel counts: k-means in OKLab, small bright parts keep a say
    (pixels ** 0.9). Same art + same n = same palette."""
    q = (k >> 18 << 12) | ((k >> 10 & 63) << 6) | (k >> 2 & 63)             # merge near-identical colours
    rgb = np.stack([k >> 16, k >> 8 & 255, k & 255], 1).astype(np.float64)
    u, inv = np.unique(q, return_inverse=True)
    w = np.bincount(inv, count)
    m = np.stack([np.bincount(inv, count * rgb[:, c]) / w for c in range(3)], 1)
    if len(u) <= n:
        return np.unique(m.round().astype(np.uint8), axis=0)
    x, ws = oklab(m), w ** 0.9
    rng, best = np.random.default_rng(0), None
    for _ in range(4):
        cen = x[[rng.choice(len(x), p=ws / ws.sum())]]
        d = ((x - cen[0]) ** 2).sum(1)
        while len(cen) < n:
            cen = np.vstack([cen, x[rng.choice(len(x), p=ws * d / (ws * d).sum())]])
            d = np.minimum(d, ((x - cen[-1]) ** 2).sum(1))
        for _ in range(60):
            dist, lab = cKDTree(cen).query(x)
            s = np.bincount(lab, ws, n)
            new = np.stack([np.bincount(lab, ws * x[:, c], n) / np.maximum(s, 1e-9) for c in range(3)], 1)
            new[s == 0] = x[np.argsort(-dist * ws)[:int((s == 0).sum())]]
            done = np.abs(new - cen).max() < 1e-5
            cen = new
            if done:
                break
        dist, lab = cKDTree(cen).query(x)
        err = float((ws * dist ** 2).sum())
        if best is None or err < best[0]:
            best = err, lab.copy()
    s = np.bincount(best[1], ws, n)
    pal = np.stack([np.bincount(best[1], ws * m[:, c], n) / np.maximum(s, 1e-9) for c in range(3)], 1)[s > 0].round().astype(np.uint8)
    pal = np.unique(pal, axis=0)
    return pal[np.argsort(oklab(pal)[:, 0])]


def load_palette(path):
    """Opaque colours of a picture (swatch or an indexed sprite), or a .gpl / .hex / .pal (JASC) file."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".gpl", ".hex", ".pal", ".txt"):
        pal = []
        for ln in open(path, encoding="utf-8", errors="ignore"):
            m = re.match(r"^\s*(\d{1,3})\s+(\d{1,3})\s+(\d{1,3})(\s|$)", ln)
            x = re.match(r"^\s*#?([0-9a-fA-F]{6})\s*$", ln)
            if m:
                pal.append([int(m[i]) for i in (1, 2, 3)])
            elif x:
                pal.append([int(x[1][i:i + 2], 16) for i in (0, 2, 4)])
        pal = np.array(pal, np.uint8).reshape(-1, 3)
    else:
        a = np.asarray(Image.open(path).convert("RGBA")).reshape(-1, 4)
        pal = np.unique(a[a[:, 3] > 0][:, :3], axis=0)
    assert len(pal), f"no colours found in {path}"
    pal = np.unique(pal, axis=0)
    assert len(pal) <= 255, f"{path} holds {len(pal)} colours: more than 255 is not a palette for these frames"
    return pal[np.argsort(oklab(pal)[:, 0])]


def save_swatch(pal, path):
    """Entry 0 transparent, then dark to light; opens as a palette in Alpha-Tools and Aseprite."""
    n = len(pal) + 1
    w = next(c for c in (8, 16) if c * c >= n)
    h = -(-n // w)
    a = np.zeros((w * h, 4), np.uint8)
    a[1:n, :3], a[1:n, 3] = pal, 255
    Image.fromarray(a.reshape(h, w, 4), "RGBA").save(path)


def to_index(a, tree):
    """RGBA -> palette numbers, 0 = transparent, nearest colour, no dithering."""
    ix = np.zeros(a.shape[:2], np.uint8)
    m = a[..., 3] > 0
    if m.any():
        ix[m] = tree.query(oklab(a[m][:, :3]))[1] + 1
    return ix


def grow(a, d):
    return a if d == 1 else np.repeat(np.repeat(a, d, 0), d, 1)
