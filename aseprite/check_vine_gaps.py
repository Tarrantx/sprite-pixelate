"""Checks a tile sheet cleaned by clean_vine_gaps.lua and draws it before / after on light blue.

    python -I check_vine_gaps.py BEFORE.png AFTER.png TILE OUT.png [SHEET.tres]

Prints: is the palette the same, were pixels only cleared (none changed or added), which dark patches are left (tile, px, how much of what is
round them is vine or air: under half = probably a real gap in the stone), and with the Seamless Studio .tres how many allowed neighbour
pairs show a cut (a dark px left on one side of the seam where the other side was cleared).
"""
import re
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ni

before, after, T, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
N8 = np.ones((3, 3), bool)
A, B = Image.open(before), Image.open(after)
a, b = (np.array(i.convert("RGBA")).astype(int) for i in (A, B))
assert a.shape == b.shape, "the sizes differ"
was, now = a[..., 3] > 0, b[..., 3] > 0
gone = was & ~now
luma = (a[..., :3] * [.299, .587, .114]).sum(-1)
dark = was & (luma < 36) & (a[..., 1] >= a[..., 0]) & (a[..., 2] < a[..., 0])
green = a[..., 1] - a[..., 0] >= 12
print("mode", A.mode, B.mode, "| palette same", A.getpalette() == B.getpalette(), "| cleared", int(gone.sum()), "px = %.2f %% of the art" % (100 * gone.sum() / was.sum()),
      "| changed", int((a != b)[was & now].any(-1).sum()), "added", int((now & ~was).sum()))

left = {}
for y in range(0, a.shape[0], T):
    for x in range(0, a.shape[1], T):
        s = np.s_[y:y + T, x:x + T]
        lab, n = ni.label(dark[s] & now[s], N8)
        for i in range(1, n + 1):
            q = lab == i
            if q.sum() >= 4:
                full = q | (now[s] & (luma[s] < 48) & ni.binary_dilation(q, N8))
                ring = ni.binary_dilation(full, N8) & ~full
                left.setdefault((int(q.sum()), *np.argwhere(q).mean(0).round().astype(int).tolist(), round(float((ring & (green[s] | ~now[s])).sum() / max(ring.sum(), 1)), 2)), []).append((x // T, y // T))
print("dark patches of 4 px or more left:", sum(map(len, left.values())))
for (n, y, x, soft), at in sorted(left.items(), reverse=True):
    print(f"  {n} px at x {x}, y {y} in {len(at)} tile(s), first {at[0]}: {soft:.0%} vine or air round it")

if len(sys.argv) > 5:
    tiles = {}
    for m in re.finditer(r"^(\d+):(\d+)/0/(\S+) = (.*)$", open(sys.argv[5], encoding="utf-8").read(), re.M):
        tiles.setdefault((int(m[1]), int(m[2])), {})[m[3]] = m[4]
    has = lambda t, side: "terrains_peering_bit/" + side in tiles[t]
    vec = lambda t, k: tuple(map(int, re.findall(r"-?\d+", tiles[t].get(k, "Vector2i(1, 1)" if k.endswith("1") else "Vector2i(0, 0)").split("(")[1])))
    cell = lambda p, t: p[t[1] * T:t[1] * T + T, t[0] * T:t[0] * T + T]
    old = was & (luma < 48)
    pairs, cuts = 0, {}
    for s in tiles:
        (nx, ny), (px, py) = vec(s, "custom_data_1"), vec(s, "custom_data_2")   # the pattern's repeat, this tile's place in it
        for t in tiles:
            for way, place, sides, corners, es, et in (
                    ("right", ((px + 1) % nx, py), ("right_side", "left_side"), (("top_right_corner", "top_left_corner"), ("bottom_right_corner", "bottom_left_corner")), np.s_[:, -1], np.s_[:, 0]),
                    ("below", (px, (py + 1) % ny), ("bottom_side", "top_side"), (("bottom_left_corner", "top_left_corner"), ("bottom_right_corner", "top_right_corner")), np.s_[-1], np.s_[0])):
                if vec(t, "custom_data_2") == place and has(s, sides[0]) and has(t, sides[1]) and all(has(s, c) == has(t, d) for c, d in corners):
                    pairs += 1
                    gs, gt, os_, ot = cell(gone, s)[es], cell(gone, t)[et], cell(old, s)[es], cell(old, t)[et]
                    k = int((gs & ot & ~gt).sum() + (gt & os_ & ~gs).sum())
                    if k:
                        cuts[s, way, t] = k
    print("seams: allowed pairs", pairs, "| with a cut dark patch", len(cuts), "| most px in one", max(cuts.values(), default=0), "|", list(cuts)[:4])

sky = np.array([150, 190, 235])
rows = [np.where(p[..., 3:] > 0, p[..., :3], sky).astype(np.uint8) for p in (a, b)]
Image.fromarray(np.concatenate([rows[0], np.zeros((8, a.shape[1], 3), np.uint8), rows[1]], 0)).save(out)
print("picture:", out)
