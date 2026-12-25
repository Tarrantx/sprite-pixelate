-- Clears background that stayed behind on a tile sheet because vines or moss closed it in.
-- The leftovers are one flat olive near-black (after the palette: any of DARK's colours); the real gaps between the stones are greyer.
-- Tile by tile (the sheet's tiles aren't neighbours), in pieces joined 8 ways:
--   a piece of BIG px or more goes; one of SMALL px or more goes if it lies in the tile's lower half and touches air (also air made here)
--   or if at least half of what is round it is vine, moss or air (round a gap in the stonework it is stone);
--   the rest stays (single dark px in the vines, shadows between the grass blades, thin gaps in the stonework).
-- Then the dark blend px right beside what went (luma under FRINGE), and bits under CRUMB px this cut loose (not on the tile's edge: they may
-- go on in the next tile).
-- cleanGaps(IN, OUT, TILE, BIG, SMALL) -> px cleared, tiles changed, of these: fringe px, crumb px
--   BIG, SMALL: 8, 4 if left out (right for 64 px tiles); 32, 16 for 128 px tiles, else thin gaps in the stonework open up.
-- It stops on a sheet with pure black in it: there the wall fades into the dark on purpose (Mossy Ruins Block 2) and would be cut out.
local FRINGE, CRUMB = 48, 4
local pc = app.pixelColor

local function luma(r, g, b) return 0.299 * r + 0.587 * g + 0.114 * b end
local function isDark(r, g, b) return luma(r, g, b) < 36 and g >= r and b < r end   -- near-black and olive (blue lowest), not the stone gaps' grey

function cleanGaps(IN, OUT, TILE, BIG, SMALL)
  BIG, SMALL = BIG or 8, SMALL or 4
  app.command.OpenFile{ ui = false, filename = IN, sequence = "skip" }   -- (app.open takes x_1.png, x_2.png in one folder for an animation)
  local spr = app.sprite
  assert(spr and #spr.frames == 1, "could not open " .. IN)
  assert(spr.colorMode == ColorMode.INDEXED, "expected a palette picture")
  local img = spr.cels[1].image:clone()
  assert(img.width == spr.width and img.height == spr.height and #spr.cels == 1, "expected one full layer")
  local pal, clear, DARK, BLEND, GREEN = spr.palettes[1], spr.transparentColor, {}, {}, {}
  for i = 0, #pal - 1 do
    local c = pal:getColor(i)
    if i ~= clear and c.alpha > 0 then
      DARK[i] = isDark(c.red, c.green, c.blue)
      BLEND[i] = luma(c.red, c.green, c.blue) < FRINGE
      GREEN[i] = c.green - c.red >= 12
    end
  end
  for it in img:pixels() do
    local c = pal:getColor(it())
    assert(it() == clear or luma(c.red, c.green, c.blue) >= 4, "pure black in the picture: this wall fades into the dark on purpose, not cleaned")
  end
  local cleared, changed, fringe, crumbs = 0, 0, 0, 0
  for ty = 0, img.height - 1, TILE do for tx = 0, img.width - 1, TILE do
    local solid, dark, blend, green = {}, {}, {}, {}
    for y = 0, TILE - 1 do for x = 0, TILE - 1 do
      local v = img:getPixel(tx + x, ty + y)
      solid[y * TILE + x] = v ~= clear
      dark[y * TILE + x], blend[y * TILE + x], green[y * TILE + x] = DARK[v], BLEND[v], GREEN[v]
    end end
    local function around(i, f)
      local x, y = i % TILE, i // TILE
      for dy = -1, 1 do for dx = -1, 1 do
        local xx, yy = x + dx, y + dy
        if xx >= 0 and yy >= 0 and xx < TILE and yy < TILE then f(yy * TILE + xx) end
      end end
    end
    local function piecesOf(set)              -- lists of px, and for every px the size of its piece
      local list, size = {}, {}
      for i = 0, TILE * TILE - 1 do
        if set[i] and not size[i] then
          local p, k = { i }, 1
          size[i] = 0
          while k <= #p do
            around(p[k], function(j) if set[j] and not size[j] then size[j] = 0; p[#p + 1] = j end end)
            k = k + 1
          end
          for _, j in ipairs(p) do size[j] = #p end
          list[#list + 1] = p
        end
      end
      return list, size
    end
    local pieces = piecesOf(dark)
    local _, before = piecesOf(solid)
    local n, went = 0, {}
    local function drop(p)
      for _, i in ipairs(p) do solid[i] = false; if dark[i] then went[i] = true end; img:drawPixel(tx + i % TILE, ty + i // TILE, clear) end
      n, p.gone = n + #p, true
    end
    for _, p in ipairs(pieces) do if #p >= BIG then drop(p) end end
    local function shutInByVines(p)
      local inside, ring, all, soft = {}, {}, 0, 0
      for _, i in ipairs(p) do inside[i] = true end
      for _, i in ipairs(p) do around(i, function(j) if solid[j] and blend[j] then inside[j] = true end end) end
      for i in pairs(inside) do around(i, function(j) if not inside[j] then ring[j] = true end end) end
      for j in pairs(ring) do all = all + 1; if green[j] or not solid[j] then soft = soft + 1 end end
      return soft >= all / 2
    end
    local again
    repeat
      again = false
      for _, p in ipairs(pieces) do
        if not p.gone and #p >= SMALL then
          local air, sum = false, 0
          for _, i in ipairs(p) do sum = sum + i // TILE; around(i, function(j) if not solid[j] then air = true end end) end
          if sum / #p >= TILE / 2 and (air or shutInByVines(p)) then drop(p); again = true end
        end
      end
      local f = {}
      for i = 0, TILE * TILE - 1 do
        local x = i % TILE
        if solid[i] and blend[i] and (went[i - TILE] or went[i + TILE] or (x > 0 and went[i - 1]) or (x < TILE - 1 and went[i + 1])) then f[#f + 1] = i end
      end
      drop(f)
      fringe, again = fringe + #f, again or #f > 0
    until not again
    if n > 0 then
      for _, p in ipairs((piecesOf(solid))) do
        local edge = false
        for _, i in ipairs(p) do local x, y = i % TILE, i // TILE; edge = edge or x == 0 or y == 0 or x == TILE - 1 or y == TILE - 1 end
        if #p < CRUMB and before[p[1]] ~= #p and not edge then drop(p); crumbs = crumbs + #p end
      end
      cleared, changed = cleared + n, changed + 1
    end
  end end
  spr.cels[1].image = img
  spr:saveCopyAs(OUT)
  spr:close()
  return cleared, changed, fringe, crumbs
end
