-- Remove leftover background pixels from the outline of a keyed sprite.
-- An edge pixel goes when it is much lighter than the body right behind it, unless
--   a light pixel lies further in (claw, horn, stud), it is strongly coloured (chain, club),
--   or it is bright and warm / nearly white (teeth).
-- Then: pieces under SPECK pixels that the cleaning cut loose go too.
-- clean(IN, OUT) -> removed per pass, edge pixels, speck pixels
-- PNGs with a colour table (indexed) and grey ones work too; OUT keeps the format and the table of IN.
local CONTRAST, NEIGHBOUR, SAT, SATREL, PASSES = 30, 0.62, 45, 0.45, 3
local SPECK = 12
local TOOTH_WARM, TOOTH_LUMA, WHITE = 40, 120, 200
local pc = app.pixelColor

function clean(IN, OUT)
  app.command.OpenFile{ ui = false, filename = IN, sequence = "skip" }   -- (app.open takes x_1.png, x_2.png in one folder for an animation)
  local spr = app.sprite
  assert(spr and #spr.frames == 1, "could not open " .. IN)
  local W, H = spr.width, spr.height
  local img = Image(spr.spec)                -- the picture that is cleaned, in its own format
  img:drawSprite(spr, 1)
  local see, clear, table_ = img, 0, nil      -- the same picture in real colours, to look at; value of an empty pixel; colour table
  if spr.colorMode ~= ColorMode.RGB then
    if spr.colorMode == ColorMode.INDEXED then clear, table_ = spr.transparentColor, Palette(spr.palettes[1]) end
    app.command.ChangePixelFormat{ ui = false, format = "rgb" }
    see = Image(spr.spec)
    see:drawSprite(spr, 1)
  end
  local A, L, S = {}, {}, {}                 -- solid, luma, never remove (by colour)
  for y = 0, H - 1 do for x = 0, W - 1 do
    local p, i = see:getPixel(x, y), y * W + x
    if pc.rgbaA(p) > 0 then
      local r, g, b = pc.rgbaR(p), pc.rgbaG(p), pc.rgbaB(p)
      local l, top = 0.299 * r + 0.587 * g + 0.114 * b, math.max(r, g, b)
      local s = top - math.min(r, g, b)
      A[i], L[i] = true, l
      S[i] = (s > SAT and s > SATREL * top) or l > WHITE or (l > TOOTH_LUMA and r - b > TOOTH_WARM) or (l > 140 and r - b > 20)
    end
  end end
  local function solid(x, y) return x >= 0 and y >= 0 and x < W and y < H and A[y * W + x] end
  local function pieces()                    -- size of the 8-way connected piece every solid pixel belongs to
    local size = {}
    for i in pairs(A) do
      if not size[i] then
        local piece = { i }
        size[i] = -1
        local k = 1
        while k <= #piece do
          local x, y = piece[k] % W, piece[k] // W
          for dy = -1, 1 do for dx = -1, 1 do
            local j = (y + dy) * W + x + dx
            if solid(x + dx, y + dy) and not size[j] then size[j] = -1; piece[#piece + 1] = j end
          end end
          k = k + 1
        end
        for _, j in ipairs(piece) do size[j] = #piece end
      end
    end
    return size
  end
  assert(next(A), "nothing but empty pixels in " .. IN)
  local before = pieces()
  local report, first = {}, 0
  for pass = 1, PASSES do
    local rim, list, gone = {}, {}, {}
    for y = 0, H - 1 do for x = 0, W - 1 do
      if A[y * W + x] then
        for dy = -1, 1 do for dx = -1, 1 do
          if not rim[y * W + x] and not solid(x + dx, y + dy) then
            rim[y * W + x] = true
            list[#list + 1] = { x, y }
          end
        end end
      end
    end end
    if pass == 1 then first = #list end
    for _, p in ipairs(list) do
      local x, y, i = p[1], p[2], p[2] * W + p[1]
      local v, near = {}, 0
      for dy = -2, 2 do for dx = -2, 2 do
        local xx, yy = x + dx, y + dy
        if solid(xx, yy) and not rim[yy * W + xx] then
          local l = L[yy * W + xx]
          v[#v + 1] = l
          if math.abs(dx) < 2 and math.abs(dy) < 2 and l > near then near = l end
        end
      end end
      local n = #v
      if n > 0 and not S[i] then
        table.sort(v)
        local med = n % 2 == 1 and v[(n + 1) // 2] or (v[n // 2] + v[n // 2 + 1]) / 2
        if L[i] - med > CONTRAST and near < NEIGHBOUR * L[i] then gone[#gone + 1] = p end
      end
    end
    report[#report + 1] = #gone
    if #gone == 0 then break end
    for _, p in ipairs(gone) do
      A[p[2] * W + p[1]] = nil
      img:drawPixel(p[1], p[2], clear)
    end
  end
  local specks = 0
  for i, n in pairs(pieces()) do
    if n < SPECK and before[i] >= SPECK then
      specks = specks + 1
      img:drawPixel(i % W, i // W, clear)
    end
  end
  app.fs.makeAllDirectories(app.fs.filePath(OUT))
  if table_ then img:saveAs{ filename = OUT, palette = table_ } else img:saveAs(OUT) end
  spr:close()
  return table.concat(report, "+"), first, specks
end
