-- Take an effect that is painted into a character's frame out again (sword slash, trail, burst, glow, ring) and repair what it covered.
-- Nothing is guessed: you look at the frame, say where the effect is and what belongs there instead. One list of steps per frame.
-- cleanEffect(IN, OUT, steps [, set]) -> pixels cleared, pixels changed or added. IN and every FILE are only read. OUT must be another file.
-- PNG in, RGB PNG out, hard edges (alpha 0 or 255). One pixel = one art pixel: on x2 / x4 frames use places and shifts that keep to the blocks.
--
-- A place is a box {x0,y0, x1,y1} (both corners included) or a polygon {x,y, x,y, x,y, ...}, in pixels from the top left.
-- colours = one of the names below (NAMES, or your own in set.colours); left out: every colour.
--   {"erase", place [, colours]}                        clear it
--   {"keep", place}                                     clear everything OUTSIDE it (a ring or an arc right round him)
--   {"main"}                                            keep only the biggest connected piece. Look: a big slash can be bigger than he is
--   {"specks", n}                                       clear loose pieces under n pixels (last step)
--   {"paint", place, colours [, true]}                  pixels in the place that are NOT of these colours take the nearest one that is:
--                                                       for a thin line across cloth. true: fill empty pixels too
--   {"copy", FILE, place, dx, dy [, under [, colours]]} that part of another frame, moved by dx, dy: for a limb or legs the effect hid.
--                                                       under = true: only where this frame is empty (behind what is there)
--   {"blade", x0,y0, x1,y1 [, curve [, over]]}          a sword blade from the hand to the tip, behind him (over = true: in front).
--                                                       curve = how far it bows, in pixels; the other sign bows the other way
--   {"guard", x,y, x1,y1}                               the guard at x,y, across the line to x1,y1
--   {"line", "#rrggbb", width, x0,y0, x1,y1 [, under]}  a straight line (a hilt, a strap)
-- set (all optional): colours = { name = {"#rrggbb", ...} or function(r, g, b) -> true/false }, blade = {light, pale, back}, width = 4,
--   guard = {dark, light}
local pc = app.pixelColor
local NAMES = {
  dark  = function(r, g, b) return math.max(r, g, b) < 75 end,
  white = function(r, g, b) return math.min(r, g, b) > 110 and math.max(r, g, b) - math.min(r, g, b) < 45 end,   -- grey too; cloth and steel as well
  gold  = function(r, g, b) return r > 95 and r - b > 30 and g > r * 0.45 end,                                    -- fire and yellow light; skin and fair hair too
  blue  = function(r, g, b) return b > 95 and b - r > 30 end,
}

function cleanEffect(IN, OUT, steps, set)
  set = set or {}
  assert(IN:lower():gsub("\\", "/") ~= OUT:lower():gsub("\\", "/"), "OUT must not be the picture itself: " .. IN)
  local W, H, img
  local function rgb(p) return pc.rgbaR(p), pc.rgbaG(p), pc.rgbaB(p) end
  local function hex(s) return pc.rgba(tonumber(s:sub(2, 3), 16), tonumber(s:sub(4, 5), 16), tonumber(s:sub(6, 7), 16), 255) end
  local kinds = {}
  for name, k in pairs(set.colours or {}) do
    if type(k) == "table" then
      local list = {}
      for _, s in ipairs(k) do list[tonumber(s:sub(2, 7), 16)] = true end
      kinds[name] = function(r, g, b) return list[r * 65536 + g * 256 + b] == true end
    else kinds[name] = k end
  end
  local function kind(name)
    if name == nil or type(name) == "function" then return name end
    return assert(kinds[name] or NAMES[name], "no colours called " .. tostring(name))
  end

  local function inside(P, x, y)
    if #P == 4 then return x >= P[1] and x <= P[3] and y >= P[2] and y <= P[4] end
    local on, n = false, #P // 2
    local j = n
    for i = 1, n do
      local xi, yi, xj, yj = P[2 * i - 1], P[2 * i], P[2 * j - 1], P[2 * j]
      if (yi > y) ~= (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi then on = not on end
      j = i
    end
    return on
  end
  local function box(P)
    assert(type(P) == "table" and #P >= 4 and #P % 2 == 0, "a place needs x,y pairs: a box of 2 or a polygon of 3 and more")
    local x0, y0, x1, y1 = 1e9, 1e9, -1e9, -1e9
    for i = 1, #P, 2 do x0, x1, y0, y1 = math.min(x0, P[i]), math.max(x1, P[i]), math.min(y0, P[i + 1]), math.max(y1, P[i + 1]) end
    return math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)
  end
  local function at(im, x, y) if x < 0 or y < 0 or x >= im.width or y >= im.height then return 0 end return im:getPixel(x, y) end
  local function solid(im, x, y) return pc.rgbaA(at(im, x, y)) > 0 end
  local function put(x, y, c) if x >= 0 and y >= 0 and x < W and y < H then img:drawPixel(x, y, c) end end
  local function each(P, f)
    local x0, y0, x1, y1 = box(P)
    for y = y0, y1 do for x = x0, x1 do if inside(P, x, y) then f(x, y) end end end
  end
  local function open(FILE)
    app.command.OpenFile{ ui = false, filename = FILE, sequence = "skip" }   -- (app.open takes x_1.png, x_2.png in one folder for an animation)
    local spr = app.sprite
    assert(spr and #spr.frames == 1, "could not open " .. FILE)
    if spr.colorMode ~= ColorMode.RGB then app.command.ChangePixelFormat{ ui = false, format = "rgb" } end
    local im = Image(spr.spec)
    im:drawSprite(spr, 1)
    spr:close()
    return im
  end
  local function pieces()                      -- 8-way connected
    local seen, list = {}, {}
    for y = 0, H - 1 do for x = 0, W - 1 do
      if solid(img, x, y) and not seen[y * W + x] then
        local q, k = { y * W + x }, 1
        seen[q[1]] = true
        while k <= #q do
          local px, py = q[k] % W, q[k] // W
          for dy = -1, 1 do for dx = -1, 1 do
            local j = (py + dy) * W + px + dx
            if solid(img, px + dx, py + dy) and not seen[j] then seen[j] = true; q[#q + 1] = j end
          end end
          k = k + 1
        end
        list[#list + 1] = q
      end
    end end
    return list
  end
  local function clear(q) for _, i in ipairs(q) do put(i % W, i // W, 0) end end

  local STEP = {}
  function STEP.erase(P, name)
    local is = kind(name)
    each(P, function(x, y)
      local p = at(img, x, y)
      if pc.rgbaA(p) > 0 and (not is or is(rgb(p))) then put(x, y, 0) end
    end)
  end
  function STEP.keep(P)
    box(P)
    for y = 0, H - 1 do for x = 0, W - 1 do if not inside(P, x, y) then put(x, y, 0) end end end
  end
  function STEP.main()
    local list = pieces()
    table.sort(list, function(a, b) return #a > #b end)
    for i = 2, #list do clear(list[i]) end
  end
  function STEP.specks(n) for _, q in ipairs(pieces()) do if #q < n then clear(q) end end end
  function STEP.paint(P, name, holes)
    local is, good, bad = assert(kind(name), "paint needs the colours to keep"), {}, {}
    local x0, y0, x1, y1 = box(P)
    each(P, function(x, y)
      if x < 0 or y < 0 or x >= W or y >= H then return end
      local p = at(img, x, y)
      if pc.rgbaA(p) > 0 and is(rgb(p)) then good[y * W + x] = p
      elseif pc.rgbaA(p) > 0 or holes then bad[#bad + 1] = { x, y } end
    end)
    local function g(x, y) return x >= 0 and x < W and good[y * W + x] or nil end
    for _, q in ipairs(bad) do                 -- square rings outwards until no nearer pixel is possible
      local x, y, d, c = q[1], q[2], 1e9, nil
      for r = 1, math.max(x1 - x0, y1 - y0) do
        if r * r > d then break end
        for k = -r, r do
          local e = r * r + k * k
          if e < d then
            local v = g(x + k, y - r) or g(x + k, y + r) or g(x - r, y + k) or g(x + r, y + k)
            if v then d, c = e, v end
          end
        end
      end
      if c then put(x, y, c) end
    end
  end
  function STEP.copy(FILE, P, dx, dy, under, name)
    local src, is = open(FILE), kind(name)
    each(P, function(x, y)
      local p = at(src, x, y)
      if pc.rgbaA(p) > 0 and not (under and solid(img, x + dx, y + dy)) and (not is or is(rgb(p))) then put(x + dx, y + dy, p) end
    end)
  end
  function STEP.line(colour, w, x0, y0, x1, y1, under)
    local c, n = hex(colour), math.ceil(math.max(math.abs(x1 - x0), math.abs(y1 - y0)) * 2)
    local L = math.sqrt((x1 - x0) ^ 2 + (y1 - y0) ^ 2)
    local px, py = -(y1 - y0) / L, (x1 - x0) / L
    for i = 0, n do for s = -(w - 1) / 2, (w - 1) / 2, 0.5 do
      local x, y = math.floor(x0 + (x1 - x0) * i / n + px * s + .5), math.floor(y0 + (y1 - y0) * i / n + py * s + .5)
      if not (under and solid(img, x, y)) then put(x, y, c) end
    end end
  end
  function STEP.blade(x0, y0, x1, y1, curve, over)
    local L = math.sqrt((x1 - x0) ^ 2 + (y1 - y0) ^ 2)
    local ux, uy = (x1 - x0) / L, (y1 - y0) / L
    local b = set.blade or { "#fdfdfd", "#dadbed", "#9397ac" }
    local light, pale, back = hex(b[1]), hex(b[2]), hex(b[3])
    local wide = (set.width or 4) / 2
    local down, m = ux >= 0 and 1 or -1, 8 + math.abs(curve or 0) + wide      -- the dark back is on the lower side
    for y = math.floor(math.min(y0, y1) - m), math.ceil(math.max(y0, y1) + m) do for x = math.floor(math.min(x0, x1) - m), math.ceil(math.max(x0, x1) + m) do
      local t, s = (x - x0) * ux + (y - y0) * uy, -(x - x0) * uy + (y - y0) * ux
      if t >= 0 and t <= L then
        s = (s + (curve or 0) * 4 * (t / L) * (1 - t / L)) * down
        local half = wide * math.min(1, (L - t) / 9 + 0.12)                    -- tapers over the last 8 pixels
        if s >= -half and s <= half then
          local c = s > half - 0.525 * wide and back or (s > half - wide and pale or light)
          if L - t < 5 then c = s > 0 and pale or light end
          if over or not solid(img, x, y) then put(x, y, c) end
        end
      end
    end end
  end
  function STEP.guard(x, y, x1, y1)
    local L = math.sqrt((x1 - x) ^ 2 + (y1 - y) ^ 2)
    local px, py = -(y1 - y) / L, (x1 - x) / L
    local g = set.guard or { "#c98f10", "#f4c81c" }
    STEP.line(g[1], 2, x - px * 3, y - py * 3, x + px * 3, y + py * 3)
    STEP.line(g[2], 1, x - px * 2, y - py * 2, x + px * 2, y + py * 2)
  end

  img = open(IN)
  W, H = img.width, img.height
  local before = img:clone()
  for i, s in ipairs(steps) do
    assert(STEP[s[1]], "step " .. i .. ": no step called " .. tostring(s[1]))
    STEP[s[1]](table.unpack(s, 2, 9))
  end
  local cleared, changed = 0, 0
  for y = 0, H - 1 do for x = 0, W - 1 do
    local a, b = before:getPixel(x, y), img:getPixel(x, y)
    if a ~= b then
      if pc.rgbaA(b) > 0 then changed = changed + 1 elseif pc.rgbaA(a) > 0 then cleared = cleared + 1 end
    end
  end end
  app.fs.makeAllDirectories(app.fs.filePath(OUT))
  img:saveAs(OUT)
  return cleared, changed
end
