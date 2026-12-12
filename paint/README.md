# Paint your wall

A small browser toy on a lidar scan of Balmy Alley, San Francisco. Pick a spot on a wall, paint it, then move a slider
through twenty years and watch the paint fade by the sun that spot really gets. A second panel shows the same painting
on the shadiest wall in the alley: same paint, different life.

The real murals are never shown. Balmy Alley's murals belong to their artists and there is no central licence, so the
toy uses only the mural-free safe base of the scan and its per-wall sun data. Every wall starts as blank plaster.

## Run it

Plain HTML and JavaScript, no build step. three.js r128 comes from cdnjs.

```
python3 -m http.server 8000
```

Then open http://localhost:8000/. It also runs as-is from GitHub Pages.

## How it works

- **3D view:** 520,000 dots of the alley. Walls are plain plaster; with **Sun map** on they are tinted by the measured
  yearly UV dose (blue = shade, orange = most sun). Tap or click a wall to pick a spot. Drag to turn, pinch or scroll to
  zoom, two fingers or shift-drag to pan.
- **Segment list:** the 82 wall segments of the scan, cut at the old panel edges. **Sunniest**, **Shadiest**,
  **Typical** and **Any** jump straight to one; the list shows segments of 1.5 m or more with enough measured wall,
  sunniest first.
- **Spot info:** direct sun hours a year, UV dose and sky view at the spot (25 cm cell), the segment medians, and sun
  hours by season.
- **Paint:** a flat canvas of up to 8 m of the segment, 4 m tall, 2 cm a pixel. Brush (three sizes), fill, star and
  heart stamps, undo, clear. Mouse and touch both work. The painting shows on the wall dots in 3D.
- **Years:** 0 to 20. Each colour fades by its pigment's lightfastness, scaled by the spot's UV dose. Chalking and grime
  build up on top. The panel below shows this wall next to the shadiest one (the sunniest one if you picked the
  shadiest).
- **Nothing leaves the device.** The painting is kept in `localStorage`, one per segment.

## Data

Exported from the mural-free base of the scan (the export script is not part of this site).

| File | Size | What |
|---|---|---|
| `data/dots.png` | 2.1 MB | 520,000 dots packed losslessly, 3 bytes a pixel: int16 s, e, z in cm, then shade, kind (0 pavement, 1 wall, 2 other) and wall segment id |
| `data/cells.bin` | 0.5 MB | uint16 grids, 2 walls × 11 fields × 16 rows × 720 columns of 25 cm cells (s 0–180 m, z 0–4 m): sun hours, UV dose, sky view ×10000, UV and sun hours per season |
| `data/walls.json` | 25 KB | frame, grid layout and the 82 segments with their median sun, UV and sky view |

Total 2.65 MB, plus about 0.6 MB of three.js.

What the export keeps out:

- **No mural appearance.** The base's invented imagery and all its colours are dropped. Dot colour is computed from a
  shade value (the surface normal for walls and objects; measured brightness only for the alley pavement, which the base
  keeps as measured).
- **No interiors.** Only the alley corridor is kept: up to 0.3 m behind each wall plane, below 9 m, from just before the
  25th St end to just past 24th St. Back yards, buildings and the street facades at both ends are cut.
- **Sun values only where the wall is really seen.** Cell and segment values use wall-surface points within 10 cm of
  the plane with sky view above 0.02 (points buried in plants or clutter read 0 h in the base). Empty cells take the
  nearest measured cell.

Sun model of the base (see its `FORMAT.md`): clear sky, 2025, hourly NOAA sun positions, ray-traced shadows through the
scan and the OpenStreetMap buildings behind the walls. `uv_dose` is a relative UV proxy (direct beam only, in
"zenith-sun beam hours").

## Fading model

The toy is an illustration, not a prediction. The numbers are rounded, published-style ratings and simple curves.

**Dose.** The base has direct sun only, but much of the UV on a shaded wall comes from the open sky. The toy adds a
diffuse term:

```
dose = uv_dose + 300 × sky_view
```

The 300 is an assumption (it makes diffuse UV about a fifth of the total on the sunniest wall). Doses are compared with a
reference of 320, about the sunniest segment (E24: UV 255, sky view 0.22).

**Pigment loss.** Lightfastness is rated on the Blue Wool scale, 1 (fugitive) to 8 (excellent). Each step up takes
roughly twice the light to fade by the same amount. The toy takes "a Blue Wool 8 paint loses 30% of its colour after 40
years at the reference dose" and halves that time for each step down:

```
years_to_30% = 40 / 2^(8 − BWS)
loss(t)      = 1 − exp(−k · (dose / 320) · t),  k = −ln(0.7) / years_to_30%
```

A lost share of a colour turns into the plaster under it.

| Colour | Pigment | Blue Wool | ASTM class |
|---|---|---|---|
| Titanium white | PW6 | 8 | I |
| Carbon black | PBk7 | 8 | I |
| Yellow ochre | PY43 (natural iron oxide) | 8 | I |
| Red iron oxide | PR101 | 8 | I |
| Ultramarine blue | PB29 | 8 | I |
| Phthalo green | PG7 | 8 | I |
| Arylide yellow | PY74 | 6 | II |
| Naphthol red | PR112 | 6 | II |
| Rhodamine pink | PR81 (rhodamine lake) | 3 | IV–V |
| Methyl violet | PV3 | 2 | V |

So earth colours, blue, green, white and black last; the cheap bright pinks and violets go first, then the organic reds
and yellows.

**Chalking.** UV breaks down the binder and the surface turns powdery and pale: up to 22% towards a light grey of the
colour, with a 14-year time scale at the reference dose (scaled by dose like fading).

**Grime.** Up to 32% towards a dull brown-grey, with a 12-year time scale. It is stronger where the wall is sheltered
(sky view below 0.2: less rain wash, slower drying) and in the splash zone below 0.5 m.

**Sources for the ratings and the curve:**

- ASTM D4303, *Standard Test Methods for Lightfastness of Colorants Used in Artists' Materials* (lightfastness
  categories I–V).
- ASTM D5098, *Standard Specification for Artists' Acrylic Emulsion Paints* (pigments accepted with their lightfastness
  category).
- ISO 105-B02 and BS 1006, the Blue Wool reference scale 1–8, where each reference needs about twice the exposure of the
  one below it.
- Bruce MacEvoy, *handprint.com* guide to watercolour pigments, and *The Color of Art Pigment Database*: per-pigment
  lightfastness tests and ratings (PR81 and PV3 fugitive; PR112 and PY74 good in masstone, weaker in tints; iron oxides,
  PB29, PG7, PW6, PBk7 excellent).
- Manufacturer lightfastness data for acrylic and mural paints (for example Golden Artist Colors and Winsor & Newton),
  which list the same pigments in ASTM I or II.

Sun is one threat; the biggest is lack of money for upkeep.

## Files

| File | What |
|---|---|
| `index.html`, `style.css` | the page |
| `js/data.js` | loads `walls.json`, `cells.bin` and the dots; spot and segment lookups |
| `js/fade.js` | pigments and the fading, chalking and grime model |
| `js/view3d.js` | 3D dot view, sun map, painting on the wall, camera, picking |
| `js/paint.js` | the paint canvas, tools and undo; draws a painting aged for any wall and year |
| `js/app.js` | the page logic: picking, lists, spot info, years, comparison, saving |

## Credits

Alley: Ouster OS1 Max (Rev8) public sample data, CC BY-NC-SA

Murals replaced with blank walls out of respect for the artists' rights

The files in `data/` are derived from that recording and shared under the same licence (CC BY-NC-SA).
