# Door Zone Dash

A fast three-lane bike ride on real San Francisco streets, scanned by lidar. The main ride is five blocks from an
Ouster OS1 Max (Rev8) sensor, shown in the sensor's own colour: every point carries both depth and colour from the one
sensor, with no camera to calibrate. Kerbs, parked cars, trees, poles and building fronts are where the scan found them.
Traffic, opening doors and obstacles are made up, but the cars drive at the speeds measured on each street (below).

| Ride | Blocks | Recording (Ouster Studio public sample data) |
|---|---|---|
| **Levels 1–5** (Rev8, colour) | The Embarcadero, 189 m: a calm start, all room to pass | *Traffic lights on Embarcadero* (`Traffic-lights-on-Embarcadero.osf`) |
| | Gough St, 135 m + 95 m, one-way, all room to pass | *Drive on Gough Street: brake lights, signal change* (`Drive-on-Gough-Street-Brakelights-Signal-change.osf`) |
| | Jackson St in Chinatown, 143 m + 121 m, one-way, mostly door zone | *Chinatown - Busy Intersection in Native Color* (`chinatown.osf`) |
| **Pacific Heights levels** (OS1-128) | 23 Pacific Heights blocks: California, Sacramento, Fillmore, Laguna, Webster, Jackson, Gough, Buchanan and Washington St | an Ouster OS1-128 drive through Pacific Heights |

Each block is a level: reach its end to clear it and unlock the next. Level 1 teaches by doing: a door opening, cones,
boxes and a slow car, each with a short hint the first time and a second go if you miss it (Settings → Replay tutorial
shows the hints again). One life: a hard crash ends the attempt, and
Retry (any key) puts you back on the same street with the same traffic. Clear all five Rev8 levels to open **Endless**
(the Rev8 blocks round and round, getting faster). **Daily** is the same street for everyone that day; it ends with a
line you can copy and share, and keeps your best and your streak of days as a record (no penalty for missing one).
Clearing level 5 plays a short finale (any key skips it; **Finale** on the start card plays it again): a fly-over of the
five streets with their room to pass and your best line, the share of them where a legal pass fits, then your stars.
Progress stays in your browser.

Play it at https://damakubu.github.io/sf-lidar/game/

## What the game shows

Under California's 3-foot law a driver passing a cyclist needs 4.55 m of free width: car 1.85 m + 0.91 m gap + rider
0.79 m + 1 m door zone. From our street measurements: on the scanned Pacific Heights blocks the median free width is 3.83 m. A legal pass outside the door
zone fits on 46.2% of the street length, a legal pass only with the rider in the door zone on 41.6%, and none at all
on 12.2%.

The game uses the scanned free width every half metre of the side you ride, so its per-block figures differ from the
whole-street ones above. The Embarcadero's free width is counted to its median only. You see it in three places that always agree:

- **On the road:** the 1 m door zone is hatched beside the parked cars, and the line cars pass on is green (room to
  pass), amber (a pass only if you ride in the door zone) or red (no room) for the next 40 m.
- **The panel at the bottom:** the same word and colour, the free width against the 4.55 m mark, and "▲ car behind"
  when a car comes up behind you ("▲ car waiting" with a bar that fills while it tailgates).
- **The block label** as you ride into a block: the share of it, on your side, with a legal pass outside the door zone,
  and how fast the cars there drive.

Cars in the middle lane and oncoming cars drive at the speeds measured on that street, in km/h, median and 85th
percentile: Jackson St in Chinatown (9.9 m kerb to kerb) 13.5 and 21.6, Gough St (17 m) 25.3 and 28.8, The Embarcadero
(14.8 m, one side) 24.2 and 41.7. These come from the Rev8 drives, the recording car's speed while moving, worked out
from the lidar. The Pacific Heights levels are an older OS1-128 drive, so they use the cars a Rev8 sensor on a hilltop
drone saw on nearby streets: 23.6 [20.8–25.7] and 29.7, 80 cars. Each car draws its own speed around the median with a
tail past the 85th percentile. A car in your lane stays under 85% of your speed so you still catch it, which trims the
Embarcadero's fast tail; oncoming cars go at most 47 km/h. Cars from behind still have to outrun you, so they keep
going about 25 km/h faster than you.

Cars from behind read the next 25 m of street, and come more often where it is narrow:

- **Green:** they pass with 3 ft whatever you do.
- **Amber:** hold your lane and the car tailgates, honks, then overtakes anyway: a CLOSE PASS, and on the centre line
  it clips you. Drop into the door zone and it passes safely, but doors open there more the longer you stay. Back out
  quickly after it has gone: IN AND OUT.
- **Red:** any overtake is a close pass. Hold the centre line and the car waits; when the street widens, HELD YOUR
  LANE pays for every second it waited.

Reading the street right raises the street-sense multiplier (×2 to ×4 on coins and these bonuses); a close pass resets
it. Practice runs skip the tailgating.

**After each attempt** a short debrief: a top-down map of the street you rode, coloured by room to pass, with your line
drawn over it (door zone, lane, centre line, sidewalk) and marks where a car close-passed you, a door hit you or you held
your lane; one plain sentence on where you rode against what the street allowed; and how much of the ride had room for
a legal pass. **Street sense** (0–100) is logged quietly while you ride and only shown there: time spent where your
position fits the street (out of the door zone on green and amber, on the centre line on red), less close passes,
doors and bumps, plus held lanes. Stars: one for clearing a level, two for street sense 60+, three for 80+ with no close
pass.

## Play

| | Keyboard | Phone |
|---|---|---|
| Start, skip the replay, ride on | any key | tap |
| Switch lane | ← → (or A D) | swipe left / right |
| Jump | ↑, W or Space | tap or swipe up |
| Drop fast | ↓ or S | swipe down |
| Camera: Behind, Chase, POV | C | ⚙ |
| Look: next lidar layer | V | ⚙ |
| Music | M | ⚙ |
| Settings (pauses) | Esc | ⚙ |

The three lanes are all on your side of the road: the **door zone** beside the parked cars (doors crack open, blink,
then swing: jump them), the **middle** (slow traffic, double-parked cars, delivery vans) and the **centre line** (cars
from behind overtake here; on two-way streets, now and then one overtaking the other way comes at you: dodge it, or jump just before it
meets you for a HEAD-ON HOP). → from the door zone hops the kerb onto the **sidewalk** at the next gap in the parked
cars: illegal in San Francisco (Transportation Code 7.2.12), so after 3 s it costs coins, and people walk there.

- **Cones and boxes:** smash through them. **Bins, barriers, cars and vans:** jump them or crash.
- **Car roofs:** land on any normal car and hop roof to roof (ROOF ×2, ×3 …). Trucks are too tall from the street,
  but not from a car roof.
- **Cars from behind:** jump as one reaches you to surf its roof for 3.5 s.

**Crashes:** a light crash costs an arm (slower lane changes), then a leg (slower, lower jump), then your head (the
view wobbles), and resets the street-sense multiplier. The next one, a head-on into something big, or a hard crash at
58 km/h or more ends the attempt, with a slow-motion replay (any key skips it) and a crash-style score.

## Settings

- **Look:** Auto (default: each street in its own light, below), Colour (the Rev8 sensor's own colour; on the
  OS1-128 blocks, near-IR and reflectivity shaded and tinted by what each point is), Reflectivity, Near-IR photo,
  Height, Drawn street (the low-poly model built from the scan). Auto, Colour and Drawn street show each street in its
  own light: its own sky, fog, light on the cars and grade of the scan's colour, with a title card as you ride in.
  Gough St 1 a grey afternoon, Gough St 2 fog rolling in, The Embarcadero a bright bay morning, Jackson St 1 evening
  light, Jackson St 2 after dark (in reflectivity, so signs and plates glow), the Pacific Heights blocks a golden
  afternoon and a green morning in turn. Reflectivity, Near-IR photo and Height show the sensor's layers on black.
- **Camera:** Behind (default), Chase, POV (bars, gloves and a mirror that shows the car behind).
- **Quality:** Auto (low on phones, steps down if a ride stays under 50 fps), High, Low.
- **Ghost:** on (default) or off. On levels, the daily street and practice, a faint rider shows your best go on the
  same street.
- **Music:** on or off.
- **Tilt steer:** off (default) or on: in a free ride, tilt the phone to steer (it zeroes on how you hold it as the ride starts).
- **Play log:** on (default) or off. Records your runs in this browser only (frame times, inputs and what they did, jumps, events, crashes, dot loads, errors; the last few runs, 200 KB at most). **Copy log** copies a summary line and the log (if the phone won't allow it, the text shows to copy by hand); **Clear** empties it. `python3 tools/read_log.py log.txt` prints a report from a copied log.

## Practice

The start card has a Practice row that drops you straight into one situation: Car surf, Roof hops, Doors, Kerb hop.
Practice runs use the Rev8 blocks, starting on Jackson St, and their scores don't count.

## Version B · Free ride

A separate mode on the start card (its own row, the five Rev8 levels and Endless, all open, with records kept apart from
the main game). No lanes to snap to: the bike goes where you steer it, across your whole side of the street from just
over the centre line, through the door zone and up the kerb onto the sidewalk (no further than the building side).

| | Keyboard | Phone |
|---|---|---|
| Steer | ← → (or A D), held | drag left / right anywhere on the lower half (relative to where the finger went down), or tilt (Settings → Tilt steer) |
| Pedal | ↑ or W, held | by itself |
| Brake | ↓ or S, held | hold BRAKE (bottom left) |
| Jump | Space | JUMP (bottom right) or swipe up |

- **The bike:** 0–32 km/h (0–9 m/s), pedalling up to speed and rolling down slowly without it. The bars set a lean, the
  lean turns the bike, and the turn is wider the faster you go (a turning radius of about 9 m at full speed, 3 m at 20 km/h); let go
  and it straightens along the street. The rider and the bike lean into the turn, and the camera swings round behind
  your heading. The jump is the same arc as the main game: car roofs, roof hops, trucks from a roof and car surfing all work.
- **The street is bands, not lanes:** the door zone is any part of you within 1 m of the parked cars, then the middle,
  then the centre line. Cars from behind, the doors that open while you ride the door zone, room to pass and the
  debrief (time in the door zone, street sense, the map) all read where you actually are. The kerb takes a little hop up
  or down wherever you cross it; a scanned parked car is in the way (brush its side and you slide along it, ride into its
  back and it's a crash) unless you're over its bonnet in a jump.
- **People:** riding into someone is a crash, as in the main game. You may jump a person only if you clear them, head
  and all (10 cm over it); if your wheel comes through their head height (from 35 cm below the top of a 1.75 m person) you clip it: they
  stagger, rub it and shout, you lose street-sense points (an H on the debrief map) and take a light crash. Clearing
  someone cleanly earns nothing, and the main game's CLOSE CALL bonus for passing close to people is off here.

Test hooks (add to the URL): `#bot` (the game plays itself and logs), `#lanes`, `#surf`, `#roof`, `#side`, `#keys`,
`#rag60card`, `#finale` (straight to the finale), `#crashcount` (crash, replay, Retry and Next level in each camera: one bike in view
at every step), `#truckhits` (every way into a truck at 60 and 30 fps: how high and how far the body goes, and when it settles), `#free` (free ride: turning radius at two speeds, brake, pedal, jump, the kerb, the door zone, roof hops and a
car surf), `#freehead` (a person walked into, cleared, then clipped; stops on the clipped head), `#freeturn` (`#free`, then stops
mid-turn). `classic.html` is the earlier, slower game mode.

## Files

| File | What it is |
|---|---|
| `index.html` | the page: layout, styles, and the scripts below in order |
| `js/core.js` | shared helpers (seeded random, storage), renderer, scene, camera, game-wide constants and state |
| `js/logger.js` | the play log: frame times, inputs, jumps, events, crashes, errors; Settings → Play log |
| `js/models.js` | low-poly meshes: bike, rider, vehicles, doors, people, cones, coins |
| `js/render.js` | lidar dots (shader, looks, quality, streaming in slices along the street), each street's light, street guide, cameras, crash replay |
| `js/levels.js` | scanned blocks and lanes, ride orders, level progress and records, daily street, ghost |
| `js/traffic.js` | obstacle rows, jams, doors, people, cars from behind and oncoming |
| `js/physics.js` | the rider each step, collisions, crashes, the ragdoll |
| `js/audio.js` | sound effects and music |
| `js/ui.js` | status panel, messages, debrief card, settings, menu |
| `js/finale.js` | the finale after level 5: fly-over of the five streets, captions, closing card |
| `js/tutorial.js` | level 1's scripted beats and second goes, the one-time hints and Replay tutorial |
| `js/freeride.js` | Version B · Free ride: steering, pedalling, braking and leaning, its camera, touch and tilt input, people's heads, its start-card row and records, `#free` hooks |
| `js/main.js` | input, starting a ride, practice set-ups, frame loop, boot, test hooks |
| `classic.html` | classic mode |
| `tools/read_log.py` | prints a readable report from a copied play log |
| `street.js` | builds the low-poly street from the measured kerbs, cars, trees, poles and buildings |
| `levels_rev8.json` | the five Rev8 blocks: length, kerb lines, parked cars, free width, scene features, recording |
| `rev8_layers0.png` … `rev8_layers4.png` | their dots with colour, 600,000–640,000 a block, packed losslessly into PNGs (about 4.8 MB each); fetched as you ride |
| `layers_rev8.json` | per Rev8 block: file, point count, layer order and white balance |
| `levels.json`, `levels_more.json` | the OS1-128 blocks 0–5 and 6–23 (block 5, the older Chinatown export, is no longer ridden) |
| `layers0.png` … `layers23.png` | their dots, 600,000 a block, fetched as you ride |
| `layers.json` | per OS1-128 block: file, point count and the order of the layer bytes |
| `level0.png` … `level5.png` | the earlier dots, used by classic mode |
| `releases/v0.1.0/` | the first version, still playable |

## Host it

A static site with no build step; it needs internet access for three.js (cdnjs) and Google Fonts. On GitHub Pages:
Settings → Pages → Deploy from a branch → `main` / root. Locally: `python -m http.server 8000` in this folder, then
open http://localhost:8000 (opening the file directly won't load the levels).

## Credit

Streets: Ouster OS1 Max (Rev8) public sample data from Ouster Studio (The Embarcadero, Gough St, Chinatown), and the
Ouster OS1-128 Pacific Heights sample drive for the extended ride. The crossings between blocks weren't
scanned; in the lidar look they are filled with made-up road dots. The game code, models and the 8-bit music are
original. Nothing behind building fronts was captured or shown.

Level data (`levels*.json`, `level*.png`, `layers*`, `rev8_layers*`) is derived from Ouster sample data, licensed CC BY-NC-SA: credit
Ouster, non-commercial use, share alike. The game code is separate from that licence.
