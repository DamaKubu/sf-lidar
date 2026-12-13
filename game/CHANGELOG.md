# Changelog

Play the latest at https://damakubu.github.io/sf-lidar/game/ and the original at https://damakubu.github.io/sf-lidar/game/releases/v0.1.0/

## Unreleased
- Riding, not running. The rider's legs went round with the wheel, so the cadence rose with speed: 134 rpm at the start, 240 at 58 km/h, 370 at 90, a blur like running legs; in POV the eyes bobbed up and down twice per pedal turn, so at speed the view stepped like footsteps; in a lane change the bike slid sideways like a runner side-stepping, always pointing straight down the street; and every landing ended in a bouncy squash-and-wobble. Now the pedals turn at a cyclist's cadence (by speed, never over 90 rpm) and stop while you freewheel: in the air, on a roof, for a moment after a landing, and in the free ride whenever you aren't pedalling or are braking. The POV has no vertical bob, only a slight side-to-side sway at the pedals' pace. The bike turns its nose towards the lane it's moving to (up to 16°) and leans into it, easing back as it settles. A landing is one soft squash with no wobble. Jump height, timing and reach are unchanged, as are the pause, the slow motion, lane-change timing, speeds and every seeded run.
- Each street in its own light, so a new level feels like somewhere new: its own sky (a gradient down to the horizon), fog, light on the bikes, cars and people, and grade of the scan's own colour. Gough St 1 a grey afternoon, Gough St 2 fog rolling in (you see about 110 m), The Embarcadero a bright bay morning, Jackson St 1 warm evening light, Jackson St 2 after dark (in reflectivity, so signs, plates and paint glow), the Pacific Heights blocks a golden afternoon and a green morning in turn. The light crossfades as you ride from one block into the next. Auto now shows each street its own layer instead of a new layer every block (and no longer cycles on the start card); Reflectivity, Near-IR photo and Height still show the sensor's layers on black. The colour is the scan's own: the Rev8 dot files already carry it, so nothing new was downloaded.
- A title card as you ride into a street: the level (or block), the street and its light, for 2.4 s.
- Less lag. Every dot of every loaded block was drawn every frame (about 1.9–2.5 million on a computer, also behind you and far past the fog); each block is now cut into 16 m slices along the street, and a slice behind the camera or wholly past the fog isn't drawn: about 0.7–1.1 million a frame. A block's dot picture is read a strip at a time instead of in one go, and the word pop-ups (BONK!, CAR SURF! …) each left a texture on the graphics card for good, about 13 a minute; they're freed now. The status panel no longer rewrites its bars when nothing changed. Measured in Chrome (412×915 phone view, Low quality, CPU slowed 4×): script time a frame on the start card 2.8 → 1.4 ms, on the five levels 3.1–5.9 → 1.5–2.7 ms, in Endless after 30 s 4.8–10.0 → 2.3–3.5 ms, the frame rate there 53–59 → 59–60 fps; on a laptop GPU (RTX 3050 Ti, 2880×1620) 2.3–2.9 → 2.1–2.2 ms of GPU time a frame.

## v0.20.0
- Cars drive at the speeds measured on each street. Middle-lane and oncoming cars each draw a speed around the street's median, with a tail past its 85th percentile (km/h, median / 85th percentile): Jackson St in Chinatown 13.5 / 21.6, Gough St 25.3 / 28.8, The Embarcadero 24.2 / 41.7, from the Rev8 drives (the recording car's speed while moving); the Pacific Heights levels, an older OS1-128 drive, use 23.6 / 29.7 from the Rev8 hilltop drone over nearby streets (80 cars). Before, middle-lane cars went at 35–60% of your speed and oncoming cars at 34–43 km/h whatever the street.
- The block label as you ride into a level says so: "Cars here: typically 25 km/h, fastest 15% over 29 (measured by lidar)", or "(drone, nearby streets)" in Pacific Heights.
- Clamped to keep it playable: a car in your lane stays under 85% of your speed, so you still catch it (this trims the Embarcadero's tail, whose fastest 15% go over 42 km/h, to about 28–32 km/h at level speed; the label keeps the real numbers); oncoming cars go at most 47 km/h and no moving car under 5 km/h. Cars from behind are unchanged: they still have to outrun you. Parked cars and doors are unchanged.
- The block label wraps its lines on a phone instead of running off the screen.

## v0.19.0
- Version B · Free ride, a separate mode on the start card: no lanes, you steer the bike anywhere on your side of the street and up the kerb, pedal (↑) and brake (↓) between 0 and 32 km/h, and lean into turns that are wider the faster you go, with the camera following your heading; on a phone, drag on the lower half to steer, the bike pedals by itself, BRAKE and JUMP buttons, swipe up to jump, tilt steering in Settings. Jumps, roofs, car surfing, doors, cars from behind and room to pass work as before, with the door zone a 1 m band; jumping a person only counts if you clear their head, and clipping it costs street sense and a light crash. The five Rev8 levels and Endless, all open, with their own records.

## v0.18.1
- Fixed the crash body flying when you hit a truck: riding or jumping into a truck (or a van) no longer launches you up over its roof; you bounce off it, drop onto the road a couple of metres back and lie still in about a second and a half. Crashing while beside one starts the body at its nearest side, not 9 m back at its rear doors.

## v0.18.0
- Snappier jump: the top comes at 0.37 s instead of 0.53 s, a shorter hang there and a faster fall, 0.67 s in the air instead of 0.94 s; the same 2.15 m peak, so car roofs, roof hops, car to truck, kerb hops and head-on hops are all still in reach. Swipes act from 20 px instead of 28, and a second finger no longer sets off a jump.
- Fixed a second bike and rider after a crash: the first-person bike stayed in view through the tumble, replay and debrief, and on Retry the ghost of the go you just crashed sat on your own bike (it now fades out when it is within a few metres of you).
- Fixed the crash body shooting off down the street: riding into the back of a van or truck started it inside the vehicle, and its joints pushed the whole body along; it now falls, tumbles and slides as far as the speed you hit at allows.
- The last Pacific Heights level no longer offers Endless before the five Rev8 levels are cleared; a held arrow key moves one lane instead of sliding you up the kerb; on a phone the finale's caption and skip line no longer sit on the settings button and the data credit.

## v0.17.0
- Level 1 is a tutorial you ride: a car door cracks open (leave the door zone), cones (switch lane), boxes (jump), a slow car (jump onto its roof), with coins showing the line and a 2–4 word hint (keys on a keyboard, swipes on a phone) until you've done it; miss one and the street winds back for a second go, in slow motion where timing matters. Level 2 explains the panel the first time a car comes up behind, level 4 the choice on the first narrow stretch. Hints show once; Settings → Replay tutorial.
- Finale: clearing level 5 (or Finale on the start card once all five are cleared) plays a skippable fly-over of the five Rev8 streets, their riding side lit green, amber or red every half metre and your best line drawn over it, with what these streets allow and the wider Pacific Heights measurement, then a card with your stars and street sense.

## v0.16.0
- Play log for phone testing (Settings → Play log, on by default): frame times per second, every swipe, tap and key with what it did, lane changes, jumps and landings, close passes, doors, surfs, kerb hops, crashes (what, how fast, where, whether it was in view), dot loads and errors. It stays in the browser (the last few runs, 200 KB at most); Copy log puts a one-line summary and the log on the clipboard, and `tools/read_log.py` turns it into a report.

## v0.15.0
- Game code split into modules under `js/` (no behaviour change; seeded runs identical).
- This repo is now only the game: the paper and its links are removed.

## v0.14.0
- Fixed level 1 showing a black street (its dots were placed 400 m ahead); the block you're on loads first, and a failed dot file falls back to the drawn street with a note.
- New crash ragdoll: jointed body with natural limits, soft joints that relax into a natural pose, sliding and settling on the street and on vehicles.

## v0.13.0
- Levels instead of hearts: each Rev8 block is a level with one life, a quick Retry on the same seeded street, stars, and the next level unlocked; the Pacific Heights blocks are a second set, and Endless opens once all five Rev8 levels are cleared.
- A short debrief after every attempt: a top-down map of the street coloured by room to pass with your line and the close passes, doors and held lanes on it, one plain sentence, and a quiet street-sense score with your best.
- Daily street: the same seeded ride for everyone that day, a copyable share line, your best and your streak kept as a record.
- Ghost of your best go on levels, the daily street and practice (Settings → Ghost).

## v0.12.0
- The main ride is now Ouster OS1 Max (Rev8) data in the sensor's own colour: The Embarcadero, Gough St and Jackson St in Chinatown, from calm to the door-zone squeeze, round and round.
- The Auto look opens on native colour (white-balanced and brightened for the game camera), then reflectivity, near-IR and height.
- One-way streets now play like the rest: cars pass on the centre line, tailgate and close-pass where it is narrow; there is just no traffic the other way.
- The 23 OS1-128 Pacific Heights blocks are the Extended ride on the start card; practice runs use the Rev8 blocks.

## v0.11.0
- Calmer screen: one top bar, one status panel at the bottom (room to pass in words and colour, the width, the car behind), one message at a time; the menu, settings and end card trimmed down.
- The rider is never hidden behind lidar dots, dots are smaller, and the road shows room to pass as one coloured line beside the door-zone hatch.
- Quicker back on the bike: any key skips the tumble and replay; respawn clears the traffic around you; doors always crack open before they swing.
- Camera lifts over car and truck roofs and hides a vehicle right at the lens; darker first-person gloves.
- Removed free steering, the See-through and What it is looks, and the Head-on and Crash test practice runs; fixed the Auto look crossfade.

## v0.10.0
- Unfair crashes fixed (mid-air rear-ends, roof to roof, sidewalk colliders, leaving a ghost inside a vehicle); crashes say what hit you.
- Optional free steering (Settings → Steering).

## v0.9.0
- Street width drives play: door-zone hatch, road tint ahead, cars tailgate and close-pass on narrow stretches, street-sense multiplier.
- More realistic traffic; first-person POV with a mirror.

## v0.8.0
- Room-to-pass meter and end-of-run share; phone quality modes; merged models; rebuilt truck, people and props.

## v0.7.0
- Reliable kerb hop; new car, van and bus models; head-on hops; Behind / Chase / POV cameras.

## v0.6.1
- Rebuilt bike and rider; colours match the preview renders.

## v0.6.0
- 24 blocks (18 new Pacific Heights streets), dots load as you ride.

## v0.5.0
- 3 lives, music on the menu, pedestrians, sidewalk riding line, Auto layers per block.

## v0.4.0
- Lidar layers (V), car-to-truck fix, moving traffic, doors on both sides, people getting out, sidewalk, injuries.

## v0.3.0
- 60 fps fixed-step physics, practice menu, block labels, Chinatown block.

## v0.2.0
- Audible sound, crash replay, car surfing polish, longer runs.

## v0.1.0
- First version: a simple three-lane ride on six scanned blocks.
