# Every street picks who it's for

Room to pass, car speeds and sidewalks on three San Francisco streets, from Ouster Rev8 lidar. An entry for the Ouster
Physical AI Data Challenge. Web version: https://damakubu.github.io/sf-lidar/writeup/

## Question and argument

Who is a street built for? I measured three streets from Ouster's public Rev8 recordings and checked the pattern against
city data. Wide streets give a car room to pass a cyclist, and they get fast cars, though the posted limit is usually the
same 25 mph. Narrow streets keep cars slow, but squeeze cyclists into the door zone and have fewer
kerb ramps for wheelchairs. Width alone doesn't slow cars; friction does (parked cars, people, queues). No street I measured
works for everyone.

## Rev8 data used

- Car drives, OS1MAX-080-256U, native RGB: **chinatown** (Jackson St), **gough_drive**, **embarcadero**,
  **traffic_cops** (a signalised intersection, counts only).
- Drone, OS-1-MAX-256-RGB: **hilltop_drone**, 404 s over Pacific Heights.
- Ouster public sample data. I did not record it. The game's extra Pacific Heights levels use an older OS1-128 drive;
  that is not part of the findings.

## Method in brief

- SLAM maps of each drive (Ouster SDK). Kerbs and parked cars found in the map; free width every 0.5 m.
- Room to pass: car 1.85 + 3 ft gap 0.91 + rider 0.79 = 3.55 m (California 3-foot law), + 1 m for doors per parked side.
- Moving objects: changed voxels, clusters, a tracker; the car's own motion removed with SLAM poses.
- Sidewalk clear width on Jackson, kerb to building front; people removed, those standing still by hand.
- Drone: cars tracked from above and matched to streets. DataSF: street width, 2016 speed survey, injury crashes, kerb
  ramps, joined per street segment.

## Key findings

| | Jackson St (Chinatown) | Gough St | The Embarcadero |
|---|---|---|---|
| Kerb to kerb (lidar) | 9.9 m | 17.0 m | 14.8 m (one side of a divided street) |
| Room to pass outside the door zone | 24 % [13–37] (both kerbs parked) | 100 % | 100 % |
| Recording car, median / max | 13.5 / 24 km/h | 25 / 32 km/h | 24 / 47 km/h |
| Other cars along the street, median | 7 km/h (n = 8, queue) | 22–25 km/h (n = 7–14) | too few (n = 5) |
| Posted limit (city data) | 20 mph | 25 mph | 25–30 mph |
| City speed survey (2016) | none | 43 km/h | 50 km/h |
| People walking, per minute | 24.5 | 1.3 | 2.9 |
| Sidewalk under 1.8 m clear | about 4 %, at most 15 % (was 30 %, wrong) | not verified | not verified |
| Corners with kerb ramps (city data) | 54 % | 84 % | 86 % |
| On the High Injury Network | all of it | 77 % | none |

**Citywide** (200 survey sites): measured speed rises 3.1 km/h per 3 m of width [2.6–3.7], 2.1 after limit and
street-type controls; median 34 km/h under 10 m, 44 km/h over 20 m, posted limit 25 mph in every width band. Corners on
streets under 10 m: 50 % have kerb ramps; 10 m and wider: 72–83 %.

**Drone:** 80 cars on 12–16 m streets, median 24 km/h, no width effect (wider minus standard −0.4 km/h [−5.1 to 3.9]).

**Traffic waves:** stop and start ripples ran backward at a Gough St light at about 18 and 22 km/h (n = 2, 5;
about 20 in Sugiyama et al. 2008); reaction about 1.5 s, gaps 1–2 s.

**Parking:** parked cars take 35 % of Jackson's road; with one side cleared there is room to pass all the way (the old
33.5 % missed parked cars).

**Crossings:** 61 crosswalks measured kerb to kerb: Jackson about 9 m, Pacific Heights 13.7 m (n = 44, no signals). At the
signal on Stockton St (13.5 m), timing for 0.914 m/s leaves the average woman over 65 (0.8 m/s) 2 s short if she starts
at the end of WALK; Gough's bulb-outs save a slow walker 4.5 s.

![SFMTA 2016 survey speeds against width, with our three drives](img/width_vs_speed.png)

![Car speeds seen from the Rev8 drone over Pacific Heights](img/drone_speed_by_street.png)

## Limits

- Three drives, one driver. Width is mixed up with signals, time of day and street type. It shows a pattern; it doesn't
  prove one.
- Few tracked cars per street, ±2–3 km/h each. The tracker misses cars driving alongside.
- City widths are 2014 estimates (1–2 m narrower than lidar); the speed survey is from 2016; no traffic counts, so
  injury rates partly measure use.
- Kerb ramps could not be counted from the lidar; ramp figures are the city's inventory.
- The drone sees cars only. Bikes and people are too small to track.
- Traffic waves: tiny samples (n = 2–5), and no true phantom jam in these recordings.
- Drone crossings: 44 of 76 kept, those near the city's width for the same street.

## On the site

- **Door Zone Dash**, a bike game on the scanned blocks. Its finale: a legal pass fits outside the door zone on 70 % of
  the ride, only in the door zone on 30 %, nowhere on 0 % (the 30 % is Jackson, by the game's earlier count). From v0.20.0 the cars drive at the speeds measured on each
  street.
- A 3-minute video and its script: https://damakubu.github.io/sf-lidar/video/
- Site: https://damakubu.github.io/sf-lidar/ · Code: https://github.com/DamaKubu/sf-lidar

## Credits

**Lidar:** Ouster public sample data (CC BY-NC-SA), recorded by Ouster.

**Outside data:** DataSF (PDDL): streets, speed limits, traffic signals, 2016 speed survey, injury crashes 2017–2025, High Injury
Network 2024, curb ramps, sidewalk widths and right-of-way 2014, bike network, arterials. OpenStreetMap (ODbL): game levels in Pacific Heights.
Elsewhere on the site: DataSF street trees and building footprints.

**Libraries:** Ouster SDK and ouster-cli (SLAM), NumPy, SciPy, pandas, Open3D, Numba, Matplotlib, Pillow, OpenCV,
imageio-ffmpeg, requests. Game: three.js r128, Google Fonts (Bricolage Grotesque, IBM Plex Mono).

**Ideas:** design speed and "stroads", from the YouTube channel Not Just Bikes. Fitzpatrick et al., TRR 1751 (lane width
and speed) and TCRP 112 (walking speeds); Asher et al. 2012 (walking speed over 65); Potts, Harwood & Richard 2007 (narrow urban
lanes and crashes); Sugiyama et al. 2008 (waves).

**AI tools:** I used Claude (Anthropic) a lot: for the analysis code, the game code, the charts and drafts of this
text. I chose the questions, directed the work and checked the results.
