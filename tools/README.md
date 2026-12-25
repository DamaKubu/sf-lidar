# Analysis scripts

These scripts turn Ouster's recordings and San Francisco's open data into the numbers on the
[project page](https://damakubu.github.io/sf-lidar/), the game's street data and the video.

They were written as working scripts, one question at a time, with Claude (Anthropic). They share a few modules, and
some hold values read off a map by eye for these recordings. They are not a general street-measuring tool.

## Which script makes which finding

| Finding on the site | Scripts, in order |
|---|---|
| Kerb to kerb width, car speeds, people per minute | `extract_movement.py`, `street_rideability.py`, `rideability_post.py` (with `sidewalk_squeeze.py`, `legal_pass.py`) |
| Permanent sidewalk width on Jackson (the corrected figure) | `walk_permanent.py`, `walk_permanent_air.py`, `walk_permanent_kerb.py`, `walk_permanent_width.py`, `walk_permanent_people.py` (people taken out by hand), in that order |
| Room to pass, and what parking takes | `parking_room.py`, `parking_full.py`, `parking_finalize.py` |
| Speed against width citywide, kerb ramps, High Injury Network | `citywide_fetch.py`, `citywide_build.py`, `citywide_analyse.py`, `citywide_charts.py` |
| 80 cars tracked from the drone | `drone_grid.py`, `drone_detect.py`, `drone_maps.py`, `drone_track.py`, `drone_widths.py`, `drone_streets.py`, `drone_final_tables.py`, `drone_final_stills.py` |
| Traffic waves | `waves_gaps.py`, `waves_analyse.py`, `waves_car_chart.py`, `waves_drone.py`, `waves_drone_chart.py` |
| Crossing lengths | car: `crossing_length.py`, `crossing_measure_lines.py`, `crossing_final_car.py`; drone: `crossing_drone.py`, `crossing_drone_measure.py`, `crossing_drone_kerb.py`, `crossing_drone_check.py`; both: `crossing_assemble.py`, `crossing_charts.py`, `crossing_still.py` |
| The game's five Rev8 levels | `street_network.py`, `bike_game_export_rev8.py` (with `bike_game_export.py`, `bike_game_export_layers.py`, `street_corridor.py`) |
| The game's Pacific Heights levels (older OS1-128 drive) | `street_network.py`, `bike_game_export_more.py`, `bike_game_export_layers_more.py` |
| The video | `fv_script.py` (words and times), `fv_scene.py`, `fv_walk_scene.py`, `fv_walk_floor.py`, `fv_pack.py`, `fv_flow.py`, `fv_drone.py`, `fv_render.py`, `fv_kit.py`, `fv_shots.py`, `fv_make.py`, `fv_hook_layer.mjs`, `fv_game.mjs`, `fv_game_shots.mjs`, `fv_music.py`, `fv_assemble.py`, `mix_voice.py` |

Shared helpers: `settings.py` (folders), `recording.py`, `probe.py` (what is in a recording), `build_map.py`, `geo.py`,
`street_network_report.py` (Pacific Heights figures), `drone_plot_tracks.py`, `make_music.py` (tones for the video's music).

## Set up

Python 3.11 or newer:

```
pip install -r tools/requirements.txt
export DATA_DIR=/path/to/a/big/folder
```

Recordings go in `DATA_DIR/data/`, results in `DATA_DIR/out/`. Without `DATA_DIR` both go in this repository's folder;
`.gitignore` keeps them out of git. The SLAM and map steps want a lot of memory (they were run with 128 GB) and several
hours. `street_network.py` works on 20 processes by default; lower `WORKERS` if needed.

## Get the recordings

No recording is in this repository: the challenge rules ask for a link to Ouster Studio instead. They are in the
[public collection](https://studio.ouster.com/public/sample_library/public_collection).

| Name in the scripts | Recording in Ouster Studio |
|---|---|
| `chinatown` | "Chinatown - Busy Intersection in Native Color" |
| `brake_lights` (called gough_drive on the site) | ["Drive on Gough Street: brake lights, signal change"](https://studio.ouster.com/share/V96PNUOMAATVXPPB) |
| `embarcadero` | ["Traffic lights on Embarcadero"](https://studio.ouster.com/share/SGTSQMN60FV6NKVU) |
| `traffic_cops` | ["Complex Traffic Signal - Manually managed by Traffic Cops"](https://studio.ouster.com/share/MFC73TM71DFM9I3C) |
| `hilltop_drone` | ["Hilltop San Francisco Urban Neighborhood Drone Mapping"](https://studio.ouster.com/share/SBUY8ZRLAO6UVW46) |

```
ouster-cli source https://studio.ouster.com/share/<id> download
```

## Run it

**1. Citywide data.** Needs no lidar and takes a few minutes. A good first check: it should print 200 survey sites,
3.13 km/h per 3 m of width, and 49.8 % of corners with a ramp on streets under 10 m.

```
cd tools
python citywide_fetch.py
python citywide_build.py
python citywide_analyse.py
python citywide_charts.py
```

DataSF updates its tables, so counts can move a little.

**2. A map of each drive**, for `<name>` in chinatown, brake_lights, embarcadero, traffic_cops:

```
ouster-cli source <recording>.osf slam save --overwrite $DATA_DIR/out/<name>/<name>_slam.osf
python build_map.py $DATA_DIR/out/<name>/<name>_slam.osf --name <name>
python extract_movement.py $DATA_DIR/out/<name>/<name>_slam.osf --name <name> --no-video
```

**3. Streets, then parking.**

```
python street_rideability.py all chinatown brake_lights embarcadero traffic_cops
python rideability_post.py
python parking_room.py all --curb-gap 1.5 --min-width 0.9 --tag _v2
python parking_full.py
python parking_finalize.py
```

The published parking figures are in `out/parking/summary_final_cap25.json`; `summary_final.json` is the same without a
limit on parking depth. The parked cars on Gough and the Embarcadero are listed in `parking_finalize.py`, counted by
eye.

**4. Traffic waves.**

```
python waves_gaps.py brake_lights traffic_cops embarcadero chinatown
python waves_analyse.py $DATA_DIR/out/waves $DATA_DIR/out/streets/rideability $DATA_DIR/out/waves brake_lights traffic_cops embarcadero chinatown
```

**5. Drone.** First copy `out/citywide/raw/streets/data.geojson` to `out/drone_traffic/ref/sf_streets_centrelines.geojson`,
`out/citywide/work_segments.csv` to `out/drone_traffic/ref/`, and `tools/drone_georef_v2.json` to
`out/drone_traffic/georef_v2.json`.

```
ouster-cli source <hilltop recording>.osf slam save --overwrite $DATA_DIR/out/drone_traffic/drone_slam.osf
python drone_grid.py --stage poses
python drone_grid.py --stage cells
python drone_detect.py
python drone_maps.py
python drone_track.py
python drone_widths.py
python drone_streets.py
python drone_final_tables.py
python waves_drone.py $DATA_DIR/out/drone_traffic/track_points.csv $DATA_DIR/out/drone_traffic/tracks.csv $DATA_DIR/out/waves/drone_stopline_crossings.csv
```

`drone_georef_v2.json` places the drone's map on the city. It came from `drone_streetmask.py`, `drone_locate.py`,
`drone_georef.py`, `drone_refine.py` and `drone_local_refine.py`, then a last shift (1 m, −34 m) entered by hand.

**6. Crossings** (after steps 1, 2 and 5).

```
python crossing_length.py --name <name>
python crossing_measure_lines.py $DATA_DIR/out/crossings
python crossing_final_car.py $DATA_DIR/out/crossings
python crossing_drone.py
python crossing_drone_measure.py
python crossing_drone_kerb.py
python crossing_drone_check.py
python crossing_assemble.py
python crossing_charts.py
```

**7. Game levels.** `python bike_game_export_rev8.py scan <name>` for the three streets, then
`python bike_game_export_rev8.py export`. It needs the block files that `street_network.py` writes.

**8. Video.** Each `fv_*.py` file says what it does in its first lines. The type needs the fonts Bricolage Grotesque and
IBM Plex Mono in `DATA_DIR/assets/fonts/`. `fv_game.mjs` needs Node and Chrome.

## What was checked, and what is missing

- Rerun from this folder on 25 Dec 2026: the citywide tables from a fresh download, and the last table steps for parking,
  drone speeds, car waves and crossings from saved intermediate files. They gave the published numbers. The SLAM, map,
  detection, game and video steps were not rerun from this folder.
- The Pacific Heights levels need a georeferenced map (`out/trees/cache/pacific_*`) made by the street-trees study. That
  script isn't here, so those levels, and the steps of `street_network.py` that use them, can't be rebuilt from this
  folder alone.
- `sidewalk_squeeze.py` holds the first sidewalk method, which was wrong: it counted standing people as obstacles. Its kerb and
  parking code is still used by other scripts; its sidewalk widths are not.
- The street-trees, glass and Balmy Alley pieces are not covered here.
