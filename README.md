# Every street picks who it's for

San Francisco streets measured from Ouster's public Rev8 lidar recordings: room to pass a cyclist, car speeds,
sidewalks, parking and crossings, checked against city data. With a bike game on the scanned streets. An entry for the
[Ouster Physical AI Data Challenge](https://ouster.com/insights/events/physical-ai-data-challenge).

**In one line:** wide streets give a car room to pass a cyclist but bring fast cars; narrow streets keep cars slow but
squeeze cyclists into the door zone and leave wheelchair users short of room and kerb ramps. No street I measured works
for everyone.

| | |
|---|---|
| Project page | https://damakubu.github.io/sf-lidar/ |
| Video (3 minutes) | In progress. It will be on the [video page](https://damakubu.github.io/sf-lidar/video/), which has the script now. |
| One-page write-up | https://damakubu.github.io/sf-lidar/writeup/ |
| Game, Door Zone Dash | https://damakubu.github.io/sf-lidar/game/ |

## What is here

| Path | What |
|---|---|
| `index.html`, `style.css`, `hub.js`, `video-embed.js` | the project page |
| `projects.json` | the videos and the cards at the bottom of the page |
| `writeup/` | the one-page write-up, as a web page and as Markdown |
| `video/` | the video page and script |
| `game/` | **Door Zone Dash**, with its own [README](game/README.md) and changelog |
| `paint/` | **Paint your wall**, a paint-and-fade toy on a mural-free scan of Balmy Alley |
| `tools/` | the [analysis scripts](tools/README.md): which script makes which finding, and how to run them |
| `img/` | charts, stills, card images and posters |

## Run it

**The site and game** are plain HTML, CSS and JavaScript, with no build step:

```
python3 -m http.server 8000
```

Then open http://localhost:8000/.

**The analysis** starts from the recordings in Ouster Studio. The citywide part needs no lidar and is the quickest way to
check a result:

```
pip install -r tools/requirements.txt
cd tools
python citywide_fetch.py
python citywide_build.py
python citywide_analyse.py
```

[tools/README.md](tools/README.md) has the rest, step by step, with links to the recordings.

**To add a video**, paste its YouTube link into the `"youtube"` field in `projects.json`. The main video is the
`"video"` entry at the top.

## Data and licences

- **Lidar:** Ouster public sample data, recorded by Ouster, not by me. Car drives and the drone flight: OS1 Max (Rev8),
  native colour. The game's extra Pacific Heights levels and the street-trees section use an older OS1-128 drive. Ouster
  shares its sample data under CC BY-NC-SA. No raw recording is in this repository.
- **City data:** [DataSF](https://datasf.org/opendata/) (PDDL).
- **OpenStreetMap** (ODbL), © OpenStreetMap contributors: one-way streets and lanes for the Pacific Heights levels,
  buildings for the Balmy Alley sun model.
- **Balmy Alley:** murals replaced with invented imagery out of respect for the artists' rights. No real mural is shown.
- **This repository:** the images and data files made from the recordings are shared under CC BY-NC-SA. No licence is
  granted for the code at this time. See [LICENSE](LICENSE).

Libraries, papers and other credits are in the [write-up](writeup/WRITEUP.md).

## AI use

I used Claude (Anthropic) a lot: for the analysis code, the game code, the charts and drafts of the text. I chose the
questions, directed the work and checked the results.
