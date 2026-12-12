# San Francisco from lidar

One site for a set of small projects made from Ouster's public lidar sample recordings of San Francisco streets:
a bike game, a paint toy, posters and short videos.

Live: https://damakubu.github.io/sf-lidar/

## What is here

| Path | What |
|---|---|
| `index.html`, `style.css`, `hub.js` | the home page; it draws one card per project from `projects.json` |
| `projects.json` | the project list: titles, one-line descriptions, images, links |
| `game/` | **Door Zone Dash**, the bike game (its own README and CHANGELOG are inside), plays at `/sf-lidar/game/` |
| `paint/` | **Paint your wall**, a Balmy Alley paint-and-fade toy, plays at `/sf-lidar/paint/` |
| `img/` | card images and web-size posters; `img/full/` has the full-size posters |

Plain HTML, CSS and JavaScript. No build step. To run it locally:

```
python3 -m http.server 8000
```

then open http://localhost:8000/.

## Adding a video

Videos are on YouTube, not in this repo. To link one, open `projects.json`, find the project and paste the link into
its `"youtube"` field, for example `"youtube": "https://youtu.be/XXXXXXXXXXX"`. While that field is empty the card
shows its `"status"` text ("Video coming").

## Credits

- Streets: Ouster public sample data (CC BY-NC-SA). Recorded by Ouster with their OS1 sensors (OS1 Max Rev8 for
  Balmy Alley and the main game ride, OS1-128 for Pacific Heights, OS-1-256-RGB for Chinatown). Not captured for this
  project.
- Some pieces also use OpenStreetMap and DataSF data.
- Balmy Alley: murals replaced with invented imagery out of respect for the artists' rights. No real mural is shown.

See `LICENSE`.
