"""More bike game blocks (out/streets/game_more/), the six levels of bike_game_export.py left as they are.
levels.json: the six entries copied unchanged from out/streets/game/levels.json, then one entry per block in MORE,
made the same way as bike_game_export.py plus street, cross streets ("from", "to") and one_way; level<N>.png for the
new blocks (300,000 points, classic mode reads them).
Run:  python tools/bike_game_export_more.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import bike_game_export as bge  # noqa: E402
from settings import DATA_DIR

ROOT = DATA_DIR
OUT = ROOT / "out" / "streets"
GAME = OUT / "game"
MORE_DIR = OUT / "game_more"
FIRST = len(bge.LEVELS)
# (block id, street, from, to, crop along s or None, one_way) after the first six, easiest first (share of the block
# where a legal pass fits falls); the Gough St colour clip (no GPS, so no cross streets) last
MORE = [("b008", "California St", "Laguna", "Buchanan", None, False),
        ("b010", "California St", "Webster", "Orben Pl", None, False),
        ("b011", "California St", "Orben Pl", "Fillmore", None, False),
        ("b023", "Laguna St", "Clay", "Washington", None, False),
        ("b029", "Webster St", "Clay", "Washington", None, False),
        ("b020", "Sacramento St", "Gough", "Octavia", None, False),
        ("b014", "Fillmore St", "Clay", "Washington", None, False),
        ("b012", "Fillmore St", "California", "Sacramento", None, False),
        ("b026", "Jackson St", "Octavia", "Laguna", None, False),
        ("b019", "Gough St", "Sacramento", "Clay", None, False),
        ("b005", "Buchanan St", "Sacramento", "Clay", None, False),
        ("b007", "Laguna St", "California", "Sacramento", None, False),
        ("b018", "Gough St", "Clay", "Washington", None, False),
        ("b015", "Washington St", "Webster", "Fillmore", None, False),
        ("b003", "Buchanan St", "Washington", "Jackson", None, False),
        ("b017", "Washington St", "Gough", "Octavia", None, False),
        ("b024", "Washington St", "Octavia", "Laguna", None, False),
        ("b027", "Washington St", "Buchanan", "Webster", None, False),
        ("b000", "Gough St", None, None, None, True)]


def main():
    MORE_DIR.mkdir(parents=True, exist_ok=True)
    only = [int(a) for a in sys.argv[1:]]
    blocks = {b["id"]: b for b in json.loads((OUT / "blocks.json").read_text())}
    cars = pd.read_csv(OUT / "parked_vehicles.csv")
    stations = pd.read_csv(OUT / "stations.csv")
    summary = pd.read_csv(OUT / "blocks_summary.csv").set_index("id")
    index_file = MORE_DIR / "levels.json"
    if index_file.exists():
        index = json.loads(index_file.read_text())
    else:
        index = json.loads((GAME / "levels.json").read_text())
    for offset, (block_id, street, from_st, to_st, crop, one_way) in enumerate(MORE):
        number = FIRST + offset
        if only and number not in only:
            continue
        entry = export_level(number, blocks[block_id], level_name(street, from_st, to_st, one_way), crop, one_way, cars, stations, summary)
        entry["street"] = street
        entry["from"] = from_st
        entry["to"] = to_st
        while len(index["levels"]) <= number:
            index["levels"].append(None)
        index["levels"][number] = entry
    index_file.write_text(json.dumps(index))


def level_name(street, from_st, to_st, one_way):
    if from_st is None:
        name = f"{street} · colour scan"
    else:
        name = f"{street} · {from_st}–{to_st}"
    if one_way:
        name += " (one-way)"
    return name


def export_level(number, block, name, crop, one_way, cars, stations, summary):
    """The per-level step of bike_game_export.main, with one_way given (the Gough St clip has no map data for it)."""
    block_id = block["id"]
    saved = np.load(OUT / "blocks" / f"{block_id}.npz")
    length = float(saved["station"][-1] + 0.125)
    s0, s1 = crop if crop else (0.0, length)
    part = bge.export_points(block, (s0, s1), cars, stations)
    keep = (part["s"] >= s0) & (part["s"] <= s1)
    part = {k: v[keep] for k, v in part.items()}
    scene = bge.features(part, saved, s0, s1)
    cells = np.floor(np.stack([part["s"], part["d"], part["z"]], axis=1) / bge.THIN_M).astype(np.int64)
    _, first = np.unique(cells, axis=0, return_index=True)
    part = {k: v[first] for k, v in part.items()}
    if len(part["s"]) > bge.MAX_POINTS:
        pick = np.sort(np.random.default_rng(number).choice(len(part["s"]), bge.MAX_POINTS, replace=False))
        part = {k: v[pick] for k, v in part.items()}
    rgb = bge.colours(part)
    cm = np.stack([np.round((part["s"] - s0) * 100), np.round(part["d"] * 100), np.round(part["z"] * 100)]).astype(np.int16)
    bge.write_png(MORE_DIR / f"level{number}.png", cm.tobytes() + rgb.T.copy().tobytes())
    rows = (saved["station"] >= s0) & (saved["station"] <= s1)
    mine = stations[(stations["block"] == block_id) & stations["s"].between(s0, s1)]
    parked = cars[(cars["block"] == block_id) & (cars["s_end"] > s0) & (cars["s_start"] < s1)]
    row = summary.loc[block_id]
    if one_way:
        free, cls = mine["clear_width_m"], mine["category"]
    else:
        free, cls = mine["half_right_m"], mine["category_right_dir"]
    print(f"level {number} {name}: {len(rgb):,} points, {len(parked)} cars, {(s1 - s0):.0f} m; "
          f"{len(scene['buildings'])} building fronts, {len(scene['trees'])} trees, {len(scene['poles'])} poles, {len(scene['boxes'])} boxes", flush=True)
    return {
        "name": name, "file": f"level{number}.png", "points": int(len(rgb)), "length": round(s1 - s0, 2), "one_way": one_way,
        "colour_scan": "rgb" in part,
        "kerb_step": 0.25, "kerb_left": np.round(saved["left"][rows], 3).tolist(), "kerb_right": np.round(saved["right"][rows], 3).tolist(),
        "cars": [{"side": c["side"], "s0": round(c["s_start"] - s0, 2), "s1": round(c["s_end"] - s0, 2), "inner": round(c["inner_m"], 2),
                  "outer": round(c["outer_m"], 2), "h": round(min(c["height_m"], 2.2), 2)} for _, c in parked.iterrows()],
        "stations": {"s": np.round(mine["s"].to_numpy() - s0, 2).tolist(),
                     "free": np.round(free.to_numpy(), 2).tolist(),
                     "cls": cls.astype(int).tolist(),
                     "measured": mine["measured"].astype(bool).tolist()},
        "pct": [float(row["pct_legal"]), float(row["pct_door_zone_only"]), float(row["pct_no_pass"])],
        "kerb_to_kerb": float(row["kerb_to_kerb_median_m"]),
        "scene": scene,
    }


if __name__ == "__main__":
    main()
