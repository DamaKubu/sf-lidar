"""Export street blocks as levels for the bike game (out/streets/game/).

Per level: <n>.bin = int16 s, d, z in centimetres (street frame: s along the drive, d left of the drive line, z above
the road) followed by uint8 r, g, b; and levels.json with kerbs, parked vehicles and the analysis' free widths.
Points are the same corridor crop as the video (kerb + 4.5 m, below 9 m: facades, no interiors), thinned to a voxel grid.
Run:  python tools/bike_game_export.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import street_corridor as bv  # noqa: E402
from settings import DATA_DIR

ROOT = DATA_DIR
OUT = ROOT / "out" / "streets"
GAME = OUT / "game"
THIN_M = 0.12
MAX_POINTS = 300_000  # random subsample after thinning: about 2.7 MB per level, fine on a phone
# (block id, title, crop along s or None) in order of difficulty: share of the block where a legal pass fits falls
LEVELS = [("b009", "California St · Buchanan–Webster", None),
          ("b006", "Sacramento St · Laguna–Buchanan", None),
          ("b013", "Fillmore St · Sacramento–Clay", None),
          ("b021", "Sacramento St · Octavia–Laguna", None),
          ("b022", "Laguna St · Sacramento–Clay", None),
          ("b001", "Jackson St · Chinatown (one-way)", (60.0, 260.0))]


def colours(part):
    """Reflectivity shading with a quiet tint per kind; the colour scan keeps its own colours."""
    if "rgb" in part:
        rgb = np.clip(part["rgb"] * 1.08, 0, 1)
        return (rgb * 255).astype(np.uint8)
    bright = part["bright"].astype(np.float32)
    lo, hi = np.percentile(bright, [2, 98])
    level = np.clip((bright - lo) / (hi - lo + 1e-6), 0, 1) ** 0.7
    tint = np.array([[0.62, 0.66, 0.72],    # road
                     [0.80, 0.78, 0.74],    # sidewalk
                     [0.86, 0.80, 0.70],    # built / trees
                     [0.55, 0.68, 0.86]])   # parked vehicles
    base = tint[part["kind"]]
    shade = 0.28 + 0.72 * level[:, None]
    height = np.clip(part["z"] / 9.0, 0, 1)[:, None]
    rgb = base * shade * (1.0 - 0.15 * height) + 0.04
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def main():
    GAME.mkdir(parents=True, exist_ok=True)
    blocks = {b["id"]: b for b in json.loads((OUT / "blocks.json").read_text())}
    cars = pd.read_csv(OUT / "parked_vehicles.csv")
    stations = pd.read_csv(OUT / "stations.csv")
    summary = pd.read_csv(OUT / "blocks_summary.csv").set_index("id")
    meta = []
    for number, (block_id, name, crop) in enumerate(LEVELS):
        block = blocks[block_id]
        saved = np.load(OUT / "blocks" / f"{block_id}.npz")
        length = float(saved["station"][-1] + 0.125)
        s0, s1 = crop if crop else (0.0, length)
        part = export_points(block, (s0, s1), cars, stations)
        keep = (part["s"] >= s0) & (part["s"] <= s1)
        part = {k: v[keep] for k, v in part.items()}
        scene = features(part, saved, s0, s1)
        cells = np.floor(np.stack([part["s"], part["d"], part["z"]], axis=1) / THIN_M).astype(np.int64)
        _, first = np.unique(cells, axis=0, return_index=True)
        part = {k: v[first] for k, v in part.items()}
        if len(part["s"]) > MAX_POINTS:
            pick = np.sort(np.random.default_rng(number).choice(len(part["s"]), MAX_POINTS, replace=False))
            part = {k: v[pick] for k, v in part.items()}
        rgb = colours(part)
        cm = np.stack([np.round((part["s"] - s0) * 100), np.round(part["d"] * 100), np.round(part["z"] * 100)]).astype(np.int16)
        write_png(GAME / f"level{number}.png", cm.tobytes() + rgb.T.copy().tobytes())
        rows = (saved["station"] >= s0) & (saved["station"] <= s1)
        mine = stations[(stations["block"] == block_id) & stations["s"].between(s0, s1)]
        one_way = bool(block.get("one_way"))
        parked = cars[(cars["block"] == block_id) & (cars["s_end"] > s0) & (cars["s_start"] < s1)]
        row = summary.loc[block_id]
        meta.append({
            "name": name, "file": f"level{number}.png", "points": int(len(rgb)), "length": round(s1 - s0, 2), "one_way": one_way,
            "colour_scan": "rgb" in part,
            "kerb_step": 0.25, "kerb_left": np.round(saved["left"][rows], 3).tolist(), "kerb_right": np.round(saved["right"][rows], 3).tolist(),
            "cars": [{"side": c["side"], "s0": round(c["s_start"] - s0, 2), "s1": round(c["s_end"] - s0, 2), "inner": round(c["inner_m"], 2),
                      "outer": round(c["outer_m"], 2), "h": round(min(c["height_m"], 2.2), 2)} for _, c in parked.iterrows()],
            "stations": {"s": np.round(mine["s"].to_numpy() - s0, 2).tolist(),
                         "free": np.round((mine["clear_width_m"] if one_way else mine["half_right_m"]).to_numpy(), 2).tolist(),
                         "cls": (mine["category"] if one_way else mine["category_right_dir"]).astype(int).tolist(),
                         "measured": mine["measured"].astype(bool).tolist()},
            "pct": [float(row["pct_legal"]), float(row["pct_door_zone_only"]), float(row["pct_no_pass"])],
            "kerb_to_kerb": float(row["kerb_to_kerb_median_m"]),
            "scene": scene,
        })
        print(f"level {number} {name}: {len(rgb):,} points, {len(parked)} cars, {(s1 - s0):.0f} m; "
              f"{len(scene['buildings'])} building fronts, {len(scene['trees'])} trees, {len(scene['poles'])} poles, {len(scene['boxes'])} boxes", flush=True)
    (GAME / "levels.json").write_text(json.dumps({"thin_m": THIN_M, "credit": "Ouster public sample data", "levels": meta}))


def features(part, saved, s0, s1):
    """Street features for the clean look, measured from the full-resolution corridor points (parked cars excluded):
    building fronts (offset from the kerb and height per ~1 m, grouped into frontages), tree canopies, poles and small
    boxes (hydrants, bins, newspaper boxes) on each sidewalk. Offsets are metres beyond the kerb, s from the level start."""
    from scipy import ndimage
    s, d, z, kind = part["s"] - s0, part["d"], part["z"], part["kind"]
    rows = np.clip(np.floor(part["s"] / 0.25).astype(int), 0, len(saved["left"]) - 1)
    length = s1 - s0
    out = {"buildings": [], "trees": [], "poles": [], "boxes": []}
    for side, sign, kerb in (("right", -1, saved["right"]), ("left", 1, saved["left"])):
        off = sign * d - kerb[rows]                   # metres beyond this side's kerb
        mine = (off > -0.2) & (kind != 3)
        # building fronts: the 10th percentile of ground-floor points more than 1.6 m beyond the kerb, per 1 m of street
        wall = mine & (off > 1.6) & (z > 0.6) & (z < 2.4)
        bins = np.floor(s / 1.0).astype(int)
        nb = int(np.ceil(length)) + 1
        front, top = np.full(nb, np.nan), np.full(nb, np.nan)
        for b in np.unique(bins[wall]):
            pick = wall & (bins == b)
            if pick.sum() < 8:
                continue
            f = np.percentile(off[pick], 10)
            near = mine & (bins == b) & (off > f - 0.2) & (off < f + 1.5)
            front[b], top[b] = f, min(9.0, np.percentile(z[near], 98)) if near.any() else 3.0
        front = ndimage.generic_filter(front, np.nanmedian, size=5, mode="nearest")
        top = ndimage.generic_filter(top, np.nanmedian, size=5, mode="nearest")
        b = 0
        while b < nb:   # frontages: runs of similar offset, at most 9 m long
            if np.isnan(front[b]):
                b += 1
                continue
            e = b + 1
            while e < nb and e - b < 9 and not np.isnan(front[e]) and abs(front[e] - front[b]) < 0.6:
                e += 1
            out["buildings"].append({"side": side, "s0": float(b), "s1": float(min(e, length)), "off": round(float(np.nanmedian(front[b:e])), 2),
                                     "h": round(float(max(3.0, np.nanmax(top[b:e]))), 2)})
            b = e
        # tree canopies: points above 2.7 m within 3 m of the kerb, 0.5 m grid, connected groups
        canopy = mine & (off < 3.2) & (z > 2.7)
        if canopy.any():
            gs, go = np.floor(s[canopy] / 0.5).astype(int), np.floor((off[canopy] + 0.5) / 0.5).astype(int)
            grid = np.zeros((gs.max() + 2, go.max() + 2), int)
            np.add.at(grid, (gs, go), 1)
            labels, n = ndimage.label(grid >= 3)
            for k in range(1, n + 1):
                cells = np.argwhere(labels == k)
                if len(cells) < 5:
                    continue
                cs, co = cells[:, 0].mean() * 0.5 + 0.25, cells[:, 1].mean() * 0.5 - 0.25
                inside = canopy.copy(); inside[canopy] = labels[gs, go] == k
                zz = z[inside]
                out["trees"].append({"side": side, "s": round(float(cs), 2), "off": round(float(max(0.4, co)), 2),
                                     "r": round(float(min(3.5, max(1.0, np.sqrt(len(cells) * 0.25 / np.pi)))), 2),
                                     "lo": round(float(np.percentile(zz, 5)), 2), "hi": round(float(np.percentile(zz, 97)), 2)})
        # poles and small objects on the sidewalk: 0.25 m cells with points 0.7-2.2 m up, short of the building front
        front_at = np.interp(s, np.arange(nb) + 0.5, np.nan_to_num(front, nan=4.0))
        low = mine & (off > 0.1) & (off < front_at - 0.4) & (z > 0.7) & (z < 2.2)
        if low.any():
            gs, go = np.floor(s[low] / 0.25).astype(int), np.floor(off[low] / 0.25).astype(int)
            grid = np.zeros((gs.max() + 2, go.max() + 2), int)
            np.add.at(grid, (gs, go), 1)
            labels, n = ndimage.label(grid >= 4)
            for k in range(1, n + 1):
                cells = np.argwhere(labels == k)
                cs, co = cells[:, 0].mean() * 0.25 + 0.125, cells[:, 1].mean() * 0.25 + 0.125
                tall = mine & (np.abs(s - cs) < 0.3) & (np.abs(off - co) < 0.3)
                h = float(np.percentile(z[tall], 98)) if tall.any() else 1.0
                if len(cells) <= 3:
                    out["poles"].append({"side": side, "s": round(float(cs), 2), "off": round(float(co), 2), "h": round(min(9.0, max(1.2, h)), 2)})
                elif len(cells) <= 16:
                    span_s = (np.ptp(cells[:, 0]) + 1) * 0.25; span_o = (np.ptp(cells[:, 1]) + 1) * 0.25
                    out["boxes"].append({"side": side, "s": round(float(cs), 2), "off": round(float(co), 2), "ls": round(float(span_s), 2),
                                         "lo": round(float(span_o), 2), "h": round(min(2.2, h), 2)})
    return out


def write_png(path, payload, width=1024):
    """Pack bytes losslessly into an RGB PNG (3 bytes per pixel, no gamma chunk) so the page can be served as an image."""
    from PIL import Image
    rows = -(-len(payload) // (3 * width))
    pixels = np.zeros(rows * width * 3, np.uint8)
    pixels[:len(payload)] = np.frombuffer(payload, np.uint8)
    Image.fromarray(pixels.reshape(rows, width, 3), "RGB").save(path, optimize=True)


def export_points(block, window, cars, stations):
    """bikes_video.tour_block without the surfel step (not needed for points): returns s, d, z, bright, kind (+ rgb)."""
    original = bv.surfels
    bv.surfels = lambda xyz: (None, None, None)
    try:
        part = bv.tour_block(block, (window[0] + 25, window[1] - 35), cars, stations)
    finally:
        bv.surfels = original
    names = ["s", "d", "z", "bright", "kind"] + (["rgb"] if "rgb" in part else [])
    return {k: np.asarray(part[k]) for k in names}


if __name__ == "__main__":
    main()
