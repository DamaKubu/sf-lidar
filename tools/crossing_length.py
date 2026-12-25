import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

from scipy import ndimage

import sidewalk_squeeze
from legal_pass import road_level
from sidewalk_squeeze import CELL, Grid, Trajectory
from settings import DATA_DIR

ROOT = DATA_DIR
OUT_DIR = ROOT / "out"
RESULT_DIR = OUT_DIR / "crossings"
RECORDINGS = {
    "chinatown": "Jackson St, Chinatown",
    "brake_lights": "Gough St",
    "embarcadero": "The Embarcadero",
    "traffic_cops": "Traffic-cop intersection (location unknown)",
}
KERB_RISE_M = 0.08
EDGE_RISE_M = 0.03
SUSTAIN_CELLS = 2
HALF_WIDTH_M = 22.0
END_MARGIN_M = 25.0
GROUND_BAND_M = 0.25
BACKGROUND_CELLS = 17
PAINT_CONTRAST = 0.12
CLOSE_CELLS = 5
MIN_CROSSWALK_M = 5.0
MIN_BAND_M = 1.5
MAX_BAND_M = 6.0
MIN_AREA_M2 = 6.0
PAIR_OVERLAP = 0.6
PAINT_INSIDE_M = 2.0
PAINT_OUTSIDE_M = 3.0
SITE_GAP_M = 30.0
SITE_PAD_M = 6.0
IMAGE_MARGIN_M = 10.0
PIXELS_PER_CELL = 3
DESIGN_MPS = 1.07
SLOW_MPS = 0.9
SF_CLEARANCE_MPS = 0.914
LINE_COLOUR = "#ffd23f"


def main():
    parser = argparse.ArgumentParser(description="Kerb-to-kerb crossing distances along painted crosswalks in a SLAM map.")
    parser.add_argument("--name", default="chinatown")
    args = parser.parse_args()
    target = RESULT_DIR / args.name
    target.mkdir(parents=True, exist_ok=True)
    sidewalk_squeeze.MAX_OFFSET = HALF_WIDTH_M

    poses = np.load(OUT_DIR / args.name / "poses.npy")
    path = Trajectory(poses)
    cloud = o3d.io.read_point_cloud(str(OUT_DIR / args.name / "map.ply"))
    xyz = np.asarray(cloud.points)
    rgb = np.asarray(cloud.colors)
    del cloud
    s, d, h = path.local(xyz)
    s = s + END_MARGIN_M
    length = path.length + 2 * END_MARGIN_M
    keep = (np.abs(d) < HALF_WIDTH_M) & (s >= 0) & (s <= length) & (h > -4.0) & (h < 3.0)
    s, d, h, colour = s[keep], d[keep], h[keep], rgb[keep]
    del xyz, rgb

    grid = Grid(length)
    ground = grid.lowest(s, d, h)
    road = road_level(grid, ground)
    row, col = grid.index(s, d)
    above = h - road[row]
    rise = ground - road[:, None]
    image, contrast, seen = ground_image(grid, row, col, above, colour)
    painted = seen & (contrast > PAINT_CONTRAST)
    np.savez_compressed(target / "grid.npz", image=image.astype(np.float16), rise=rise.astype(np.float16), painted=painted, station=grid.station, offset=grid.offset)
    found = crosswalk_components(grid, painted)
    rows = []
    for number, component in enumerate(found):
        item = measure(grid, rise, component)
        item.update({"recording": args.name, "street": RECORDINGS[args.name], "id": number})
        add_times(item)
        rows.append(item)
    for number, (low, high) in enumerate(cluster_sites(rows)):
        members = [item for item in rows if low <= item["s_centre"] <= high]
        for item in members:
            item["site"] = number
        draw_site(target / f"site_{number}.png", grid, image, painted, members, low, high, RECORDINGS[args.name])
    (target / "crossings.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))


def ground_image(grid, row, col, above, colour):
    near = np.abs(above) < GROUND_BAND_M
    total = np.zeros((grid.rows, grid.cols))
    summed = np.zeros((grid.rows, grid.cols, 3))
    np.add.at(total, (row[near], col[near]), 1)
    for channel in range(3):
        np.add.at(summed[:, :, channel], (row[near], col[near]), colour[near, channel])
    image = summed / np.maximum(total, 1)[:, :, None]
    seen = total > 0
    value = image.max(axis=2)
    filled = np.where(seen, value, np.nan)
    background = ndimage.generic_filter(np.nan_to_num(filled, nan=np.nanmedian(filled)), np.median, size=BACKGROUND_CELLS, mode="nearest")
    return image, value - background, seen


def crosswalk_components(grid, painted):
    closed = ndimage.binary_closing(painted, structure=np.ones((CLOSE_CELLS, CLOSE_CELLS)))
    labels, count = ndimage.label(closed)
    found = []
    thin = []
    for index, box in enumerate(ndimage.find_objects(labels)):
        cells = labels[box] == index + 1
        along = (box[0].stop - box[0].start) * CELL
        across = (box[1].stop - box[1].start) * CELL
        entry = {"s_low": box[0].start * CELL, "s_high": box[0].stop * CELL, "d_low": float(grid.offset[box[1].start] - CELL / 2), "d_high": float(grid.offset[box[1].stop - 1] + CELL / 2), "area": float(cells.sum() * CELL * CELL)}
        major = max(along, across)
        minor = min(along, across)
        entry["axis"] = "across" if across >= along else "along"
        if major >= MIN_CROSSWALK_M and MIN_BAND_M <= minor <= MAX_BAND_M and entry["area"] >= MIN_AREA_M2:
            entry["style"] = "bars"
            found.append(entry)
        elif major >= MIN_CROSSWALK_M and minor < MIN_BAND_M:
            thin.append(entry)
    for first in range(len(thin)):
        for second in range(first + 1, len(thin)):
            pair = line_pair(thin[first], thin[second])
            if pair is not None:
                found.append(pair)
    return found


def line_pair(one, two):
    if one["axis"] != two["axis"]:
        return None
    if one["axis"] == "across":
        gap = abs(0.5 * (one["s_low"] + one["s_high"]) - 0.5 * (two["s_low"] + two["s_high"]))
        overlap = min(one["d_high"], two["d_high"]) - max(one["d_low"], two["d_low"])
        extent = min(one["d_high"] - one["d_low"], two["d_high"] - two["d_low"])
    else:
        gap = abs(0.5 * (one["d_low"] + one["d_high"]) - 0.5 * (two["d_low"] + two["d_high"]))
        overlap = min(one["s_high"], two["s_high"]) - max(one["s_low"], two["s_low"])
        extent = min(one["s_high"] - one["s_low"], two["s_high"] - two["s_low"])
    if not (MIN_BAND_M <= gap <= MAX_BAND_M) or overlap < PAIR_OVERLAP * extent:
        return None
    return {"s_low": min(one["s_low"], two["s_low"]), "s_high": max(one["s_high"], two["s_high"]), "d_low": min(one["d_low"], two["d_low"]), "d_high": max(one["d_high"], two["d_high"]), "area": one["area"] + two["area"], "axis": one["axis"], "style": "two lines"}


def measure(grid, rise, component):
    if component["axis"] == "across":
        rows = (grid.station >= component["s_low"]) & (grid.station <= component["s_high"])
        profile = nan_median_rows(rise[rows])
        coordinate = grid.offset
        low, high = component["d_low"], component["d_high"]
    else:
        columns = (grid.offset >= component["d_low"]) & (grid.offset <= component["d_high"])
        profile = nan_median_rows(rise[:, columns].T)
        coordinate = grid.station
        low, high = component["s_low"], component["s_high"]
    centre = 0.5 * (low + high)
    upper = kerb_edge(profile, coordinate, centre, high, 1)
    lower = kerb_edge(profile, coordinate, centre, low, -1)
    paint = high - low
    kerb = upper - lower if np.isfinite(upper) and np.isfinite(lower) else float("nan")
    use_kerb = np.isfinite(kerb)
    item = {
        "axis": component["axis"],
        "style": component["style"],
        "s_centre": round(0.5 * (component["s_low"] + component["s_high"]), 2),
        "d_centre": round(0.5 * (component["d_low"] + component["d_high"]), 2),
        "paint_from": round(low, 2),
        "paint_to": round(high, 2),
        "paint_length_m": round(paint, 2),
        "kerb_from": round(lower, 2) if np.isfinite(lower) else None,
        "kerb_to": round(upper, 2) if np.isfinite(upper) else None,
        "kerb_to_kerb_m": round(kerb, 2) if use_kerb else None,
        "kerb_found_ends": int(np.isfinite(upper)) + int(np.isfinite(lower)),
    }
    item["crossing_m"] = item["kerb_to_kerb_m"] if use_kerb else item["paint_length_m"]
    item["method"] = "kerb height at both ends" if use_kerb else "paint length (kerb not found at both ends)"
    return item


def nan_median_rows(block):
    result = np.full(block.shape[1], np.nan)
    for index in range(block.shape[1]):
        values = block[:, index]
        if np.isfinite(values).any():
            result[index] = np.nanmedian(values)
    return result


def kerb_edge(profile, coordinate, centre, paint_end, sign):
    start = paint_end - sign * PAINT_INSIDE_M
    stop = paint_end + sign * PAINT_OUTSIDE_M
    if sign > 0:
        order = np.flatnonzero((coordinate >= max(start, centre)) & (coordinate <= stop))
    else:
        order = np.flatnonzero((coordinate <= min(start, centre)) & (coordinate >= stop))[::-1]
    for position in range(len(order) - SUSTAIN_CELLS + 1):
        window = profile[order[position:position + SUSTAIN_CELLS]]
        if not np.all(np.isfinite(window) & (window > KERB_RISE_M)):
            continue
        first = position
        while first > 0:
            value = profile[order[first - 1]]
            if not np.isfinite(value) or value <= EDGE_RISE_M:
                break
            first -= 1
        return float(coordinate[order[first]] - sign * CELL / 2)
    return float("nan")


def cluster_sites(rows):
    centres = sorted(item["s_centre"] for item in rows)
    sites = []
    for value in centres:
        if sites and value - sites[-1][1] < SITE_GAP_M:
            sites[-1][1] = value
        else:
            sites.append([value, value])
    return [(low - SITE_PAD_M, high + SITE_PAD_M) for low, high in sites]


def add_times(item):
    length = item["crossing_m"]
    item["design_walk_s"] = round(length / DESIGN_MPS, 1)
    item["slow_walk_s"] = round(length / SLOW_MPS, 1)
    item["sf_clearance_rule_s"] = round(length / SF_CLEARANCE_MPS, 1)


def draw_site(target, grid, image, painted, members, low, high, label):
    first = max(int((low - IMAGE_MARGIN_M) / CELL), 0)
    last = min(int((high + IMAGE_MARGIN_M) / CELL), grid.rows)
    crop = np.clip(image[first:last] * 1.4, 0, 1)
    figure = plt.figure(figsize=(crop.shape[0] * PIXELS_PER_CELL / 100, crop.shape[1] * PIXELS_PER_CELL / 100), dpi=100)
    axis = figure.add_axes([0, 0, 1, 1])
    extent = [grid.station[first] - CELL / 2, grid.station[last - 1] + CELL / 2, -HALF_WIDTH_M, HALF_WIDTH_M]
    axis.imshow(np.transpose(crop, (1, 0, 2))[::-1], extent=extent, interpolation="nearest")
    for item in members:
        start = item["kerb_from"] if item["kerb_to_kerb_m"] is not None else item["paint_from"]
        end = item["kerb_to"] if item["kerb_to_kerb_m"] is not None else item["paint_to"]
        if item["axis"] == "across":
            xs, ys = [item["s_centre"], item["s_centre"]], [start, end]
            text_xy = (item["s_centre"] + 0.5, item["d_centre"])
        else:
            xs, ys = [start, end], [item["d_centre"], item["d_centre"]]
            text_xy = (0.5 * (start + end) - 1.5, item["d_centre"] + 0.8)
        axis.plot(xs, ys, color=LINE_COLOUR, lw=2)
        axis.plot(xs, ys, "o", color=LINE_COLOUR, ms=4)
        axis.text(text_xy[0], text_xy[1], f"#{item['id']} {item['crossing_m']:.1f} m", color=LINE_COLOUR, fontsize=9, weight="bold")
    axis.text(grid.station[first] + 0.5, HALF_WIDTH_M - 1.5, label, color="white", fontsize=9)
    axis.set_xlim(extent[0], extent[1])
    axis.set_ylim(-HALF_WIDTH_M, HALF_WIDTH_M)
    axis.axis("off")
    figure.savefig(target, facecolor="black")
    plt.close(figure)


if __name__ == "__main__":
    main()
