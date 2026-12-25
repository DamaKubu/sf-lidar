import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from settings import DATA_DIR

RESULT = DATA_DIR / "out" / "crossings" / "drone"
DRONE = DATA_DIR / "out" / "drone_traffic"
LAT0 = 37.76
LON0 = -122.44
EARTH_M = 6371000.0
FINE_M = 0.2
WINDOW_M = 56.0
CENTRE_M = 8.0
PAINT_FACTOR = 1.0
TOPHAT_CELLS = 7
CLOSE_CELLS = 5
MIN_BAND_M = 2.0
MAX_BAND_M = 6.5
MIN_LENGTH_M = 5.0
MAX_LENGTH_M = 30.0
MIN_FILL = 0.45
MAX_CENTRE_M = 22.0
SIDE_GAP_M = 0.8
SAMPLE_M = 0.2
REACH_M = 7.0
SMOOTH_M = 1.0
KERB_FACTOR = 1.45
SUSTAIN_M = 1.0
AGREE_M = 1.5
DESIGN_MPS = 1.07
SLOW_MPS = 0.9
OLDER_MEAN_WOMEN_MPS = 0.8
SF_RULE_MPS = 0.914
CROP_HALF_M = 15.0


def main():
    windows = json.loads((RESULT / "windows.json").read_text())
    fine = np.load(RESULT / "fine.npz")
    bearings = street_bearings(windows)
    rows = []
    for number, window in enumerate(windows):
        refl = np.where(fine["n"][number] > 0, fine["refl"][number], np.nan)
        found = crosswalks(refl)
        for item in found:
            item.update(kerb_to_kerb(refl, item))
            item["street_crossed"] = crossed_street(item, bearings[number])
            item.update({"window": number, "junction": " & ".join(window["streets"]), "cnn": window["cnn"], "lat": window["lat"], "lon": window["lon"]})
            rows.append(item)
        draw(RESULT / f"window_{number:02d}.png", refl, found, window)
    keys = ["window", "junction", "cnn", "lat", "lon", "street_crossed", "paint_length_m", "kerb_to_kerb_m", "kerb_sides_found", "crossing_m", "method", "band_m", "angle_deg", "cx", "cy", "asphalt_refl"]
    for item in rows:
        item["design_walk_s"] = round(item["crossing_m"] / DESIGN_MPS, 1)
        item["slow_walk_s"] = round(item["crossing_m"] / SLOW_MPS, 1)
        item["older_woman_mean_s"] = round(item["crossing_m"] / OLDER_MEAN_WOMEN_MPS, 1)
        item["sf_rule_clearance_s"] = round(item["crossing_m"] / SF_RULE_MPS, 1)
    keys += ["design_walk_s", "slow_walk_s", "older_woman_mean_s", "sf_rule_clearance_s"]
    with open(RESULT / "drone_crossings.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "crosswalks in", len({item["window"] for item in rows}), "junctions")


def crosswalks(refl):
    side = refl.shape[0]
    middle = slice(int((WINDOW_M / 2 - CENTRE_M) / FINE_M), int((WINDOW_M / 2 + CENTRE_M) / FINE_M))
    asphalt = float(np.nanmedian(refl[middle, middle]))
    filled = np.nan_to_num(refl, nan=asphalt)
    tophat = filled - ndimage.grey_opening(filled, size=(TOPHAT_CELLS, TOPHAT_CELLS))
    paint = tophat > PAINT_FACTOR * asphalt
    closed = ndimage.binary_closing(paint, structure=np.ones((CLOSE_CELLS, CLOSE_CELLS)))
    labels, count = ndimage.label(closed)
    found = []
    for index in range(1, count + 1):
        cells = np.argwhere(labels == index)
        if len(cells) * FINE_M * FINE_M < MIN_BAND_M * MIN_LENGTH_M * MIN_FILL:
            continue
        xy = (cells[:, ::-1] + 0.5) * FINE_M
        centre = xy.mean(axis=0)
        if np.linalg.norm(centre - WINDOW_M / 2) > MAX_CENTRE_M:
            continue
        _, _, axes = np.linalg.svd(xy - centre, full_matrices=False)
        major = axes[0]
        minor = np.array([-major[1], major[0]])
        along = (xy - centre) @ major
        across = (xy - centre) @ minor
        length = along.max() - along.min() + FINE_M
        band = across.max() - across.min() + FINE_M
        fill = len(cells) * FINE_M * FINE_M / (length * band)
        if not (MIN_BAND_M <= band <= MAX_BAND_M and MIN_LENGTH_M <= length <= MAX_LENGTH_M and fill >= MIN_FILL):
            continue
        found.append({
            "cx": round(float(centre[0]), 2), "cy": round(float(centre[1]), 2),
            "ux": float(major[0]), "uy": float(major[1]),
            "paint_low": float(along.min() - FINE_M / 2), "paint_high": float(along.max() + FINE_M / 2),
            "across_low": float(across.min()), "across_high": float(across.max()),
            "paint_length_m": round(float(length), 2), "band_m": round(float(band), 2),
            "angle_deg": round(float(np.degrees(np.arctan2(major[1], major[0]))) % 180, 1),
            "asphalt_refl": round(asphalt, 1),
        })
    return found


def kerb_to_kerb(refl, item):
    centre = np.array([item["cx"], item["cy"]])
    major = np.array([item["ux"], item["uy"]])
    minor = np.array([-major[1], major[0]])
    steps = np.arange(item["paint_low"] - REACH_M, item["paint_high"] + REACH_M, SAMPLE_M)
    lengths = []
    for offset in (item["across_low"] - SIDE_GAP_M, item["across_high"] + SIDE_GAP_M):
        points = centre + offset * minor + steps[:, None] * major
        values = sample(refl, points)
        values = ndimage.median_filter(np.nan_to_num(values, nan=-1.0), size=int(SMOOTH_M / SAMPLE_M))
        inside = (steps > item["paint_low"]) & (steps < item["paint_high"]) & (values > 0)
        if inside.sum() < 10:
            continue
        level = np.median(values[inside])
        high = kerb_edge(steps, values, level, item["paint_high"], 1)
        low = kerb_edge(steps, values, level, item["paint_low"], -1)
        if np.isfinite(high) and np.isfinite(low):
            lengths.append(high - low)
    result = {"kerb_sides_found": len(lengths)}
    if lengths and (len(lengths) == 1 or abs(lengths[0] - lengths[1]) <= AGREE_M):
        kerb = float(np.mean(lengths))
        result["kerb_to_kerb_m"] = round(kerb, 2)
        result["crossing_m"] = round(max(kerb, item["paint_length_m"]), 2)
        result["method"] = "kerb line in reflectivity (asphalt to concrete), drone"
    else:
        result["kerb_to_kerb_m"] = None
        result["crossing_m"] = item["paint_length_m"]
        result["method"] = "crosswalk paint length in reflectivity (lower bound), drone"
    return result


def kerb_edge(steps, values, level, end, sign):
    order = np.flatnonzero((sign * (steps - end) >= -SAMPLE_M) & (sign * (steps - end) <= REACH_M))
    if sign < 0:
        order = order[::-1]
    need = int(SUSTAIN_M / SAMPLE_M)
    for position in range(len(order) - need + 1):
        window = values[order[position:position + need]]
        if np.all(window > KERB_FACTOR * level):
            return float(steps[order[position]])
        if np.all(window < 0):
            return float("nan")
    return float("nan")


def sample(image, points):
    col = np.floor(points[:, 0] / FINE_M).astype(int)
    row = np.floor(points[:, 1] / FINE_M).astype(int)
    inside = (col >= 0) & (row >= 0) & (col < image.shape[1]) & (row < image.shape[0])
    values = np.full(len(points), np.nan)
    values[inside] = image[row[inside], col[inside]]
    return values


def street_bearings(windows):
    georef = json.loads((DRONE / "georef_v2.json").read_text())
    rotation = np.array(georef["R"])
    translation = np.array(georef["t"])
    data = json.loads((DRONE / "ref" / "sf_streets_centrelines.geojson").read_text())
    by_node = {}
    for feature in data["features"]:
        geometry = feature["geometry"]
        if geometry is None or geometry["type"] != "LineString":
            continue
        local = (to_metres(np.array(geometry["coordinates"])) - translation) @ rotation
        direction = local[-1] - local[0]
        angle = float(np.degrees(np.arctan2(direction[1], direction[0]))) % 180
        for key in (feature["properties"].get("f_node_cnn"), feature["properties"].get("t_node_cnn")):
            by_node.setdefault(key, []).append((feature["properties"]["streetname"], angle))
    return [by_node.get(window["cnn"], []) for window in windows]


def crossed_street(item, bearings):
    best = None
    for name, angle in bearings:
        difference = abs(((item["angle_deg"] - angle) + 90) % 180 - 90)
        score = abs(difference - 90)
        if best is None or score < best[0]:
            best = (score, name)
    if best is None or best[0] > 25:
        return "unclear"
    return best[1]


def draw(target, refl, found, window):
    figure, axis = plt.subplots(figsize=(6, 6), dpi=80)
    scale = np.nanpercentile(refl, 99)
    axis.imshow(refl, origin="lower", cmap="gray", vmin=0, vmax=scale, extent=[0, WINDOW_M, 0, WINDOW_M])
    for item in found:
        centre = np.array([item["cx"], item["cy"]])
        major = np.array([item["ux"], item["uy"]])
        ends = [centre + item["paint_low"] * major, centre + item["paint_high"] * major]
        axis.plot([ends[0][0], ends[1][0]], [ends[0][1], ends[1][1]], color="#ffd23f", lw=2)
        axis.text(centre[0], centre[1], f"{item['crossing_m']:.1f}", color="#ffd23f", fontsize=9, weight="bold")
    axis.set_title(" & ".join(window["streets"]), fontsize=9)
    axis.set_xlim(WINDOW_M / 2 - CROP_HALF_M - 5, WINDOW_M / 2 + CROP_HALF_M + 5)
    axis.set_ylim(WINDOW_M / 2 - CROP_HALF_M - 5, WINDOW_M / 2 + CROP_HALF_M + 5)
    figure.tight_layout()
    figure.savefig(target)
    plt.close(figure)


def to_metres(lonlat):
    x = np.radians(lonlat[:, 0] - LON0) * EARTH_M * np.cos(np.radians(LAT0))
    y = np.radians(lonlat[:, 1] - LAT0) * EARTH_M
    return np.stack([x, y], axis=1)


if __name__ == "__main__":
    main()
