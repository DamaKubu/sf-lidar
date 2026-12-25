import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from crossing_drone_measure import DRONE, FINE_M, RESULT, WINDOW_M, sample, street_bearings

CENTRE_M = 8.0
TOPHAT_CELLS = 7
PAINT_FACTOR = 1.0
SMOOTH_CELLS = 5
CONCRETE_FACTOR = 1.45
GAP_M = 2.5
MIDBLOCK_M = 19.0
CROSSWALK_OUT_M = 2.0
SEARCH_M = 6.0
REACH_M = 16.0
STEP_M = 0.1
MIN_WIDTH_M = 5.0
MAX_WIDTH_M = 26.0
MIN_SEEN = 0.6
DESIGN_MPS = 1.07
SLOW_MPS = 0.9
OLDER_MEAN_WOMEN_MPS = 0.8
SF_RULE_MPS = 0.914
CROP_HALF_M = 17.0


def main():
    windows = json.loads((RESULT / "windows.json").read_text())
    fine = np.load(RESULT / "fine.npz")
    bearings = street_bearings(windows)
    rows = []
    for number, window in enumerate(windows):
        refl = np.where(fine["n"][number] > 0, fine["refl"][number], np.nan)
        road, asphalt = road_mask(refl)
        streets = main_streets(bearings[number])
        if len(streets) != 2:
            continue
        centre = np.array([WINDOW_M / 2, WINDOW_M / 2])
        widths = {}
        for name, angle in streets:
            widths[name] = mean_width(road, centre, angle)
        legs = []
        for (name, angle), (other, other_angle) in (tuple(streets), tuple(streets[::-1])):
            if not np.isfinite(widths[other]):
                continue
            direction = unit(angle)
            for sign in (1, -1):
                distance = widths[other] / 2 + CROSSWALK_OUT_M
                point = centre + sign * distance * direction
                length, ends, seen = run_across(road, point, angle)
                legs.append({"street_crossed": name, "leg": "+" if sign > 0 else "-", "point": point, "ends": ends, "length": length, "seen": seen})
        for leg in legs:
            if not np.isfinite(leg["length"]):
                continue
            item = {
                "window": number, "junction": " & ".join(window["streets"]), "cnn": window["cnn"], "lat": window["lat"], "lon": window["lon"],
                "street_crossed": leg["street_crossed"], "leg": leg["leg"], "crossing_m": round(leg["length"], 2),
                "street_width_midblock_m": round(widths[leg["street_crossed"]], 2) if np.isfinite(widths[leg["street_crossed"]]) else None,
                "seen_share": round(leg["seen"], 2), "asphalt_refl": round(asphalt, 1),
                "method": "kerb line in drone reflectivity (asphalt to concrete), along the crosswalk line",
            }
            item["design_walk_s"] = round(item["crossing_m"] / DESIGN_MPS, 1)
            item["slow_walk_s"] = round(item["crossing_m"] / SLOW_MPS, 1)
            item["older_woman_mean_s"] = round(item["crossing_m"] / OLDER_MEAN_WOMEN_MPS, 1)
            item["sf_rule_clearance_s"] = round(item["crossing_m"] / SF_RULE_MPS, 1)
            rows.append(item)
        draw(RESULT / f"kerb_{number:02d}.png", refl, legs, window)
    with open(RESULT / "drone_kerb_crossings.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "legs in", len({item["window"] for item in rows}), "junctions")


def road_mask(refl):
    middle = slice(int((WINDOW_M / 2 - CENTRE_M) / FINE_M), int((WINDOW_M / 2 + CENTRE_M) / FINE_M))
    asphalt = float(np.nanmedian(refl[middle, middle]))
    filled = np.nan_to_num(refl, nan=asphalt)
    tophat = filled - ndimage.grey_opening(filled, size=(TOPHAT_CELLS, TOPHAT_CELLS))
    cleaned = np.where(tophat > PAINT_FACTOR * asphalt, asphalt, refl)
    smooth = ndimage.generic_filter(np.nan_to_num(cleaned, nan=-1.0), lambda values: np.median(values[values >= 0]) if (values >= 0).any() else -1.0, size=SMOOTH_CELLS)
    road = np.full(refl.shape, np.nan)
    known = smooth >= 0
    road[known] = (smooth[known] < CONCRETE_FACTOR * asphalt).astype(float)
    return road, asphalt


def main_streets(bearings):
    streets = []
    for name, angle in bearings:
        if name not in [item[0] for item in streets]:
            streets.append((name, angle))
    return streets[:2] if len(streets) >= 2 else streets


def unit(angle):
    return np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])


def mean_width(road, centre, angle):
    direction = unit(angle)
    values = []
    for sign in (1, -1):
        point = centre + sign * MIDBLOCK_M * direction
        length, _, seen = run_across(road, point, angle)
        if np.isfinite(length):
            values.append(length)
    return float(np.mean(values)) if values else float("nan")


def run_across(road, point, angle):
    normal = unit(angle + 90)
    steps = np.arange(-REACH_M, REACH_M + STEP_M, STEP_M)
    values = sample(road, point + steps[:, None] * normal)
    start = None
    best = None
    for index in np.flatnonzero(np.abs(steps) <= SEARCH_M):
        if values[index] == 1:
            start = index
            break
    if start is None:
        return float("nan"), None, 0.0
    low = edge(values, steps, start, -1)
    high = edge(values, steps, start, 1)
    if low is None or high is None:
        return float("nan"), None, 0.0
    length = steps[high] - steps[low]
    span = values[low:high + 1]
    seen = float(np.isfinite(span).mean())
    if not (MIN_WIDTH_M <= length <= MAX_WIDTH_M) or seen < MIN_SEEN:
        return float("nan"), None, seen
    best = (point + steps[low] * normal, point + steps[high] * normal)
    return float(length), best, seen


def edge(values, steps, start, sign):
    index = start
    last_road = start
    while 0 <= index < len(values):
        value = values[index]
        if value == 1:
            last_road = index
        elif value == 0:
            return last_road
        if abs(steps[index] - steps[last_road]) > GAP_M:
            return None
        index += sign
    return None


def draw(target, refl, legs, window):
    figure, axis = plt.subplots(figsize=(6, 6), dpi=80)
    axis.imshow(refl, origin="lower", cmap="gray", vmin=0, vmax=np.nanpercentile(refl, 99), extent=[0, WINDOW_M, 0, WINDOW_M])
    for leg in legs:
        if leg["ends"] is None:
            continue
        a, b = leg["ends"]
        axis.plot([a[0], b[0]], [a[1], b[1]], color="#ffd23f", lw=2)
        axis.text(0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), f"{leg['length']:.1f}", color="#ff5a5a", fontsize=10, weight="bold")
    axis.set_title(" & ".join(window["streets"]), fontsize=9)
    axis.set_xlim(WINDOW_M / 2 - CROP_HALF_M, WINDOW_M / 2 + CROP_HALF_M)
    axis.set_ylim(WINDOW_M / 2 - CROP_HALF_M, WINDOW_M / 2 + CROP_HALF_M)
    figure.tight_layout()
    figure.savefig(target)
    plt.close(figure)


if __name__ == "__main__":
    main()
