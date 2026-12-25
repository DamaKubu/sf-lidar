import csv
import json
import sys

import numpy as np

CELL = 0.25
PAINT_FRACTION = 0.15
PAINT_GAP_M = 1.5
INNER_BAND = 0.6
BAND_FRACTION = 0.08
KERB_RISE_M = 0.08
EDGE_RISE_M = 0.03
SUSTAIN = 2
SEARCH_IN_M = 1.0
SEARCH_OUT_M = 4.0
BASE_FROM_M = 1.5
BASE_TO_M = 0.5
GUTTER_RISE_M = 0.06
RISE_CELLS = 10
STEP_CELLS = 2
STEP_MAX_RUN_M = 0.5
DESIGN_MPS = 1.07
SLOW_MPS = 0.9
SF_RULE_MPS = 0.914

SITES = [
    ("chinatown", "Jackson St", "A", "Stockton St", [
        ("across Jackson, west leg", "across", (56, 62), (-7, 7), ""),
        ("across Jackson, east leg", "across", (75, 81), (-7, 7), ""),
        ("across Stockton, north leg", "along", (58, 80), (3.5, 9), ""),
        ("across Stockton, south leg", "along", (58, 80), (-9, -3.5), ""),
    ]),
    ("chinatown", "Jackson St", "B", "Grant Ave", [
        ("across Jackson, west leg", "across", (203, 209), (-7, 7), ""),
        ("across Jackson, east leg", "across", (213, 219), (-7, 7), ""),
        ("across Grant, north leg", "along", (203, 220), (6.2, 8.2), "line set by hand at the sidewalk line; faint two-line paint"),
        ("across Grant, south leg", "along", (203, 220), (-8.2, -6.2), "line set by hand at the sidewalk line; faint two-line paint"),
    ]),
    ("brake_lights", "Gough St", "A", "unidentified", [
        ("across Gough, first leg", "across", (46, 53), (-8, 9), ""),
        ("across Gough, second leg", "across", (63, 70), (-8, 9), ""),
        ("across cross street, left leg", "along", (49, 69), (6, 13), ""),
        ("across cross street, right leg", "along", (49, 69), (-13, -6), ""),
    ]),
    ("brake_lights", "Gough St", "B", "unidentified", [
        ("across Gough, first leg", "across", (151, 158), (-9, 9), ""),
        ("across Gough, second leg", "across", (166, 173), (-9, 9), ""),
        ("across cross street, left leg", "along", (153, 170), (6.5, 12.5), ""),
        ("across cross street, right leg", "along", (153, 170), (-12, -6), ""),
    ]),
    ("brake_lights", "Gough St", "C", "unidentified", [
        ("across Gough, first leg", "across", (258, 263), (-8, 8), ""),
        ("across cross street, left leg", "along", (261, 274), (6.5, 12.5), ""),
        ("across cross street, right leg", "along", (260, 272), (-12, -6), ""),
    ]),
    ("embarcadero", "The Embarcadero", "A", "unidentified", [
        ("across one carriageway to the median", "across", (15, 23), (-11, 3.5), "one carriageway only; full street is wider"),
    ]),
    ("embarcadero", "The Embarcadero", "B", "unidentified", [
        ("across one carriageway to the median", "across", (187, 197), (-11, 4), "one carriageway only; path turning, frame bent"),
    ]),
    ("traffic_cops", "Traffic-cop intersection", "A", "unidentified", [
        ("across main street", "across", (54, 62), (-9, 9), "location unknown"),
        ("across cross street, right leg", "along", (60, 79), (-10, -7), "location unknown; map edge"),
        ("across cross street, left leg", "along", (62, 78), (9, 19), "location unknown"),
    ]),
]


def main():
    work = sys.argv[1]
    rows = []
    grids = {}
    for recording, street, site, cross, lines in SITES:
        if recording not in grids:
            grids[recording] = np.load(f"{work}/{recording}/grid.npz")
        grid = grids[recording]
        for label, axis, s_range, d_range, note in lines:
            item = measure(grid, axis, s_range, d_range)
            item.update({"recording": recording, "street": street, "site": site, "cross_street": cross, "crossing": label, "note": note})
            rows.append(item)
    json.dump(rows, open(f"{work}/lines.json", "w"), indent=1)
    keys = ["recording", "street", "site", "cross_street", "crossing", "axis", "paint_length_m", "kerb_to_kerb_m", "crossing_m", "method", "end_a", "end_b", "line_at", "from", "to", "design_walk_s", "slow_walk_s", "sf_rule_clearance_s", "note"]
    with open(f"{work}/lines.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    for item in rows:
        print(item["recording"], item["site"], item["crossing"], item["paint_length_m"], item["kerb_to_kerb_m"], item["method"], item["end_a"], item["end_b"])


def measure(grid, axis, s_range, d_range):
    station = grid["station"]
    offset = grid["offset"]
    rows = (station >= s_range[0]) & (station <= s_range[1])
    cols = (offset >= d_range[0]) & (offset <= d_range[1])
    painted = grid["painted"][rows][:, cols].astype(float)
    rise = grid["rise"].astype(float)
    if axis == "across":
        fraction = painted.mean(axis=0)
        coordinate = offset[cols]
        band = paint_band(station[rows], painted.mean(axis=1))
        centre_band = inner(band)
        profile = np.nanmedian(rise[(station >= centre_band[0]) & (station <= centre_band[1])][:, cols], axis=0)
        full_coordinate = offset
        full_profile = np.nanmedian(rise[(station >= centre_band[0]) & (station <= centre_band[1])], axis=0)
    else:
        fraction = painted.mean(axis=1)
        coordinate = station[rows]
        band = paint_band(offset[cols], painted.mean(axis=0))
        centre_band = inner(band)
        full_coordinate = station
        full_profile = np.nanmedian(rise[:, (offset >= centre_band[0]) & (offset <= centre_band[1])], axis=1)
    low, high = paint_run(coordinate, fraction)
    item = {"axis": axis, "line_at": round(float(np.mean(centre_band)), 2), "paint_from": low, "paint_to": high}
    item["paint_length_m"] = round(high - low, 2) if np.isfinite(low) else None
    search_in = SEARCH_IN_M
    if not np.isfinite(low):
        low, high = float(coordinate[0]) + 1.0, float(coordinate[-1]) - 1.0
        search_in = 0.5 * (high - low)
    residual = detrend(full_coordinate, full_profile, low, high)
    end_low, kind_low = kerb_end(full_coordinate, residual, low, -1, search_in)
    end_high, kind_high = kerb_end(full_coordinate, residual, high, 1, search_in)
    item["end_a"] = kind_low
    item["end_b"] = kind_high
    if np.isfinite(end_low) and np.isfinite(end_high):
        item["kerb_to_kerb_m"] = round(end_high - end_low, 2)
        item["crossing_m"] = item["kerb_to_kerb_m"]
        item["method"] = "kerb height, both ends"
        item["from"], item["to"] = round(end_low, 2), round(end_high, 2)
    else:
        item["kerb_to_kerb_m"] = None
        item["crossing_m"] = item["paint_length_m"]
        item["method"] = "paint length only"
        item["from"], item["to"] = item["paint_from"], item["paint_to"]
        if np.isfinite(end_low) or np.isfinite(end_high):
            item["method"] = "paint length (kerb found at one end only)"
    if item["crossing_m"] is not None:
        item["design_walk_s"] = round(item["crossing_m"] / DESIGN_MPS, 1)
        item["slow_walk_s"] = round(item["crossing_m"] / SLOW_MPS, 1)
        item["sf_rule_clearance_s"] = round(item["crossing_m"] / SF_RULE_MPS, 1)
    return item


def paint_band(values, fraction):
    hits = values[fraction > BAND_FRACTION]
    if len(hits) < 4:
        return values
    return hits


def inner(values):
    middle = 0.5 * (values[0] + values[-1])
    half = 0.5 * (values[-1] - values[0]) * INNER_BAND
    return (middle - half, middle + half)


def paint_run(coordinate, fraction):
    hits = coordinate[fraction > PAINT_FRACTION]
    if len(hits) < 4:
        return float("nan"), float("nan")
    runs = [[hits[0], hits[0]]]
    for value in hits[1:]:
        if value - runs[-1][1] <= PAINT_GAP_M:
            runs[-1][1] = value
        else:
            runs.append([value, value])
    best = max(runs, key=lambda run: run[1] - run[0])
    return float(best[0] - CELL / 2), float(best[1] + CELL / 2)


def detrend(coordinate, profile, low, high):
    road = (coordinate > low + 0.5) & (coordinate < high - 0.5) & np.isfinite(profile)
    if road.sum() < 6:
        return profile - np.nanmedian(profile)
    slope, intercept = np.polyfit(coordinate[road], profile[road], 1)
    keep = road & (np.abs(profile - (slope * coordinate + intercept)) < 0.05)
    if keep.sum() >= 6:
        slope, intercept = np.polyfit(coordinate[keep], profile[keep], 1)
    return profile - (slope * coordinate + intercept)


def kerb_end(coordinate, residual, end, sign, search_in):
    order = np.flatnonzero((sign * (coordinate - end) >= -search_in) & (sign * (coordinate - end) <= SEARCH_OUT_M))
    if sign < 0:
        order = order[::-1]
    values = residual[order]
    for position in range(len(order)):
        if not np.isfinite(values[position]):
            continue
        ahead = values[position + 1:position + 1 + RISE_CELLS]
        behind = values[max(position - 1, 0):position + 1]
        if not np.isfinite(ahead).any() or np.nanmin(behind) < values[position] - 1e-9:
            continue
        risen = np.flatnonzero(np.nan_to_num(ahead, nan=-9.0) - values[position] >= GUTTER_RISE_M)
        if len(risen) == 0:
            continue
        before = ahead[:risen[0]]
        if np.isfinite(before).any() and np.nanmin(before) < values[position] - 0.01:
            continue
        near = values[position + 1:position + 1 + STEP_CELLS]
        kind = "step" if np.isfinite(near).any() and np.nanmax(near) - values[position] >= KERB_RISE_M else "gradual"
        return float(coordinate[order[position]]), kind
    return float("nan"), "not found"


if __name__ == "__main__":
    main()
