import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import pandas as pd
from matplotlib.patches import Rectangle
from scipy.spatial import cKDTree

import legal_pass
from legal_pass import (
    BIKE_M, CAR_WIDTH_M, DOOR_M, PASSING_M, erase_moving, find_crosswalks, moving_tracks, outside_zones,
    painted_zones, parked_vehicles, road_level, robust_curb, split_rows, vehicle_cells,
)
from scipy import ndimage
from sidewalk_squeeze import CELL, MAX_OFFSET, STEP, Grid, Trajectory, find_sidewalk, intersection_zones
from street_rideability import legal_classes
from settings import DATA_DIR

ROOT = DATA_DIR
OUT_DIR = ROOT / "out"
RIDE_DIR = OUT_DIR / "streets" / "rideability"
PARK_DIR = OUT_DIR / "parking"
LABELS = {"chinatown": "Jackson St (Chinatown)", "brake_lights": "Gough St", "embarcadero": "The Embarcadero"}
STILL_WINDOWS = {"chinatown": (50.0, 150.0), "brake_lights": (20.0, 120.0), "embarcadero": (60.0, 160.0)}
BIN_M = 10.0
BOOT = 2000
LINE_WINDOW_M = 6.0
LANE_M = 3.0
BASE_M = CAR_WIDTH_M + PASSING_M + BIKE_M
PIXELS_PER_M = 20
STILL_TOP_M = 2.2
STILL_CLEAR_M = 1.6
STILL_GROUND_KEEP_M = 0.15
FACADE_MARGIN_M = 0.3
NO_FACADE_EXTRA_M = 3.0
NEAR_PATH_M = 0.5
KERB_SLACK_M = 0.15
CAR_MIN_LENGTH_M = 2.8
CAR_MAX_LENGTH_M = 9.0
CAR_MIN_WIDTH_M = 0.9
CAR_MAX_WIDTH_M = 2.7
CAR_MIN_TOP_M = 1.0
OUTER_GAP_MAX_M = 1.8
INNER_GAP_MAX_M = 3.6
EDGE_PERCENTILE = 15
SCENARIOS = {"as_is": (False, False), "no_left_parking": (True, False), "no_right_parking": (False, True), "no_parking": (True, True)}
AMBER = "#f0a030"
CYAN = "#40c8e0"
INK = "#e8e8e8"
BACKGROUND = "#111418"


def main():
    parser = argparse.ArgumentParser(description="How much of each street's width goes to parked cars, and room to pass a cyclist without them.")
    parser.add_argument("stage", choices=["measure", "post", "all"])
    parser.add_argument("names", nargs="*", default=list(LABELS))
    parser.add_argument("--keep-tracked", action="store_true", help="do not erase cells near tracked moving objects")
    parser.add_argument("--curb-gap", type=float, default=None, help="largest gap from a car's kerb-side edge to the kerb")
    parser.add_argument("--min-width", type=float, default=None, help="narrowest visible car footprint; the kerb side is often hidden")
    parser.add_argument("--detector", choices=["legal_pass", "kerb_side"], default="legal_pass")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.curb_gap is not None:
        legal_pass.PARK_CURB_GAP_M = args.curb_gap
    if args.min_width is not None:
        legal_pass.CAR_MIN_WIDTH_M = args.min_width
    PARK_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage in ("measure", "all"):
        for name in args.names:
            measure(name, args.tag, args.keep_tracked, args.detector)
    if args.stage in ("post", "all"):
        post(args.names, args.tag)


def measure(name, tag, keep_tracked, detector):
    target = PARK_DIR / (name + tag)
    target.mkdir(parents=True, exist_ok=True)
    ride = RIDE_DIR / name
    poses = np.load(OUT_DIR / name / "poses.npy")
    path = Trajectory(poses)
    detections = pd.read_csv(ride / "tracks_extent.csv")
    objects = pd.read_csv(ride / "objects.csv")
    cloud = o3d.io.read_point_cloud(str(OUT_DIR / name / "map.ply"))
    xyz = np.asarray(cloud.points)
    rgb = np.asarray(cloud.colors)
    del cloud
    s, d, h = path.local(xyz)
    keep = (np.abs(d) < MAX_OFFSET) & (s >= 0) & (s <= path.length) & (h > -4.0) & (h < 8.0)
    xyz = xyz[keep]
    s, d, h, colour = s[keep], d[keep], h[keep], rgb[keep]
    del rgb
    grid = Grid(path.length)
    ground = grid.lowest(s, d, h)
    sides = {}
    for sign, side_name in ((1, "left"), (-1, "right")):
        sides[side_name] = find_sidewalk(grid, ground, sign)
    curb_zones = intersection_zones(sides, path.length)
    road = road_level(grid, ground)
    curbs = {side_name: robust_curb(side["curb"]) for side_name, side in sides.items()}
    row, col = grid.index(s, d)
    above = h - road[row]
    low = above < 4.0
    occupied, height = vehicle_cells(grid, row[low], col[low], d[low], above[low], curbs)
    moving = moving_tracks(legal_classes(detections, objects), path)
    if not keep_tracked:
        erase_moving(grid, occupied, moving)
    if detector == "kerb_side":
        cars = kerb_side_vehicles(grid, occupied, height, curbs)
    else:
        cars = parked_vehicles(grid, occupied, height, curbs)
    crosswalks = find_crosswalks(grid, row, col, d, above, colour, curbs, curb_zones)
    zones = painted_zones(curb_zones, crosswalks["crosswalks"])
    cars, stopped = outside_zones(cars, zones)
    stations = station_rows(grid, sides, curbs, cars, zones)
    stations.to_csv(target / "stations.csv", index=False)
    pd.DataFrame(cars).to_csv(target / "cars.csv", index=False)
    info = {"name": name, "length_m": path.length, "zones": [[float(a), float(b)] for a, b in zones], "cars": len(cars), "stopped_in_zones": len(stopped)}
    (target / "info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)
    draw_still(name, target, xyz, s, d, above, colour, detections, stations, cars)


def kerb_side_vehicles(grid, occupied, height, curbs):
    cars = []
    for side_name, sign in (("left", 1), ("right", -1)):
        distance = sign * grid.offset
        band = np.zeros_like(occupied)
        for index in range(grid.rows):
            band[index] = (distance > NEAR_PATH_M) & (distance < curbs[side_name][index] - KERB_SLACK_M)
        mask = ndimage.binary_closing(occupied & band, structure=np.ones((1, 3)))
        labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
        for number, piece in enumerate(ndimage.find_objects(labels)):
            component = labels[piece] == number + 1
            rows = np.arange(piece[0].start, piece[0].stop)
            cols = np.arange(piece[1].start, piece[1].stop)
            for part in split_rows(component):
                vehicle = kerb_side_vehicle(grid, component[part], rows[part], cols, distance, height, curbs[side_name], side_name)
                if vehicle is not None:
                    cars.append(vehicle)
    cars.sort(key=lambda item: (item["side"], item["s_start"]))
    for number, vehicle in enumerate(cars):
        vehicle["id"] = number
    return cars


def kerb_side_vehicle(grid, cells, rows, cols, distance, height, curb, side_name):
    length = len(rows) * CELL
    if length < CAR_MIN_LENGTH_M or length > CAR_MAX_LENGTH_M:
        return None
    inner = []
    outer = []
    for index in range(len(rows)):
        taken = distance[cols[cells[index]]]
        if len(taken) == 0:
            continue
        inner.append(taken.min() - CELL / 2)
        outer.append(taken.max() + CELL / 2)
    if len(inner) == 0:
        return None
    inner_edge = float(np.percentile(inner, EDGE_PERCENTILE))
    outer_edge = float(np.percentile(outer, 100 - EDGE_PERCENTILE))
    width = outer_edge - inner_edge
    top = float(np.percentile(height[rows][:, cols][cells], 95))
    curb_here = float(np.median(curb[rows]))
    if width < CAR_MIN_WIDTH_M or width > CAR_MAX_WIDTH_M or top < CAR_MIN_TOP_M:
        return None
    if curb_here - outer_edge > OUTER_GAP_MAX_M or curb_here - inner_edge > INNER_GAP_MAX_M:
        return None
    return {
        "side": side_name, "s_start": round(float(grid.station[rows[0]] - CELL / 2), 2), "s_end": round(float(grid.station[rows[-1]] + CELL / 2), 2),
        "inner_m": round(inner_edge, 2), "outer_m": round(outer_edge, 2), "curb_m": round(curb_here, 2),
        "length_m": round(length, 2), "width_m": round(width, 2), "height_m": round(top, 2), "large": bool(top > 2.4),
    }


def station_rows(grid, sides, curbs, cars, zones):
    per_step = int(STEP / CELL)
    records = []
    for start in range(0, grid.rows - per_step + 1, per_step):
        station = float(grid.station[start] - CELL / 2 + STEP / 2)
        inside = False
        for low, high in zones:
            if low <= station <= high:
                inside = True
        record = {"s": station, "in_zone": inside}
        for side_name in ("left", "right"):
            raw = sides[side_name]["curb"][start:start + per_step]
            facade = sides[side_name]["facade"][start:start + per_step]
            record[side_name + "_curb_m"] = float(np.mean(curbs[side_name][start:start + per_step]))
            record[side_name + "_curb_seen"] = bool(np.isfinite(raw).any())
            record[side_name + "_sidewalk_m"] = float(np.nanmean(facade - raw)) if np.isfinite(facade - raw).any() else np.nan
            inner = np.nan
            for vehicle in cars:
                if vehicle["side"] == side_name and vehicle["s_start"] < station + STEP / 2 and vehicle["s_end"] > station - STEP / 2:
                    if np.isnan(inner) or vehicle["inner_m"] < inner:
                        inner = vehicle["inner_m"]
            record[side_name + "_car_inner_m"] = inner
        records.append(record)
    return pd.DataFrame(records)


def draw_still(name, target, xyz, s, d, above, colour, detections, stations, cars):
    low, high = STILL_WINDOWS[name]
    limit = {}
    for side_name in ("left", "right"):
        facade = (stations[side_name + "_curb_m"] + stations[side_name + "_sidewalk_m"]).interpolate(limit_direction="both").to_numpy()
        fallback = stations[side_name + "_curb_m"].to_numpy() + NO_FACADE_EXTRA_M
        if np.isfinite(facade).any():
            limit[side_name] = np.minimum(facade + FACADE_MARGIN_M, fallback + 2.0)
        else:
            limit[side_name] = fallback
    index = np.clip((s / STEP).astype(int), 0, len(stations) - 1)
    side_limit = np.where(d > 0, limit["left"][index], limit["right"][index])
    keep = (s >= low) & (s <= high) & (np.abs(d) < side_limit) & (above < STILL_TOP_M) & (above > -1.0)
    tree = cKDTree(detections[["x", "y"]].to_numpy())
    near, _ = tree.query(xyz[keep, :2], distance_upper_bound=STILL_CLEAR_M, workers=-1)
    moving = np.isfinite(near) & (above[keep] > STILL_GROUND_KEEP_M)
    ps = s[keep][~moving]
    pd_ = d[keep][~moving]
    pa = above[keep][~moving]
    pc = colour[keep][~moving]
    top = float(np.nanmax(limit["left"][int(low / STEP):int(high / STEP)])) + 0.5
    bottom = -float(np.nanmax(limit["right"][int(low / STEP):int(high / STEP)])) - 0.5
    width = int((high - low) * PIXELS_PER_M)
    rows = int((top - bottom) * PIXELS_PER_M)
    image = np.zeros((rows, width, 3))
    order = np.argsort(pa)
    cols = np.clip(((ps[order] - low) * PIXELS_PER_M).astype(int), 0, width - 1)
    lines = np.clip(((top - pd_[order]) * PIXELS_PER_M).astype(int), 0, rows - 1)
    image[lines, cols] = np.power(np.clip(pc[order], 0, 1), 0.7)
    figure, axis = plt.subplots(figsize=(width / 100, rows / 100 + 1.2), dpi=100)
    figure.patch.set_facecolor(BACKGROUND)
    axis.imshow(image, extent=[low, high, bottom, top], aspect="equal", interpolation="nearest")
    window = stations[(stations["s"] >= low) & (stations["s"] <= high)]
    axis.plot(window["s"], window["left_curb_m"], color=INK, lw=1.0, ls="--")
    axis.plot(window["s"], -window["right_curb_m"], color=INK, lw=1.0, ls="--")
    for vehicle in cars:
        if vehicle["s_end"] < low or vehicle["s_start"] > high:
            continue
        sign = 1 if vehicle["side"] == "left" else -1
        near_edge = sign * vehicle["inner_m"]
        far_edge = sign * vehicle["curb_m"]
        axis.add_patch(Rectangle((vehicle["s_start"], min(near_edge, far_edge)), vehicle["s_end"] - vehicle["s_start"], abs(far_edge - near_edge), facecolor=AMBER, alpha=0.35, edgecolor=AMBER, lw=1.5))
    axis.set_xlim(low, high)
    axis.set_ylim(bottom, top)
    axis.set_xlabel("metres along the drive", color=INK)
    axis.set_ylabel("metres across", color=INK)
    axis.tick_params(colors=INK)
    axis.set_title(LABELS[name] + ": parked cars (amber) between the kerbs (dashed). Ouster Rev8, native colour", color=INK, fontsize=12)
    figure.tight_layout()
    figure.savefig(target / ("topdown_" + name + ".png"), facecolor=BACKGROUND)
    plt.close(figure)
    print("still", name, flush=True)


def post(names, tag):
    rows = []
    summary = {}
    for name in names:
        folder = PARK_DIR / (name + tag)
        stations = pd.read_csv(folder / "stations.csv")
        cars = pd.read_csv(folder / "cars.csv")
        stations = add_scenarios(stations)
        stations.to_csv(folder / "stations_scenarios.csv", index=False)
        summary[name] = street_summary(stations, cars)
        rows.extend(bin_rows(name, stations))
    bins = pd.DataFrame(rows)
    bins.to_csv(PARK_DIR / ("parking_bins_10m" + tag + ".csv"), index=False)
    (PARK_DIR / ("summary" + tag + ".json")).write_text(json.dumps(summary, indent=2))
    draw_widths(bins, names, tag)
    draw_scenarios(summary, names, tag)
    print(json.dumps(summary, indent=2))


def add_scenarios(stations):
    window = int(LINE_WINDOW_M / STEP) + 1
    stations["kerb_to_kerb_m"] = stations["left_curb_m"] + stations["right_curb_m"]
    for side_name in ("left", "right"):
        parked = stations[side_name + "_car_inner_m"].notna()
        depth = (stations[side_name + "_curb_m"] - stations[side_name + "_car_inner_m"]).clip(lower=0)
        stations[side_name + "_parked_here"] = parked
        stations[side_name + "_parked_m"] = np.where(parked, depth, 0.0)
    stations["moving_m"] = stations["kerb_to_kerb_m"] - stations["left_parked_m"] - stations["right_parked_m"]
    stations["lanes_3m"] = (stations["moving_m"] // LANE_M).astype(int)
    for label, (drop_left, drop_right) in SCENARIOS.items():
        left_edge = stations["left_curb_m"] - stations["left_parked_m"]
        right_edge = stations["right_curb_m"] - stations["right_parked_m"]
        left_flag = stations["left_parked_here"].astype(int)
        right_flag = stations["right_parked_here"].astype(int)
        if drop_left:
            left_edge = stations["left_curb_m"]
            left_flag = left_flag * 0
        if drop_right:
            right_edge = stations["right_curb_m"]
            right_flag = right_flag * 0
        clear = (left_edge + right_edge).rolling(window, center=True, min_periods=1).min()
        doors = left_flag.rolling(window, center=True, min_periods=1).max() + right_flag.rolling(window, center=True, min_periods=1).max()
        needed = BASE_M + DOOR_M * doors
        stations["clear_" + label + "_m"] = clear
        stations["pass_" + label] = clear >= needed
        stations["door_zone_only_" + label] = (clear >= BASE_M) & (clear < needed)
    return stations


def street_summary(stations, cars):
    valid = ~stations["in_zone"].to_numpy()
    seen = valid & stations["left_curb_seen"].to_numpy() & stations["right_curb_seen"].to_numpy()
    chunks = (stations["s"].to_numpy() // BIN_M).astype(int)
    result = {
        "measured_length_m": float(valid.sum() * STEP),
        "both_kerbs_seen_pct": pct(seen, valid),
        "bins_10m": int(len(np.unique(chunks[valid]))),
        "parked_vehicles": int(len(cars)),
        "kerb_to_kerb_median_m": med(stations["kerb_to_kerb_m"], valid),
        "kerb_to_kerb_p10_p90_m": [q(stations["kerb_to_kerb_m"], valid, 10), q(stations["kerb_to_kerb_m"], valid, 90)],
        "moving_room_median_m": med(stations["moving_m"], valid),
        "lanes_3m_median": med(stations["lanes_3m"], valid),
    }
    for side_name in ("left", "right"):
        parked = stations[side_name + "_parked_here"].to_numpy()
        depth = stations.loc[parked & valid, side_name + "_parked_m"]
        result[side_name + "_parked_pct_of_length"] = pct(parked, valid)
        result[side_name + "_parked_pct_ci95"] = boot(parked.astype(float), valid, chunks, ratio=None)
        result[side_name + "_parking_depth_median_m"] = round(float(depth.median()), 2) if len(depth) else None
        result[side_name + "_parked_width_mean_m"] = round(float(stations.loc[valid, side_name + "_parked_m"].mean()), 2)
    parked_width = (stations["left_parked_m"] + stations["right_parked_m"]).to_numpy()
    kerb = stations["kerb_to_kerb_m"].to_numpy()
    result["parked_share_of_carriageway_pct"] = round(100 * float(parked_width[valid].sum() / kerb[valid].sum()), 1)
    result["parked_share_of_carriageway_ci95"] = boot(parked_width, valid, chunks, ratio=kerb)
    walk = (stations["left_sidewalk_m"] + stations["right_sidewalk_m"]).to_numpy()
    both_walks = valid & np.isfinite(walk)
    result["sidewalks_both_measured_m"] = float(both_walks.sum() * STEP)
    if both_walks.sum() > 0:
        result["on_that_stretch_parked_m2_per_m"] = round(float(parked_width[both_walks].mean()), 2)
        result["on_that_stretch_sidewalks_m2_per_m"] = round(float(walk[both_walks].mean()), 2)
        result["on_that_stretch_parked_pct_of_kerb_to_facade"] = round(100 * float(parked_width[both_walks].sum() / (kerb[both_walks].sum() + walk[both_walks].sum())), 1)
        result["on_that_stretch_sidewalks_pct_of_kerb_to_facade"] = round(100 * float(walk[both_walks].sum() / (kerb[both_walks].sum() + walk[both_walks].sum())), 1)
    for label in SCENARIOS:
        mask = stations["pass_" + label].to_numpy()
        result["pass_pct_" + label] = pct(mask, valid)
        result["pass_ci95_" + label] = boot(mask.astype(float), valid, chunks, ratio=None)
        result["door_zone_only_pct_" + label] = pct(stations["door_zone_only_" + label].to_numpy(), valid)
    return result


def bin_rows(name, stations):
    rows = []
    valid = ~stations["in_zone"]
    stations = stations[valid]
    chunks = (stations["s"] // BIN_M).astype(int)
    for chunk, part in stations.groupby(chunks):
        if len(part) < 4:
            continue
        rows.append({
            "recording": name, "street": LABELS[name], "s_from_m": chunk * BIN_M, "s_to_m": (chunk + 1) * BIN_M, "measured_m": len(part) * STEP,
            "both_kerbs_seen_pct": round(100 * float((part["left_curb_seen"] & part["right_curb_seen"]).mean()), 0),
            "kerb_to_kerb_m": round(float(part["kerb_to_kerb_m"].median()), 2),
            "left_parked_pct": round(100 * float(part["left_parked_here"].mean()), 0),
            "right_parked_pct": round(100 * float(part["right_parked_here"].mean()), 0),
            "left_parked_width_m": round(float(part["left_parked_m"].mean()), 2),
            "right_parked_width_m": round(float(part["right_parked_m"].mean()), 2),
            "moving_width_m": round(float(part["moving_m"].median()), 2),
            "lanes_3m": int(part["lanes_3m"].median()),
            "left_sidewalk_m": round(float(part["left_sidewalk_m"].median()), 2) if part["left_sidewalk_m"].notna().any() else np.nan,
            "right_sidewalk_m": round(float(part["right_sidewalk_m"].median()), 2) if part["right_sidewalk_m"].notna().any() else np.nan,
            "pass_as_is_pct": round(100 * float(part["pass_as_is"].mean()), 0),
            "pass_no_left_parking_pct": round(100 * float(part["pass_no_left_parking"].mean()), 0),
            "pass_no_right_parking_pct": round(100 * float(part["pass_no_right_parking"].mean()), 0),
            "pass_no_parking_pct": round(100 * float(part["pass_no_parking"].mean()), 0),
        })
    return rows


def draw_widths(bins, names, tag):
    figure, axes = plt.subplots(len(names), 1, figsize=(11, 3.2 * len(names)), squeeze=False)
    figure.patch.set_facecolor("white")
    for axis, name in zip(axes[:, 0], names):
        part = bins[bins["recording"] == name]
        middle = (part["s_from_m"] + BIN_M / 2).to_numpy()
        left = part["left_parked_width_m"].to_numpy()
        right = part["right_parked_width_m"].to_numpy()
        moving = part["kerb_to_kerb_m"].to_numpy() - left - right
        axis.bar(middle, right, width=BIN_M * 0.9, color=AMBER, label="parked cars, right kerb")
        axis.bar(middle, moving, width=BIN_M * 0.9, bottom=right, color="#9aa4ae", label="moving traffic")
        axis.bar(middle, left, width=BIN_M * 0.9, bottom=right + moving, color="#c77d1a", label="parked cars, left kerb")
        axis.axhline(BASE_M + 2 * DOOR_M, color="#c0392b", lw=1, ls="--", label="5.55 m: pass a cyclist clear of doors, cars both sides")
        axis.set_title(LABELS[name], loc="left", fontsize=11)
        axis.set_ylabel("width (m)")
        axis.set_xlim(0, max(part["s_to_m"].max(), 10))
        axis.set_ylim(0, part["kerb_to_kerb_m"].max() + 1.0)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.12), fontsize=8, frameon=False, ncol=4)
    axes[-1, 0].set_xlabel("metres along the drive (10 m bins, intersections left out)")
    figure.tight_layout()
    figure.savefig(PARK_DIR / ("parking_widths" + tag + ".png"), dpi=130)
    plt.close(figure)


def draw_scenarios(summary, names, tag):
    labels = ["as it is", "no parking\nleft side", "no parking\nright side", "no parking\nat all"]
    keys = list(SCENARIOS)
    figure, axis = plt.subplots(figsize=(11, 4.2))
    span = 0.8 / len(names)
    colours = ["#c77d1a", "#4a7fb0", "#6aa56a"]
    for number, name in enumerate(names):
        values = [summary[name]["pass_pct_" + key] for key in keys]
        lows = [values[i] - summary[name]["pass_ci95_" + key][0] for i, key in enumerate(keys)]
        highs = [summary[name]["pass_ci95_" + key][1] - values[i] for i, key in enumerate(keys)]
        spots = np.arange(len(keys)) - 0.4 + span * (number + 0.5)
        axis.bar(spots, values, width=span * 0.95, color=colours[number % len(colours)], label=LABELS[name], yerr=[lows, highs], capsize=3, ecolor="#555555")
        for spot, value in zip(spots, values):
            axis.text(spot, value + 2, str(round(value)), ha="center", va="bottom", fontsize=8)
    axis.set_xticks(np.arange(len(keys)))
    axis.set_xticklabels(labels)
    axis.set_ylim(0, 112)
    axis.set_ylabel("% of street length")
    axis.set_title("Where a car can pass a cyclist with a legal gap, clear of car doors", loc="left", fontsize=11)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    figure.tight_layout()
    figure.savefig(PARK_DIR / ("parking_scenarios" + tag + ".png"), dpi=130)
    plt.close(figure)


def pct(mask, valid):
    if valid.sum() == 0:
        return None
    return round(100 * float((mask & valid).sum() / valid.sum()), 1)


def med(series, valid):
    return round(float(np.median(series.to_numpy()[valid])), 2)


def q(series, valid, level):
    return round(float(np.percentile(series.to_numpy()[valid], level)), 2)


def boot(values, valid, chunks, ratio, seed=0):
    ids = np.unique(chunks[valid])
    if len(ids) < 3:
        return None
    if ratio is None:
        ratio = np.ones_like(values)
    tops = np.array([values[valid & (chunks == chunk)].sum() for chunk in ids])
    bottoms = np.array([ratio[valid & (chunks == chunk)].sum() for chunk in ids])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(BOOT):
        pick = rng.integers(0, len(ids), len(ids))
        draws.append(100 * tops[pick].sum() / max(bottoms[pick].sum(), 1e-9))
    return [round(float(np.percentile(draws, 2.5)), 1), round(float(np.percentile(draws, 97.5)), 1)]


if __name__ == "__main__":
    main()
