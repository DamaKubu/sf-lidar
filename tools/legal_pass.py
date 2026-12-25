import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.patches import Polygon
from scipy import ndimage

from sidewalk_squeeze import (
    AMBER, BACKGROUND, CELL, CROSSWALK_PAD_M, INK, MAP_MARGIN_M, MAX_OFFSET, MUTED, RED, ROAD_HALF, STEP, TEAL,
    TRAJ_SPACING, GeoAlignment, Grid, Trajectory, camera_crop, crop_extent, find_sidewalk, in_zones,
    intersection_zones, nan_median_filter, new_figure, style_axis, top_image,
)
from settings import DATA_DIR

ROOT = DATA_DIR
OUT_DIR = ROOT / "out"
CAR_WIDTH_M = 1.9
PASSING_M = 0.9
BIKE_M = 0.75
DOOR_M = 1.0
DAYLIGHT_M = 6.1
DAYLIGHT_BULB_M = 4.6
LANE_M = 3.0
OSM_LANES = "1-2"
VEHICLE_LOW = 0.3
VEHICLE_HIGH = 3.5
VEHICLE_MIN_POINTS = 3
CURB_SLACK_M = 0.15
PARK_BAND_M = 2.7
PARK_CURB_GAP_M = 0.9
CAR_MIN_LENGTH_M = 2.8
CAR_MAX_LENGTH_M = 7.5
LARGE_MAX_LENGTH_M = 13.0
LARGE_HEIGHT_M = 2.4
CAR_MIN_HEIGHT_M = 1.0
CAR_MIN_WIDTH_M = 1.2
CAR_MAX_WIDTH_M = 2.7
SPLIT_MIN_CELLS = 2
SPLIT_SHARE = 0.4
CURB_OUTLIER_M = 0.75
CURB_SMOOTH_ROWS = 40
INNER_PERCENTILE = 15
TRACK_CLASSES = {"car": (2.4, 0.8), "large": (6.0, 1.0), "cyclist": (1.0, 0.5)}
ROAD_SMOOTH_ROWS = 24
PAINT_HEIGHT_M = 0.12
PAINT_PERCENTILE = 96
PAINT_CELL_SHARE = 0.3
PAINT_ROW_FRACTION = 0.18
PAINT_SMOOTH_ROWS = 3
PAINT_LINE_FRACTION = 0.1
PAINT_LINE_MAX_M = 1.25
MARGINAL_M = 0.5
CROSSWALK_MIN_M = 1.5
CROSSWALK_MAX_M = 7.0
CROSSWALK_SEARCH_BEFORE_M = 4.0
CROSSWALK_SEARCH_AFTER_M = 14.0
BULB_OUT_M = 1.0
LINE_WINDOW_M = 6.0
BIKE_HALF_M = 0.375
CAR_HALF_M = 0.95
CLOSE_ALONG_M = 4.0
CLASS_NAMES = ["legal pass possible outside door zone", "only if cyclist rides in door zone", "no legal pass: wait / change lane"]
CLASS_COLOURS = [TEAL, AMBER, RED]
DOOR_HATCH = "#9aa4b5"
CAR_EDGE = "#e6e9ef"
PAINT = "#ffffff"
CLOSEUP_COUNT = 2
CLOSEUP_HALF_M = 12.0


def main():
    parser = argparse.ArgumentParser(description="Cyclist passing space, parked cars and daylighting on a street from a SLAM map.")
    parser.add_argument("--name", default="chinatown")
    parser.add_argument("--recording", default=str(ROOT / "data" / "chinatown.osf"))
    parser.add_argument("--skip-closeups", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    target = OUT_DIR / args.name
    result = target / "legalpass"
    result.mkdir(parents=True, exist_ok=True)

    poses = np.load(target / "poses.npy")
    tracks = pd.read_csv(target / "tracks.csv")
    cloud = o3d.io.read_point_cloud(str(target / "map.ply"))
    xyz = np.asarray(cloud.points)
    rgb = np.asarray(cloud.colors)
    print("points", len(xyz), flush=True)

    path = Trajectory(poses)
    s, d, h = path.local(xyz)
    keep = (np.abs(d) < MAX_OFFSET) & (s >= 0) & (s <= path.length) & (h > -4.0) & (h < 4.0)
    s, d, h, colour = s[keep], d[keep], h[keep], rgb[keep]

    grid = Grid(path.length)
    ground = grid.lowest(s, d, h)
    sides = {}
    for sign, name in ((1, "left"), (-1, "right")):
        sides[name] = find_sidewalk(grid, ground, sign)
    curb_zones = intersection_zones(sides, path.length)
    road = road_level(grid, ground)
    curbs = {name: robust_curb(side["curb"]) for name, side in sides.items()}
    row, col = grid.index(s, d)
    above = h - road[row]
    print("frame ready", flush=True)

    occupied, height = vehicle_cells(grid, row, col, d, above, curbs)
    moving = moving_tracks(tracks, path)
    before = occupied.copy()
    erase_moving(grid, occupied, moving)
    if args.debug:
        np.savez_compressed(result / "debug_grid.npz", before=before, after=occupied, height=height, left=curbs["left"], right=curbs["right"], raw_left=sides["left"]["curb"], raw_right=sides["right"]["curb"], road=road, ground=ground)
    cars = parked_vehicles(grid, occupied, height, curbs)
    print("parked", len(cars), flush=True)

    crosswalks = find_crosswalks(grid, row, col, d, above, colour, curbs, curb_zones)
    zones = painted_zones(curb_zones, crosswalks["crosswalks"])
    cars, stopped = outside_zones(cars, zones)
    stations = station_table(grid, cars, curbs, zones, crosswalks["fraction"])
    violations = daylighting(cars, crosswalks, curbs, grid)
    passes = close_passes(tracks, path, zones, grid, curbs)
    geo = GeoAlignment(path, curb_zones)

    background, extent = top_image(xyz, rgb)
    del xyz, rgb, cloud
    draw_map(result / "legalpass_map.png", background, extent, path, stations, cars, crosswalks, violations)
    draw_profile(result / "legalpass_profile.png", stations, cars, crosswalks, zones, path.length)
    closeups = []
    if not args.skip_closeups:
        closeups = draw_closeups(result, violations, background, extent, path, stations, cars, crosswalks, poses, args.recording)
    stats = summary(path, stations, cars, crosswalks, violations, passes, zones, geo, closeups)
    stats["vehicles_in_intersections_excluded"] = stopped
    pd.DataFrame(cars).to_csv(result / "parked_vehicles.csv", index=False)
    stations.to_csv(result / "stations.csv", index=False)
    (result / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


def road_level(grid, ground):
    near = np.abs(grid.offset) < ROAD_HALF
    level = np.full(grid.rows, np.nan)
    for index in range(grid.rows):
        values = ground[index, near]
        if np.isfinite(values).any():
            level[index] = np.nanmedian(values)
    return filled(nan_median_filter(level, ROAD_SMOOTH_ROWS))


def filled(values):
    known = np.isfinite(values)
    positions = np.arange(len(values))
    return np.interp(positions, positions[known], values[known])


def robust_curb(raw):
    typical = np.nanmedian(raw)
    clean = raw.copy()
    clean[np.abs(raw - typical) > CURB_OUTLIER_M] = np.nan
    return filled(nan_median_filter(filled(clean), CURB_SMOOTH_ROWS))


def vehicle_cells(grid, row, col, d, above, curbs):
    curb = np.where(d > 0, curbs["left"][row], curbs["right"][row])
    mask = (above > VEHICLE_LOW) & (above < VEHICLE_HIGH) & (np.abs(d) < curb - CURB_SLACK_M)
    counts = np.zeros((grid.rows, grid.cols), dtype=np.int32)
    np.add.at(counts, (row[mask], col[mask]), 1)
    height = np.zeros((grid.rows, grid.cols))
    np.maximum.at(height, (row[mask], col[mask]), above[mask])
    return counts >= VEHICLE_MIN_POINTS, height


def moving_tracks(tracks, path):
    frame = tracks.copy()
    s, d, _ = path.local(frame[["x", "y", "z"]].to_numpy())
    frame["s"] = s
    frame["d"] = d
    return frame


def erase_moving(grid, occupied, moving):
    for kind, (along, across) in TRACK_CLASSES.items():
        rows = moving[moving["class"] == kind]
        for station, offset in zip(rows["s"], rows["d"]):
            low_row, low_col = grid.index(np.array([station - along]), np.array([offset - across]))
            high_row, high_col = grid.index(np.array([station + along]), np.array([offset + across]))
            occupied[low_row[0]:high_row[0] + 1, low_col[0]:high_col[0] + 1] = False


def parked_vehicles(grid, occupied, height, curbs):
    cars = []
    for name, sign in (("left", 1), ("right", -1)):
        distance = sign * grid.offset
        band = np.zeros_like(occupied)
        for index in range(grid.rows):
            curb = curbs[name][index]
            band[index] = (distance > curb - PARK_BAND_M) & (distance < curb - CURB_SLACK_M)
        mask = ndimage.binary_closing(occupied & band, structure=np.ones((1, 3)))
        labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
        for piece in ndimage.find_objects(labels):
            component = labels[piece] > 0
            rows = np.arange(piece[0].start, piece[0].stop)
            for part in split_rows(component):
                for chunk in even_chunks(part, component, height[piece]):
                    vehicle = describe(grid, component[chunk], rows[chunk], piece[1], distance, height, curbs[name], name)
                    if vehicle is not None:
                        cars.append(vehicle)
    cars.sort(key=lambda item: (item["side"], item["s_start"]))
    for number, vehicle in enumerate(cars):
        vehicle["id"] = number
    return cars


def split_rows(component):
    counts = component.sum(axis=1)
    floor = max(SPLIT_MIN_CELLS, SPLIT_SHARE * np.median(counts[counts > 0]))
    parts = []
    start = None
    for index, value in enumerate(np.append(counts, 0)):
        if value >= floor and start is None:
            start = index
        if value < floor and start is not None:
            parts.append(slice(start, index))
            start = None
    return parts


def even_chunks(part, component, height):
    length = (part.stop - part.start) * CELL
    top = np.percentile(height[part][component[part]], 95)
    if top > LARGE_HEIGHT_M or length <= CAR_MAX_LENGTH_M:
        return [part]
    count = int(np.ceil(length / CAR_MAX_LENGTH_M))
    edges = np.linspace(part.start, part.stop, count + 1).astype(int)
    return [slice(edges[index], edges[index + 1]) for index in range(count)]


def describe(grid, cells, rows, columns, distance, height, curb, name):
    length = len(rows) * CELL
    cols = np.arange(columns.start, columns.stop)
    inner = []
    outer = []
    for index in range(len(rows)):
        taken = distance[cols[cells[index]]]
        if len(taken) == 0:
            continue
        inner.append(taken.min() - CELL / 2)
        outer.append(taken.max() + CELL / 2)
    inner_edge = float(np.percentile(inner, INNER_PERCENTILE))
    outer_edge = float(np.percentile(outer, 100 - INNER_PERCENTILE))
    width = outer_edge - inner_edge
    top = float(np.percentile(height[rows][:, cols][cells], 95))
    curb_here = float(np.median(curb[rows]))
    large = top > LARGE_HEIGHT_M
    longest = LARGE_MAX_LENGTH_M if large else CAR_MAX_LENGTH_M
    if length < CAR_MIN_LENGTH_M or length > longest:
        return None
    if width < CAR_MIN_WIDTH_M or width > CAR_MAX_WIDTH_M or top < CAR_MIN_HEIGHT_M:
        return None
    if curb_here - outer_edge > PARK_CURB_GAP_M:
        return None
    return {
        "side": name, "s_start": round(float(grid.station[rows[0]] - CELL / 2), 2), "s_end": round(float(grid.station[rows[-1]] + CELL / 2), 2),
        "inner_m": round(inner_edge, 2), "outer_m": round(outer_edge, 2), "curb_m": round(curb_here, 2),
        "length_m": round(length, 2), "width_m": round(width, 2), "height_m": round(top, 2), "large": bool(large),
    }


def outside_zones(vehicles, zones):
    kept = []
    stopped = []
    for vehicle in vehicles:
        overlap = False
        for low, high in zones:
            if vehicle["s_start"] < high and vehicle["s_end"] > low:
                overlap = True
        if overlap:
            stopped.append(vehicle)
        else:
            kept.append(vehicle)
    for number, vehicle in enumerate(kept):
        vehicle["id"] = number
    return kept, stopped


def station_table(grid, cars, curbs, zones, fraction):
    per_step = int(STEP / CELL)
    window = int(LINE_WINDOW_M / STEP) + 1
    records = []
    for start in range(0, grid.rows - per_step + 1, per_step):
        station = float(grid.station[start] - CELL / 2 + STEP / 2)
        record = {"s": station, "in_intersection": bool(in_zones(np.array([station]), zones)[0]), "paint_fraction": float(fraction[start:start + per_step].mean())}
        for name in ("left", "right"):
            edge = float(np.mean(curbs[name][start:start + per_step]))
            parked = False
            for vehicle in cars:
                if vehicle["side"] == name and vehicle["s_start"] < station + STEP / 2 and vehicle["s_end"] > station - STEP / 2:
                    parked = True
                    edge = min(edge, vehicle["inner_m"])
            record[name + "_edge_m"] = edge
            record[name + "_parked_here"] = parked
        records.append(record)
    table = pd.DataFrame(records)
    table["clear_width_here_m"] = table["left_edge_m"] + table["right_edge_m"]
    table["clear_width_m"] = table["clear_width_here_m"].rolling(window, center=True, min_periods=1).min()
    for name in ("left", "right"):
        table[name + "_parked"] = table[name + "_parked_here"].astype(int).rolling(window, center=True, min_periods=1).max().astype(bool)
    base = CAR_WIDTH_M + PASSING_M + BIKE_M
    table["needed_in_door_zone_m"] = base
    table["needed_outside_doors_m"] = base + DOOR_M * (table["left_parked"].astype(int) + table["right_parked"].astype(int))
    table["needed_cyclist_door_only_m"] = base + DOOR_M * table["right_parked"].astype(int)
    table["category"] = 2
    table.loc[table["clear_width_m"] >= base, "category"] = 1
    table.loc[table["clear_width_m"] >= table["needed_outside_doors_m"], "category"] = 0
    table["lanes_by_width"] = (table["clear_width_m"] // LANE_M).astype(int)
    return table


def painted_zones(zones, crosswalks):
    result = []
    for number, (low, high) in enumerate(zones):
        approach = crosswalks[2 * number]
        departure = crosswalks[2 * number + 1]
        if approach["source"] == "paint":
            low = approach["start_m"]
        if departure["source"] == "paint":
            high = departure["end_m"]
        result.append((low, high))
    return result


def find_crosswalks(grid, row, col, d, above, colour, curbs, zones):
    curb = np.where(d > 0, curbs["left"][row], curbs["right"][row])
    surface = (np.abs(above) < PAINT_HEIGHT_M) & (np.abs(d) < curb - 0.3)
    brightness = colour[surface].mean(axis=1)
    threshold = np.percentile(brightness, PAINT_PERCENTILE)
    total = np.zeros((grid.rows, grid.cols))
    bright = np.zeros((grid.rows, grid.cols))
    np.add.at(total, (row[surface], col[surface]), 1)
    np.add.at(bright, (row[surface], col[surface]), (brightness > threshold).astype(float))
    painted = (total > 0) & (bright / np.maximum(total, 1) > PAINT_CELL_SHARE)
    fraction = painted.sum(axis=1) / np.maximum((total > 0).sum(axis=1), 1)
    fraction = ndimage.uniform_filter1d(fraction, PAINT_SMOOTH_ROWS)
    runs = stripe_runs(grid, fraction) + line_pairs(grid, fraction)
    runs.sort()
    crosswalks = []
    for number, (low, high) in enumerate(zones):
        gap_start = low + CROSSWALK_PAD_M
        gap_end = high - CROSSWALK_PAD_M
        near = [run for run in runs if gap_start - CROSSWALK_SEARCH_BEFORE_M <= run[0] <= gap_start + CROSSWALK_SEARCH_AFTER_M]
        approach = {"zone": number, "role": "approach (west)", "curb_gap_m": round(gap_start, 2)}
        if near:
            approach.update(paint_entry(near[0]))
        else:
            approach.update({"start_m": round(gap_start, 2), "end_m": round(gap_start + 3.0, 2), "style": None, "source": "curb gap"})
        far = [run for run in runs if approach["end_m"] + 2.0 < run[0] < high]
        departure = {"zone": number, "role": "departure (east)", "curb_gap_m": round(gap_end, 2)}
        if far:
            departure.update(paint_entry(far[0]))
        else:
            departure.update({"start_m": round(gap_end - 3.0, 2), "end_m": round(gap_end, 2), "style": None, "source": "curb gap"})
        crosswalks.append(approach)
        crosswalks.append(departure)
    return {"crosswalks": crosswalks, "paint_runs": [[round(a, 2), round(b, 2), c] for a, b, c in runs], "fraction": fraction}


def bright_runs(grid, fraction, level):
    runs = []
    start = None
    for index, value in enumerate(np.append(fraction, 0)):
        if value > level and start is None:
            start = index
        if value <= level and start is not None:
            runs.append((float(grid.station[start] - CELL / 2), float(grid.station[index - 1] + CELL / 2)))
            start = None
    return runs


def stripe_runs(grid, fraction):
    found = []
    for low, high in bright_runs(grid, fraction, PAINT_ROW_FRACTION):
        if CROSSWALK_MIN_M <= high - low <= CROSSWALK_MAX_M:
            found.append((low, high, "stripes"))
    return found


def line_pairs(grid, fraction):
    lines = [run for run in bright_runs(grid, fraction, PAINT_LINE_FRACTION) if run[1] - run[0] <= PAINT_LINE_MAX_M]
    found = []
    for first, second in zip(lines[:-1], lines[1:]):
        if CROSSWALK_MIN_M <= second[0] - first[1] <= CROSSWALK_MAX_M:
            found.append((first[0], second[1], "two lines"))
    return found


def paint_entry(run):
    return {"start_m": round(run[0], 2), "end_m": round(run[1], 2), "style": run[2], "source": "paint"}


def daylighting(cars, crosswalks, curbs, grid):
    found = []
    for crosswalk in crosswalks["crosswalks"]:
        if not crosswalk["role"].startswith("approach"):
            continue
        edge = crosswalk["start_m"]
        for name in ("left", "right"):
            near = (grid.station > edge - 10) & (grid.station < edge - 1)
            bulb = bool(np.nanmedian(curbs[name][near]) < np.nanmedian(curbs[name]) - BULB_OUT_M)
            limit = DAYLIGHT_BULB_M if bulb else DAYLIGHT_M
            for vehicle in cars:
                if vehicle["side"] != name:
                    continue
                if vehicle["s_end"] > edge - limit and vehicle["s_start"] < edge:
                    found.append({
                        "vehicle": vehicle["id"], "side": name, "crosswalk_zone": crosswalk["zone"], "crosswalk_edge_m": edge,
                        "crosswalk_source": crosswalk["source"], "limit_m": limit, "curb_extension": bulb,
                        "gap_to_crosswalk_m": round(max(edge - vehicle["s_end"], 0.0), 2),
                        "intrusion_m": round(min(vehicle["s_end"], edge) - (edge - limit), 2),
                        "marginal": bool(min(vehicle["s_end"], edge) - (edge - limit) < MARGINAL_M),
                    })
    return found


def close_passes(tracks, path, zones, grid, curbs):
    frame = moving_tracks(tracks, path)
    row, _ = grid.index(frame["s"].to_numpy(), frame["d"].to_numpy())
    curb = np.where(frame["d"] > 0, curbs["left"][row], curbs["right"][row])
    frame["on_roadway"] = np.abs(frame["d"]) < curb
    bikes = frame[frame["class"] == "cyclist"]
    motor = frame[frame["class"].isin(["car", "large"])]
    joined = bikes.merge(motor, on="frame", suffixes=("_bike", "_car"))
    joined["along"] = np.abs(joined["s_bike"] - joined["s_car"])
    joined["centre_gap"] = np.abs(joined["d_bike"] - joined["d_car"])
    joined["edge_gap"] = joined["centre_gap"] - CAR_HALF_M - BIKE_HALF_M
    joined["on_roadway"] = joined["on_roadway_bike"]
    beside = joined[joined["along"] < CLOSE_ALONG_M]
    result = []
    for track in sorted(bikes["track_id"].unique()):
        mine = bikes[bikes["track_id"] == track]
        near = beside[beside["track_id_bike"] == track]
        entry = {
            "cyclist_track": int(track), "frames": int(len(mine)), "t_start": round(float(mine["t"].min()), 1), "t_end": round(float(mine["t"].max()), 1),
            "s_range_m": [round(float(mine["s"].min()), 1), round(float(mine["s"].max()), 1)],
            "d_median_m": round(float(mine["d"].median()), 2), "pct_frames_in_intersection": round(100 * float(in_zones(mine["s"].to_numpy(), zones).mean()), 1),
            "pct_frames_on_jackson_roadway": round(100 * float(mine["on_roadway"].mean()), 1),
            "cars_alongside_frames": int(len(near)),
            "min_edge_gap_m": None, "close_pass_frames": 0, "close_pass_frames_on_roadway": 0, "close_pass_car_tracks": [],
        }
        if len(near):
            entry["min_edge_gap_m"] = round(float(near["edge_gap"].min()), 2)
            close = near[near["edge_gap"] < PASSING_M]
            entry["close_pass_frames"] = int(len(close))
            entry["close_pass_frames_on_roadway"] = int(close["on_roadway"].sum())
            entry["close_pass_car_tracks"] = [int(value) for value in sorted(close["track_id_car"].unique())]
        result.append(entry)
    return result


def street_box(path, low, high, inner, outer):
    stations = np.linspace(low, high, max(int((high - low) / 0.5), 2))
    one = path.world(stations, np.full(len(stations), inner))
    two = path.world(stations[::-1], np.full(len(stations), outer))
    return np.vstack([one, two])


def signed(name, value):
    if name == "left":
        return value
    return -value


def draw_street(axis, path, stations, cars, crosswalks, violations, alpha):
    polygons = []
    colours = []
    for _, item in stations.iterrows():
        if item["in_intersection"]:
            continue
        polygons.append(street_box(path, item["s"] - STEP / 2, item["s"] + STEP / 2, -item["right_edge_m"], item["left_edge_m"]))
        colours.append(CLASS_COLOURS[int(item["category"])])
    axis.add_collection(PolyCollection(polygons, facecolors=colours, edgecolors="none", alpha=alpha))
    flagged = {item["vehicle"] for item in violations}
    for vehicle in cars:
        name = vehicle["side"]
        door = street_box(path, vehicle["s_start"], vehicle["s_end"], signed(name, vehicle["inner_m"]), signed(name, vehicle["inner_m"] - DOOR_M))
        axis.add_patch(Polygon(door, closed=True, facecolor="none", edgecolor=DOOR_HATCH, hatch="////", lw=0, alpha=0.8))
        body = street_box(path, vehicle["s_start"], vehicle["s_end"], signed(name, vehicle["inner_m"]), signed(name, vehicle["outer_m"]))
        edge = RED if vehicle["id"] in flagged else CAR_EDGE
        axis.add_patch(Polygon(body, closed=True, facecolor="#00000066", edgecolor=edge, lw=1.4 if edge == RED else 0.9))
    for crosswalk in crosswalks["crosswalks"]:
        if crosswalk["source"] != "paint":
            continue
        across = 0.5 * (stations["left_edge_m"].median() + stations["right_edge_m"].median())
        outline = street_box(path, crosswalk["start_m"], crosswalk["end_m"], -across - 1.5, across + 1.5)
        axis.add_patch(Polygon(outline, closed=True, facecolor="none", edgecolor=PAINT, lw=0.8, ls=(0, (2, 2)), alpha=0.8))
    for item in violations:
        vehicle = cars[item["vehicle"]]
        offset = signed(item["side"], vehicle["curb_m"] + 0.4)
        tick = signed(item["side"], 0.8)
        low = item["crosswalk_edge_m"] - item["limit_m"]
        high = item["crosswalk_edge_m"]
        line = path.world(np.linspace(low, high, 20), np.full(20, offset))
        axis.plot(line[:, 0], line[:, 1], color=RED, lw=2.2, solid_capstyle="butt")
        for station in (low, high):
            end = path.world(np.array([station, station]), np.array([offset, offset - tick]))
            axis.plot(end[:, 0], end[:, 1], color=RED, lw=2.2)


def draw_map(target, background, full, path, stations, cars, crosswalks, violations):
    corners = path.world(np.array([0, path.length]), np.array([0, 0]))
    extent = crop_extent(full, corners, MAP_MARGIN_M)
    span_x = extent[1] - extent[0]
    span_y = extent[3] - extent[2]
    map_height = 17.3 * span_y / span_x
    total = map_height + 2.1
    figure = new_figure((18, total))
    axis = figure.add_axes([0.02, 0.3 / total, 0.96, map_height / total])
    style_axis(axis)
    axis.imshow(np.clip(background * 0.9, 0, 1), extent=full, interpolation="bilinear")
    draw_street(axis, path, stations, cars, crosswalks, violations, 0.55)
    axis.set_xlim(extent[0], extent[1])
    axis.set_ylim(extent[2], extent[3])
    axis.set_xticks([])
    axis.set_yticks([])
    top = 1 - 0.55 / total
    figure.text(0.02, top, "The Legal Pass", color=INK, fontsize=24, fontweight="bold", va="center")
    figure.text(0.02, top - 0.45 / total, "Jackson St, SF Chinatown  ·  one-way eastbound  ·  can a driver pass a cyclist with 3 ft? (every 0.5 m)", color=MUTED, fontsize=12)
    legend = [(TEAL, "●", CLASS_NAMES[0]), (AMBER, "●", CLASS_NAMES[1]), (RED, "●", CLASS_NAMES[2]),
              (CAR_EDGE, "□", "parked vehicle (lidar footprint)"), (DOOR_HATCH, "▨", "1 m door zone"), (RED, "⊓", "20 ft before crosswalk (AB 413)")]
    for index, (colour, mark, label) in enumerate(legend):
        x = 0.5 + (index % 3) * 0.165
        y = top - (index // 3) * 0.32 / total
        figure.text(x, y, mark, color=colour, fontsize=14, va="center")
        figure.text(x + 0.015, y, label, color=INK, fontsize=10, va="center")
    figure.savefig(target, dpi=110, facecolor=BACKGROUND)
    plt.close(figure)


def draw_profile(target, stations, cars, crosswalks, zones, length):
    figure = new_figure((20, 7.5))
    figure.text(0.04, 0.93, "Clear roadway between parked cars", color=INK, fontsize=20, fontweight="bold")
    figure.text(0.04, 0.885, "kerb-to-kerb minus parked vehicles, moving traffic removed  ·  dashed: width a driver needs to pass a cyclist with 3 ft", color=MUTED, fontsize=11)
    axis = figure.add_axes([0.07, 0.2, 0.74, 0.62])
    style_axis(axis)
    for low, high in zones:
        axis.axvspan(low, high, color="#151922", lw=0)
    width = stations["clear_width_m"].where(~stations["in_intersection"])
    for category, colour in enumerate(CLASS_COLOURS):
        axis.fill_between(stations["s"], 0, width, where=stations["category"] == category, color=colour, alpha=0.7, lw=0, step="mid")
    axis.plot(stations["s"], width, color=INK, lw=0.8, drawstyle="steps-mid")
    base = CAR_WIDTH_M + PASSING_M + BIKE_M
    lines = [(base, "car 1.9 + 3 ft 0.9 + bike 0.75 = 3.55 m (cyclist in door zone)", AMBER),
             (base + DOOR_M, "+ 1 m door zone, one side = 4.55 m", TEAL),
             (base + 2 * DOOR_M, "+ door zones both sides = 5.55 m", TEAL),
             (2 * LANE_M, "two 3 m lanes = 6 m", MUTED)]
    for value, label, colour in lines:
        axis.axhline(value, color=colour, lw=0.7, ls=(0, (4, 3)))
        axis.text(length + 1.5, value, label, color=colour, fontsize=8, va="center")
    for crosswalk in crosswalks["crosswalks"]:
        axis.axvspan(crosswalk["start_m"], crosswalk["end_m"], ymin=0.0, ymax=1.0, color=PAINT, alpha=0.12, lw=0)
    for index, name in enumerate(("left", "right")):
        level = -0.35 - index * 0.35
        for vehicle in cars:
            if vehicle["side"] == name:
                axis.plot([vehicle["s_start"], vehicle["s_end"]], [level, level], color=CAR_EDGE, lw=4, solid_capstyle="butt")
        axis.text(-2, level, "north parked" if name == "left" else "south parked", color=MUTED, fontsize=8, va="center", ha="right")
    axis.set_xlim(0, length)
    axis.set_ylim(-0.9, 10.5)
    axis.set_yticks([0, 2, 4, 6, 8, 10])
    axis.set_yticklabels(["0", "2", "4", "6", "8", "10 m"])
    axis.grid(axis="y", color="#1c212b", lw=0.5)
    axis.set_axisbelow(True)
    axis.set_xlabel("distance along the drive, eastbound (m)", color=MUTED, fontsize=10)
    for index, (name, colour) in enumerate(zip(CLASS_NAMES, CLASS_COLOURS)):
        figure.text(0.04 + index * 0.25, 0.07, "●", color=colour, fontsize=14, va="center")
        figure.text(0.055 + index * 0.25, 0.07, name, color=INK, fontsize=10, va="center")
    figure.text(0.80, 0.07, "dark bands: intersections  ·  light: crosswalk paint", color=MUTED, fontsize=9, va="center")
    figure.savefig(target, dpi=110, facecolor=BACKGROUND)
    plt.close(figure)


def draw_closeups(result, violations, background, extent, path, stations, cars, crosswalks, poses, recording):
    from recording import open_recording
    source = open_recording(recording)
    chosen = sorted(violations, key=lambda item: item["gap_to_crosswalk_m"])[:CLOSEUP_COUNT]
    images = []
    for rank, item in enumerate(chosen, start=1):
        vehicle = cars[item["vehicle"]]
        middle = 0.5 * (vehicle["s_start"] + vehicle["s_end"])
        across = signed(vehicle["side"], 0.5 * (vehicle["inner_m"] + vehicle["outer_m"]))
        centre = path.world(np.array(middle), np.array(across))
        level = path.z[min(int(middle / TRAJ_SPACING), len(path.z) - 1)] - 1.0
        crop, frame_index = camera_crop(source, poses, path, middle, np.array([centre[0], centre[1], level]))
        figure = new_figure((16, 7.2))
        top = figure.add_axes([0.03, 0.08, 0.36, 0.76])
        style_axis(top)
        top.imshow(np.clip(background * 0.9, 0, 1), extent=extent, interpolation="bilinear")
        draw_street(top, path, stations, cars, crosswalks, [item], 0.35)
        sensor = poses[frame_index, :3, 3]
        top.plot([sensor[0], centre[0]], [sensor[1], centre[1]], color=INK, lw=0.6, ls=":")
        top.scatter([sensor[0]], [sensor[1]], s=25, color=INK, marker="^")
        top.set_xlim(centre[0] - CLOSEUP_HALF_M, centre[0] + CLOSEUP_HALF_M)
        top.set_ylim(centre[1] - CLOSEUP_HALF_M, centre[1] + CLOSEUP_HALF_M)
        top.set_xticks([])
        top.set_yticks([])
        street = figure.add_axes([0.42, 0.08, 0.56, 0.76])
        style_axis(street)
        street.imshow(crop, aspect="auto", interpolation="bilinear")
        street.set_xticks([])
        street.set_yticks([])
        label = "north" if item["side"] == "left" else "south"
        feet = item["gap_to_crosswalk_m"] / 0.3048
        figure.text(0.03, 0.92, f"Daylighting #{rank}  ·  {label} side, {item['gap_to_crosswalk_m']:.1f} m ({feet:.0f} ft) before the crosswalk", color=INK, fontsize=18, fontweight="bold")
        figure.text(0.03, 0.875, f"CVC 22500(n): no parking within {item['limit_m']:.1f} m of the approach side  ·  red bracket = 20 ft zone, red outline = vehicle  ·  right: sensor camera, frame {frame_index}", color=MUTED, fontsize=11)
        target = result / f"legalpass_daylight_{rank}.png"
        figure.savefig(target, dpi=110, facecolor=BACKGROUND)
        plt.close(figure)
        images.append({**item, "frame": frame_index, "image": str(target.relative_to(ROOT))})
    return images


def share(mask, valid):
    if valid.sum() == 0:
        return None
    return round(100 * float((mask & valid).sum() / valid.sum()), 1)


def summary(path, stations, cars, crosswalks, violations, passes, zones, geo, closeups):
    valid = ~stations["in_intersection"].to_numpy()
    category = stations["category"].to_numpy()
    width = stations["clear_width_m"].to_numpy()
    lanes = stations["lanes_by_width"].to_numpy()[valid]
    own = width >= stations["needed_cyclist_door_only_m"].to_numpy()
    stats = {
        "street_length_m": round(path.length, 1),
        "measured_length_m": round(float(valid.sum() * STEP), 1),
        "intersection_zones_m": [[round(a, 1), round(b, 1)] for a, b in zones],
        "osm_crossing_stations_m": geo.crossings_station,
        "thresholds_m": {"cyclist_in_door_zone": CAR_WIDTH_M + PASSING_M + BIKE_M, "one_door_zone": CAR_WIDTH_M + PASSING_M + BIKE_M + DOOR_M, "both_door_zones": CAR_WIDTH_M + PASSING_M + BIKE_M + 2 * DOOR_M},
        "pass_classes_pct_of_length": {name: share(category == index, valid) for index, name in enumerate(CLASS_NAMES)},
        "pct_pass_if_cyclist_only_avoids_own_door_zone": share(own, valid),
        "left_side_option_note": "door zones count on both sides, so riding near the left curb needs the same width; it only helps where the left side has no parking",
        "pct_left_side_option_outside_door_zone": share((width >= CAR_WIDTH_M + PASSING_M + BIKE_M + DOOR_M * stations["left_parked"].to_numpy()), valid),
        "clear_width_m": {"median": round(float(np.median(width[valid])), 2), "p10": round(float(np.percentile(width[valid], 10)), 2), "min": round(float(width[valid].min()), 2), "max": round(float(width[valid].max()), 2)},
        "curb_to_curb_median_m": round(float(np.median((stations["left_edge_m"] + stations["right_edge_m"])[valid & ~stations["left_parked"].to_numpy() & ~stations["right_parked"].to_numpy()])) if (valid & ~stations["left_parked"].to_numpy() & ~stations["right_parked"].to_numpy()).any() else float("nan"), 2),
        "parking_pct_of_length": {"north": share(stations["left_parked"].to_numpy(), valid), "south": share(stations["right_parked"].to_numpy(), valid)},
        "lanes_by_width": {"osm": OSM_LANES, "lane_width_assumed_m": LANE_M, "pct_length": {str(value): round(100 * float((lanes == value).mean()), 1) for value in sorted(set(lanes.tolist()))}},
        "parked_vehicles": {"total": len(cars), "north": sum(1 for car in cars if car["side"] == "left"), "south": sum(1 for car in cars if car["side"] == "right"), "large": sum(1 for car in cars if car["large"])},
        "crosswalks": crosswalks["crosswalks"],
        "paint_runs_m": crosswalks["paint_runs"],
        "daylighting_violation_candidates": violations,
        "daylighting_closeups": closeups,
        "close_pass": {"rule": f"car/large track within {CLOSE_ALONG_M} m along and edge gap < {PASSING_M} m (centroid gap - {CAR_HALF_M} - {BIKE_HALF_M})", "cyclists": passes},
    }
    return stats


if __name__ == "__main__":
    main()
