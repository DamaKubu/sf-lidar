import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import pandas as pd
from ouster.sdk import core, open_source
from scipy import ndimage
from scipy.spatial import cKDTree

import extract_movement
from extract_movement import (
    DBSCAN_EPS, DBSCAN_MIN_POINTS, GROUND_CLEARANCE_M, SENSOR_HEIGHT_M, classify, count_occupancy, find_dynamic,
    frame_points, track, voxel_keys,
)
from legal_pass import (
    BIKE_M, CAR_WIDTH_M, CLASS_NAMES, DOOR_M, PASSING_M, erase_moving, find_crosswalks, moving_tracks, outside_zones,
    painted_zones, parked_vehicles, road_level, robust_curb, station_table, vehicle_cells,
)
from sidewalk_squeeze import (
    CELL, MAX_OFFSET, STEP, Grid, Trajectory, clear_width, find_sidewalk, in_zones, intersection_zones, obstacle_cells,
    rolling_median, SMOOTH_WIDTH_M,
)
from settings import DATA_DIR

ROOT = DATA_DIR
OUT_DIR = ROOT / "out"
RESULT_DIR = OUT_DIR / "streets" / "rideability"
LANE_PROFILE_DIR = RESULT_DIR
STREETS = {
    "chinatown": {"label": "Jackson St, Chinatown", "slam": "out/chinatown/chinatown_slam.osf"},
    "brake_lights": {"label": "Gough St", "slam": "out/brake_lights/brake_lights_slam.osf"},
    "embarcadero": {"label": "The Embarcadero", "slam": "out/embarcadero/embarcadero_slam.osf"},
    "traffic_cops": {"label": "Traffic-cop intersection (location unknown)", "slam": "out/traffic_cops/traffic_cops_slam.osf"},
}
SPEED_WINDOW_S = 0.6
MIN_WINDOW_POINTS = 4
VEHICLE_MIN_DURATION_S = 1.0
VEHICLE_MIN_PATH_M = 3.0
WALK_MAX_MPS = 3.0
WIDE_ACROSS_M = 1.3
FOLLOW_MIN_MPS = 2.5
MERGE_GAP_S = 1.5
MERGE_DISTANCE_M = 3.0
EGO_SMOOTH_S = 1.0
EGO_HALF_M = 0.95
PERSON_HALF_M = 0.3
BIKE_HALF_M = 0.375
CAR_HALF_M = 0.95
BESIDE_ALONG_M = 4.0
ROADWAY_MARGIN_M = 0.2
BOOT = 2000
BOOT_BLOCK_M = 10.0
SIDEWALK_GOAL_M = 1.8
SIDEWALK_MIN_M = 1.2
ADA_PASS_M = 0.915
CANOPY_HEIGHT_M = 2.5
CANOPY_RADIUS_M = 1.5
CANOPY_MIN_M2 = 3.0
POLE_FOOTPRINT_M = 0.6
LOW_HEIGHT_M = 1.3
LOW_WIDE_HEIGHT_M = 1.6
SMALL_FOOTPRINT_M = 1.2
TALL_LIMIT_M = 8.0
RAMP_LOW_M = 0.03
RAMP_HIGH_M = 0.10
STEEP_REACH_CELLS = 2
RAMP_MIN_CELLS = 8
RAMP_MAX_EXTENT_M = 5.0
PAD_WARMTH = 0.05
PAD_VALUE = 0.25
PAD_MIN_M2 = 0.25
PAD_MAX_EXTENT_M = 2.5
PAD_MAX_ASPECT = 3.0
RAMP_GENTLE_M = 0.06
CORNER_BEFORE_M = 6.0
CORNER_AFTER_M = 8.0
CORNER_INNER_M = 1.5
CORNER_OUTER_M = 6.0
CORNER_MIN_COVER = 0.5
KERB_MIN_STEEP_M = 2.0
STEP_NEAR_M = 0.3
STEP_FAR_M = 0.8
DRIVEWAY_STEP_M = 0.05
KERB_STEP_M = 0.10
DRIVEWAY_MIN_M = 2.0
DRIVEWAY_MAX_M = 9.0
SLOPE_LIMIT = 0.02
LANE_BIN_M = 0.25
LANE_PEAK_FACTOR = 3.0
LANE_PEAK_MIN = 0.06
YELLOW_MARGIN = 0.06
STILL_WIDTH = 1920
STILL_HEIGHT = 1080
STILL_FOV_DEG = 70.0
STILL_EYE_M = 4.5
STILL_LOOK_M = 30.0
STILL_PERSON_CLEAR_M = 1.6
STILL_GROUND_KEEP_M = 0.15
FACADE_MARGIN_M = 0.5


def main():
    parser = argparse.ArgumentParser(description="Who is this street for: traffic speed, room to pass, sidewalk access per Rev8 recording.")
    parser.add_argument("stage", choices=["detect", "analyse", "still", "all"])
    parser.add_argument("names", nargs="+")
    parser.add_argument("--dynamic-ratio", type=float, default=None, help="override extract_movement.DYNAMIC_RATIO (sensitivity run)")
    parser.add_argument("--tag", default="", help="suffix for the result folder of a sensitivity run")
    args = parser.parse_args()
    if args.dynamic_ratio is not None:
        extract_movement.DYNAMIC_RATIO = args.dynamic_ratio
    for name in args.names:
        target = RESULT_DIR / (name + args.tag)
        target.mkdir(parents=True, exist_ok=True)
        if args.stage in ("detect", "all"):
            detect(name, target)
        if args.stage in ("analyse", "all"):
            analyse(name, target)
        if args.stage in ("still", "all"):
            still(name, target)


def detect(name, target):
    source = open_source(str(ROOT / STREETS[name]["slam"]))
    count = len(source)
    lut = core.XYZLut(source[0][0].sensor_info)
    poses = np.load(OUT_DIR / name / "poses.npy")
    times = np.load(OUT_DIR / name / "times.npy")
    occupied = count_occupancy(source, count, lut)
    dynamic_keys = find_dynamic(occupied, poses)
    print(name, "dynamic voxels", len(dynamic_keys), flush=True)
    detections = []
    for index in range(count):
        xyz, _ = frame_points(source[index][0], lut, 1.0)
        keys = voxel_keys(xyz)
        mask = np.isin(keys, dynamic_keys) & (xyz[:, 2] > poses[index, 2, 3] - SENSOR_HEIGHT_M + GROUND_CLEARANCE_M)
        detections.append(clusters_with_extent(xyz[mask], poses[index, :3, 3]))
        if index % 100 == 0:
            print(name, "frame", index, len(detections[-1]), flush=True)
    tracks = track(detections)
    rows = []
    for new_id, item in enumerate(sorted(tracks, key=lambda entry: entry["points"][0][0])):
        names = [entry[1]["class"] for entry in item["points"]]
        label = max(set(names), key=names.count)
        for index, entry in item["points"]:
            rows.append({
                "track_id": new_id, "frame": index, "t": round(float(times[index]), 3),
                "x": round(float(entry["centre"][0]), 3), "y": round(float(entry["centre"][1]), 3), "z": round(float(entry["centre"][2]), 3),
                "class": label, "n_points": entry["n_points"], "major_m": entry["major"], "minor_m": entry["minor"],
                "axis_deg": entry["axis_deg"], "height_m": entry["height"], "range_m": entry["range"],
            })
    pd.DataFrame(rows).to_csv(target / "tracks_extent.csv", index=False)
    print(name, "tracks", len(tracks), flush=True)


def clusters_with_extent(xyz, sensor):
    if len(xyz) < DBSCAN_MIN_POINTS:
        return []
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz)
    labels = np.asarray(cloud.cluster_dbscan(DBSCAN_EPS, DBSCAN_MIN_POINTS))
    objects = []
    for label in range(labels.max() + 1):
        points = xyz[labels == label]
        kind = classify(points)
        if kind is None:
            continue
        flat = points[:, :2] - points[:, :2].mean(axis=0)
        values, vectors = np.linalg.eigh(np.cov(flat.T))
        major_axis = vectors[:, 1]
        minor_axis = vectors[:, 0]
        major = np.ptp(flat @ major_axis)
        minor = np.ptp(flat @ minor_axis)
        objects.append({
            "centre": points.mean(axis=0), "class": kind, "n_points": int(len(points)),
            "major": round(float(major), 2), "minor": round(float(minor), 2),
            "axis_deg": round(float(np.degrees(np.arctan2(major_axis[1], major_axis[0]))), 1),
            "height": round(float(np.ptp(points[:, 2])), 2),
            "range": round(float(np.min(np.linalg.norm(points[:, :2] - sensor[:2], axis=1))), 2),
        })
    return objects


def analyse(name, target):
    poses = np.load(OUT_DIR / name / "poses.npy")
    times = np.load(OUT_DIR / name / "times.npy")
    duration = float(times[-1] - times[0])
    detections = pd.read_csv(target / "tracks_extent.csv")
    ego = ego_profile(poses, times)
    ego.to_csv(target / "ego_speed.csv", index=False)
    path = Trajectory(poses)
    objects = object_table(detections, ego, path)
    objects = merge_fragments(objects)
    objects.to_csv(target / "objects.csv", index=False)

    cloud = o3d.io.read_point_cloud(str(OUT_DIR / name / "map.ply"))
    xyz = np.asarray(cloud.points)
    rgb = np.asarray(cloud.colors)
    del cloud
    stats = {"street": STREETS[name]["label"], "recording": name, "duration_s": round(duration, 1), "driven_m": round(path.length, 1)}
    stats["ego"] = ego_summary(ego)
    stats["traffic"] = traffic_summary(objects, duration, ego)

    s, d, h = path.local(xyz)
    keep = (np.abs(d) < MAX_OFFSET) & (s >= 0) & (s <= path.length) & (h > -4.0) & (h < TALL_LIMIT_M)
    s, d, h, colour = s[keep], d[keep], h[keep], rgb[keep]
    del xyz, rgb
    grid = Grid(path.length)
    ground = grid.lowest(s, d, h)
    sides = {}
    for sign, side_name in ((1, "left"), (-1, "right")):
        sides[side_name] = find_sidewalk(grid, ground, sign)
    found = {side_name: int(np.isfinite(side["curb"]).sum()) for side_name, side in sides.items()}
    stats["curb_rows_found"] = found
    if min(found.values()) < 20:
        stats["geometry"] = "not enough kerb found on both sides for street geometry"
        (target / "stats.json").write_text(json.dumps(stats, indent=2, default=to_json))
        street_rows(name, stats, None, None, None, target)
        print(json.dumps(stats, indent=2, default=to_json))
        return

    curb_zones = intersection_zones(sides, path.length)
    road = road_level(grid, ground)
    curbs = {side_name: robust_curb(side["curb"]) for side_name, side in sides.items()}
    row, col = grid.index(s, d)
    above = h - road[row]
    low = above < 4.0
    occupied, height = vehicle_cells(grid, row[low], col[low], d[low], above[low], curbs)
    moving = moving_tracks(legal_classes(detections, objects), path)
    erase_moving(grid, occupied, moving)
    cars = parked_vehicles(grid, occupied, height, curbs)
    crosswalks = find_crosswalks(grid, row, col, d, above, colour, curbs, curb_zones)
    zones = painted_zones(curb_zones, crosswalks["crosswalks"])
    cars, stopped = outside_zones(cars, zones)
    stations = station_table(grid, cars, curbs, zones, crosswalks["fraction"])
    per_step = int(STEP / CELL)
    stations["curb_to_curb_m"] = [float(np.mean(curbs["left"][start:start + per_step] + curbs["right"][start:start + per_step])) for start in range(0, grid.rows - per_step + 1, per_step)]
    stats["geometry"] = geometry_summary(stations, cars, curbs, zones, path)
    global LANE_PROFILE_DIR
    LANE_PROFILE_DIR = target
    stats["lanes"] = lane_estimate(grid, row, col, d, above, colour, curbs, zones, cars, objects, path)

    peds = detections[detections["track_id"].isin(objects.loc[objects["kind"] == "pedestrian", "track_id"])]
    ped_s, ped_d, _ = path.local(peds[["x", "y", "z"]].to_numpy()) if len(peds) else (np.array([]), np.array([]), None)
    blocked = obstacle_cells(grid, s, d, h, sides, ped_s, ped_d)
    crossing = in_zones(grid.station, zones)
    for side in sides.values():
        side["raw_width"] = clear_width(grid, blocked, side)
        side["raw_width"][crossing] = np.nan
        side["width"] = rolling_median(side["raw_width"], int(SMOOTH_WIDTH_M / CELL))
    sidewalk = sidewalk_table(grid, sides, curbs)
    sidewalk.to_csv(target / "sidewalk_width.csv", index=False)
    stats["sidewalk"] = sidewalk_summary(sidewalk)
    obstacles = obstacle_types(grid, s, d, h, sides, blocked)
    obstacles.to_csv(target / "sidewalk_obstacles.csv", index=False)
    stats["obstacles"] = obstacle_summary(obstacles)
    tilt = map_tilt(grid, ground, road, curbs)
    corners = kerb_ramps(grid, ground, road, sides, curbs, zones, ground_colour(grid, row, col, h, ground, colour))
    corners.to_csv(target / "corners.csv", index=False)
    stats["kerb_ramps"] = ramp_summary(corners)
    driveways, slopes = driveway_slopes(grid, ground, road, sides, curbs, zones, tilt)
    driveways.to_csv(target / "driveways.csv", index=False)
    stats["driveways_and_cross_slope"] = slopes
    stats["map_tilt_cross_slope"] = round(tilt, 4)
    stations.to_csv(target / "room_to_pass.csv", index=False)
    passes = passing_distances(detections, objects, path, curbs, grid, zones, ego)
    passes.to_csv(target / "passing.csv", index=False)
    stats["passing"] = passing_summary(passes)
    blocks = block_series(stations, sidewalk, zones, ego, objects, path)
    blocks.to_csv(target / "blocks.csv", index=False)
    stats["vehicles_in_intersections_excluded"] = len(stopped)
    (target / "stats.json").write_text(json.dumps(stats, indent=2, default=to_json))
    street_rows(name, stats, stations, sidewalk, blocks, target)
    print(json.dumps(stats, indent=2, default=to_json))


def to_json(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return str(value)


def ego_profile(poses, times):
    xy = poses[:, :2, 3]
    step = float(np.median(np.diff(times)))
    window = max(int(round(EGO_SMOOTH_S / step)), 1)
    smooth = ndimage.uniform_filter1d(xy, window, axis=0, mode="nearest")
    velocity = np.gradient(smooth, times, axis=0)
    speed = np.linalg.norm(velocity, axis=1)
    heading = np.degrees(np.arctan2(velocity[:, 1], velocity[:, 0]))
    travelled = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    return pd.DataFrame({"frame": np.arange(len(times)), "t": times, "x": xy[:, 0], "y": xy[:, 1], "speed_mps": speed, "speed_kmh": speed * 3.6, "heading_deg": heading, "travelled_m": travelled})


def ego_summary(ego):
    speed = ego["speed_kmh"].to_numpy()
    moving = speed > 2.0
    result = {
        "median_kmh_all": round(float(np.median(speed)), 1),
        "share_time_stopped_pct": round(100 * float((speed < 2.0).mean()), 1),
        "max_kmh": round(float(speed.max()), 1),
    }
    if moving.any():
        result["median_kmh_while_moving"] = round(float(np.median(speed[moving])), 1)
        result["p85_kmh_while_moving"] = round(float(np.percentile(speed[moving], 85)), 1)
    return result


def window_speeds(t, xy):
    speeds = []
    for index in range(len(t)):
        near = np.abs(t - t[index]) <= SPEED_WINDOW_S
        if near.sum() < MIN_WINDOW_POINTS:
            continue
        span = t[near] - t[near].mean()
        if np.ptp(span) < SPEED_WINDOW_S:
            continue
        vx = np.polyfit(span, xy[near, 0], 1)[0]
        vy = np.polyfit(span, xy[near, 1], 1)[0]
        speeds.append(np.hypot(vx, vy))
    return np.array(speeds)


def object_table(detections, ego, path):
    rows = []
    ego_xy = ego[["x", "y"]].to_numpy()
    ego_speed = ego["speed_mps"].to_numpy()
    for track_id, group in detections.groupby("track_id"):
        group = group.sort_values("t")
        t = group["t"].to_numpy()
        xy = group[["x", "y"]].to_numpy()
        frames = group["frame"].to_numpy()
        displacement = xy[-1] - xy[0]
        heading = np.arctan2(displacement[1], displacement[0])
        speeds = window_speeds(t, xy)
        overall = float(np.linalg.norm(displacement) / max(t[-1] - t[0], 1e-3))
        relative = (np.radians(group["axis_deg"].to_numpy()) - heading) % np.pi
        aligned = (relative < np.pi / 4) | (relative > 3 * np.pi / 4)
        across = np.where(aligned, group["minor_m"].to_numpy(), group["major_m"].to_numpy())
        along = np.where(aligned, group["major_m"].to_numpy(), group["minor_m"].to_numpy())
        gap = np.linalg.norm(xy - ego_xy[frames], axis=1)
        ego_move = ego_speed[frames]
        _, nearest = path.tree.query(np.median(xy, axis=0))
        same_way = float(np.dot(displacement / max(np.linalg.norm(displacement), 1e-6), path.tangent[nearest]))
        typical = float(np.median(speeds)) if len(speeds) else overall
        rows.append({
            "track_id": int(track_id), "class_raw": group["class"].iloc[0], "t_start": round(float(t[0]), 2), "t_end": round(float(t[-1]), 2),
            "duration_s": round(float(t[-1] - t[0]), 2), "frames": int(len(t)), "path_m": round(float(np.linalg.norm(displacement)), 2),
            "speed_median_kmh": round(3.6 * typical, 1), "speed_p90_kmh": round(3.6 * float(np.percentile(speeds, 90)), 1) if len(speeds) else round(3.6 * overall, 1),
            "speed_overall_kmh": round(3.6 * overall, 1), "speed_windows": int(len(speeds)),
            "across_m": round(float(np.median(across)), 2), "along_m": round(float(np.median(along)), 2), "height_m": round(float(np.median(group["height_m"])), 2),
            "n_points_median": int(group["n_points"].median()), "range_min_m": round(float(group["range_m"].min()), 1), "range_median_m": round(float(group["range_m"].median()), 1),
            "gap_to_ego_median_m": round(float(np.median(gap)), 1), "ego_speed_kmh_during": round(3.6 * float(np.median(ego_move)), 1),
            "heading_deg": round(float(np.degrees(heading)), 1), "same_way_as_ego": round(same_way, 2),
            "x_mid": round(float(np.median(xy[:, 0])), 2), "y_mid": round(float(np.median(xy[:, 1])), 2),
            "x_start": round(float(xy[0, 0]), 2), "y_start": round(float(xy[0, 1]), 2), "x_end": round(float(xy[-1, 0]), 2), "y_end": round(float(xy[-1, 1]), 2),
        })
    table = pd.DataFrame(rows)
    if len(table) == 0:
        return table
    table["lead_vehicle_suspect"] = (
        (table["ego_speed_kmh_during"] > 8) & (table["same_way_as_ego"] > 0.8)
        & (np.abs(table["speed_median_kmh"] - table["ego_speed_kmh_during"]) < 0.35 * table["ego_speed_kmh_during"])
    )
    table["kind"] = [refine(row) for row in table.to_dict("records")]
    return table


def refine(row):
    raw = row["class_raw"]
    speed = row["speed_median_kmh"] / 3.6
    if raw in ("car", "large"):
        return raw
    if row["across_m"] >= WIDE_ACROSS_M:
        return "car"
    if row["lead_vehicle_suspect"] and speed > FOLLOW_MIN_MPS:
        return "car"
    if raw == "pedestrian" and speed > WALK_MAX_MPS:
        return "cyclist"
    return raw


def merge_fragments(table):
    if len(table) == 0:
        return table
    table = table.sort_values("t_start").reset_index(drop=True)
    table["object_id"] = -1
    ends = {}
    next_id = 0
    for index, row in table.iterrows():
        best = None
        for other, end in ends.items():
            if end["kind"] != row["kind"]:
                continue
            gap = row["t_start"] - end["t_end"]
            if gap < 0 or gap > MERGE_GAP_S:
                continue
            if np.hypot(row["x_start"] - end["x"], row["y_start"] - end["y"]) > MERGE_DISTANCE_M + row["speed_median_kmh"] / 3.6 * gap:
                continue
            best = other
        if best is None:
            best = next_id
            next_id += 1
        table.loc[index, "object_id"] = best
        ends[best] = {"kind": row["kind"], "t_end": row["t_end"], "x": row["x_end"], "y": row["y_end"]}
    return table


def bootstrap(values, statistic, seed=0):
    values = np.asarray(values, dtype=float)
    if len(values) < 3:
        return None
    rng = np.random.default_rng(seed)
    draws = [statistic(values[rng.integers(0, len(values), len(values))]) for _ in range(BOOT)]
    return [round(float(np.percentile(draws, 2.5)), 1), round(float(np.percentile(draws, 97.5)), 1)]


def p85(values):
    return np.percentile(values, 85)


def traffic_summary(objects, duration, ego):
    minutes = duration / 60.0
    result = {"tracks_by_kind": {}, "objects_by_kind_after_merging_fragments": {}, "per_minute": {}}
    if len(objects) == 0:
        return result
    for kind, group in objects.groupby("kind"):
        result["tracks_by_kind"][kind] = int(len(group))
        result["objects_by_kind_after_merging_fragments"][kind] = int(group["object_id"].nunique())
        result["per_minute"][kind] = round(group["object_id"].nunique() / minutes, 1)
    vehicles = objects[objects["kind"].isin(["car", "large"]) & (objects["duration_s"] >= VEHICLE_MIN_DURATION_S) & (objects["path_m"] >= VEHICLE_MIN_PATH_M)]
    per_object = vehicles.sort_values("duration_s", ascending=False).drop_duplicates("object_id")
    speeds = per_object["speed_median_kmh"].to_numpy()
    result["vehicle_speed"] = {
        "rule": f"car/large tracks >= {VEHICLE_MIN_DURATION_S} s and >= {VEHICLE_MIN_PATH_M} m, one (longest) track per merged object, median of {2 * SPEED_WINDOW_S:.1f} s window speeds per track",
        "count": int(len(speeds)),
    }
    if len(speeds):
        result["vehicle_speed"].update({
            "median_kmh": round(float(np.median(speeds)), 1), "median_ci95": bootstrap(speeds, np.median),
            "p85_kmh": round(float(np.percentile(speeds, 85)), 1), "p85_ci95": bootstrap(speeds, p85),
            "max_kmh": round(float(speeds.max()), 1),
            "max_window_kmh": round(float(per_object["speed_p90_kmh"].max()), 1),
            "same_direction_as_ego": int((per_object["same_way_as_ego"] > 0.5).sum()),
            "opposite_direction": int((per_object["same_way_as_ego"] < -0.5).sum()),
            "crossing": int((np.abs(per_object["same_way_as_ego"]) <= 0.5).sum()),
            "lead_vehicle_suspects": int(per_object["lead_vehicle_suspect"].sum()),
            "median_range_m": round(float(per_object["range_median_m"].median()), 1),
            "seen_while_ego_stopped": int((per_object["ego_speed_kmh_during"] < 2).sum()),
        })
        others = per_object[~per_object["lead_vehicle_suspect"]]["speed_median_kmh"].to_numpy()
        result["vehicle_speed"]["excluding_moving_with_ego"] = {"count": int(len(others)), "median_kmh": round(float(np.median(others)), 1) if len(others) else None,
            "median_ci95": bootstrap(others, np.median), "p85_kmh": round(float(np.percentile(others, 85)), 1) if len(others) else None, "max_kmh": round(float(others.max()), 1) if len(others) else None}
        moving = speeds[per_object["ego_speed_kmh_during"].to_numpy() >= 2]
        stopped = speeds[per_object["ego_speed_kmh_during"].to_numpy() < 2]
        result["vehicle_speed"]["median_kmh_ego_moving"] = round(float(np.median(moving)), 1) if len(moving) else None
        result["vehicle_speed"]["median_kmh_ego_stopped"] = round(float(np.median(stopped)), 1) if len(stopped) else None
    return result


def legal_classes(detections, objects):
    kinds = dict(zip(objects["track_id"], objects["kind"]))
    frame = detections.copy()
    frame["class"] = frame["track_id"].map(kinds)
    return frame


def geometry_summary(stations, cars, curbs, zones, path):
    valid = ~stations["in_intersection"].to_numpy()
    category = stations["category"].to_numpy()
    both_curbs = stations["curb_to_curb_m"].to_numpy()
    left_parked = stations["left_parked"].to_numpy()
    right_parked = stations["right_parked"].to_numpy()
    width = stations["clear_width_m"].to_numpy()
    result = {
        "measured_length_m": round(float(valid.sum() * STEP), 1),
        "intersection_zones_m": [[round(a, 1), round(b, 1)] for a, b in zones],
        "curb_to_curb_median_m": round(float(np.median(both_curbs[valid])), 2) if valid.any() else None,
        "curb_to_curb_p10_p90_m": [round(float(np.percentile(both_curbs[valid], 10)), 2), round(float(np.percentile(both_curbs[valid], 90)), 2)] if valid.any() else None,
        "clear_between_parked_median_m": round(float(np.median(width[valid])), 2) if valid.any() else None,
        "parking_pct_of_length": {"left": share(left_parked, valid), "right": share(right_parked, valid)},
        "parked_vehicles": len(cars),
        "parking_lane_depth_median_m": {},
        "room_to_pass_pct": {},
        "room_to_pass_ci95": {},
        "thresholds_m": {"cyclist_in_door_zone": CAR_WIDTH_M + PASSING_M + BIKE_M, "one_door_zone": CAR_WIDTH_M + PASSING_M + BIKE_M + DOOR_M, "both": CAR_WIDTH_M + PASSING_M + BIKE_M + 2 * DOOR_M},
    }
    for side in ("left", "right"):
        depths = [car["curb_m"] - car["inner_m"] for car in cars if car["side"] == side]
        result["parking_lane_depth_median_m"][side] = round(float(np.median(depths)), 2) if depths else None
    chunks = (stations["s"].to_numpy() // BOOT_BLOCK_M).astype(int)
    for index, label in enumerate(CLASS_NAMES):
        result["room_to_pass_pct"][label] = share(category == index, valid)
        result["room_to_pass_ci95"][label] = block_bootstrap(category == index, valid, chunks)
    return result


def share(mask, valid):
    if valid.sum() == 0:
        return None
    return round(100 * float((mask & valid).sum() / valid.sum()), 1)


def block_bootstrap(mask, valid, chunks, seed=0):
    ids = np.unique(chunks[valid])
    if len(ids) < 3:
        return None
    hits = np.array([(mask & valid & (chunks == chunk)).sum() for chunk in ids], dtype=float)
    totals = np.array([(valid & (chunks == chunk)).sum() for chunk in ids], dtype=float)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(BOOT):
        pick = rng.integers(0, len(ids), len(ids))
        draws.append(100 * hits[pick].sum() / max(totals[pick].sum(), 1))
    return [round(float(np.percentile(draws, 2.5)), 1), round(float(np.percentile(draws, 97.5)), 1)]


def lane_estimate(grid, row, col, d, above, colour, curbs, zones, cars, objects, path):
    curb = np.where(d > 0, curbs["left"][row], curbs["right"][row])
    station = grid.station[row]
    surface = (np.abs(above) < 0.12) & (np.abs(d) < curb - 0.3) & ~in_zones(station, zones)
    brightness = colour[surface].mean(axis=1)
    threshold = np.percentile(brightness, 96)
    offsets = d[surface]
    bright = brightness > threshold
    yellow = (colour[surface][:, 0] + colour[surface][:, 1]) / 2 - colour[surface][:, 2] > YELLOW_MARGIN
    bins = np.arange(-MAX_OFFSET, MAX_OFFSET + LANE_BIN_M, LANE_BIN_M)
    total, _ = np.histogram(offsets, bins)
    lit, _ = np.histogram(offsets[bright], bins)
    lit_yellow, _ = np.histogram(offsets[bright & yellow], bins)
    fraction = lit / np.maximum(total, 1)
    pd.DataFrame({"offset_m": (bins[:-1] + bins[1:]) / 2, "ground_points": total, "bright_points": lit, "bright_yellow": lit_yellow, "bright_share": fraction}).to_csv(LANE_PROFILE_DIR / "lane_profile.csv", index=False)
    enough = total > 200
    base = np.median(fraction[enough]) if enough.any() else 0.0
    peak = enough & (fraction > max(LANE_PEAK_FACTOR * base, LANE_PEAK_MIN))
    centres = (bins[:-1] + bins[1:]) / 2
    lines = []
    start = None
    for index, value in enumerate(np.append(peak, False)):
        if value and start is None:
            start = index
        if not value and start is not None:
            span = slice(start, index)
            weight = fraction[span]
            lines.append({
                "offset_m": round(float(np.sum(centres[span] * weight) / weight.sum()), 2),
                "bright_share": round(float(weight.max()), 3),
                "yellow": bool(lit_yellow[span].sum() > 0.5 * lit[span].sum()),
            })
            start = None
    left_curb = float(np.median(curbs["left"]))
    right_curb = float(np.median(curbs["right"]))
    edges = [-right_curb] + [line["offset_m"] for line in lines if -right_curb + 0.5 < line["offset_m"] < left_curb - 0.5] + [left_curb]
    gaps = [round(b - a, 2) for a, b in zip(edges[:-1], edges[1:])]
    vehicles = objects[objects["kind"].isin(["car", "large"]) & (objects["path_m"] >= VEHICLE_MIN_PATH_M)]
    directions = "unknown"
    if len(vehicles):
        _, lateral, _ = path.local(np.column_stack([vehicles["x_mid"], vehicles["y_mid"], np.zeros(len(vehicles))]))
        along_street = vehicles[np.abs(lateral) < min(left_curb, right_curb) + 2]
        with_us = int((along_street["same_way_as_ego"] > 0.7).sum())
        against = int((along_street["same_way_as_ego"] < -0.7).sum())
        directions = {"vehicles_same_way_as_ego": with_us, "vehicles_opposite": against,
            "moving_vehicle_offsets_m": sorted(round(float(value), 1) for value in lateral[np.abs(lateral) < min(left_curb, right_curb) + 2])}
    return {
        "method": "bright road paint (top 4% RGB brightness) by lateral offset over all mid-block rows; peaks = painted lines",
        "painted_lines": lines, "edge_and_line_offsets_m": [round(value, 2) for value in edges], "spaces_between_m": gaps,
        "yellow_line_present": any(line["yellow"] for line in lines), "traffic_directions_seen": directions,
    }


def sidewalk_table(grid, sides, curbs):
    per_step = int(STEP / CELL)
    rows = []
    for start in range(0, grid.rows - per_step + 1, per_step):
        record = {"s": round(float(grid.station[start] - CELL / 2 + STEP / 2), 2)}
        for name, side in sides.items():
            curb = side["curb"][start]
            facade = side["facade"][start]
            record[name + "_curb_m"] = round(float(curb), 2) if np.isfinite(curb) else np.nan
            record[name + "_sidewalk_total_m"] = round(float(facade - curb), 2) if np.isfinite(curb) and np.isfinite(facade) else np.nan
            record[name + "_clear_m"] = round(float(side["width"][start]), 2) if np.isfinite(side["width"][start]) else np.nan
        rows.append(record)
    return pd.DataFrame(rows)


def sidewalk_summary(table):
    result = {}
    chunks = (table["s"].to_numpy() // BOOT_BLOCK_M).astype(int)
    for name in ("left", "right"):
        width = table[name + "_clear_m"].to_numpy()
        valid = np.isfinite(width)
        if valid.sum() < 10:
            result[name] = {"measured_m": round(float(valid.sum() * STEP), 1)}
            continue
        result[name] = {
            "measured_m": round(float(valid.sum() * STEP), 1),
            "clear_min_m": round(float(np.nanmin(width)), 2), "clear_median_m": round(float(np.nanmedian(width)), 2),
            "total_median_m": round(float(np.nanmedian(table[name + "_sidewalk_total_m"])), 2),
            "pct_below_0_915": share(width < ADA_PASS_M, valid), "pct_below_1_2": share(width < SIDEWALK_MIN_M, valid),
            "pct_below_1_8": share(width < SIDEWALK_GOAL_M, valid),
            "pct_below_1_2_ci95": block_bootstrap(width < SIDEWALK_MIN_M, valid, chunks),
            "pct_below_1_8_ci95": block_bootstrap(width < SIDEWALK_GOAL_M, valid, chunks),
        }
    return result


def obstacle_types(grid, s, d, h, sides, blocked):
    row, col = grid.index(s, d)
    tallest = np.zeros((grid.rows, grid.cols))
    canopy = np.zeros((grid.rows, grid.cols), dtype=bool)
    for side in sides.values():
        level = side["level"][row]
        on_side = (np.sign(d) == side["sign"]) & np.isfinite(level)
        height = h - level
        mask = on_side & (height > 0.1) & (height < TALL_LIMIT_M)
        np.maximum.at(tallest, (row[mask], col[mask]), height[mask])
        high = on_side & (height > CANOPY_HEIGHT_M) & (height < TALL_LIMIT_M)
        canopy[row[high], col[high]] = True
    band = np.zeros_like(blocked)
    for side in sides.values():
        distance = side["sign"] * grid.offset
        for index in range(grid.rows):
            if np.isfinite(side["curb"][index]) and np.isfinite(side["facade"][index]):
                band[index] |= (distance > side["curb"][index]) & (distance < side["facade"][index])
    labels, count = ndimage.label(blocked & band, structure=np.ones((3, 3)))
    reach = int(CANOPY_RADIUS_M / CELL)
    records = []
    for number, piece in enumerate(ndimage.find_objects(labels)):
        cells = labels[piece] == number + 1
        rows = np.arange(piece[0].start, piece[0].stop)
        cols = np.arange(piece[1].start, piece[1].stop)
        along = len(rows) * CELL
        across = len(cols) * CELL
        top = float(tallest[piece][cells].max())
        around = canopy[max(piece[0].start - reach, 0):piece[0].stop + reach, max(piece[1].start - reach, 0):piece[1].stop + reach]
        canopy_m2 = float(around.sum() * CELL * CELL)
        footprint = max(along, across)
        side = "left" if grid.offset[cols].mean() > 0 else "right"
        if footprint <= POLE_FOOTPRINT_M and top >= CANOPY_HEIGHT_M and canopy_m2 >= CANOPY_MIN_M2:
            kind = "tree"
        elif footprint <= POLE_FOOTPRINT_M and top >= CANOPY_HEIGHT_M:
            kind = "pole / sign / light"
        elif footprint <= SMALL_FOOTPRINT_M and top < LOW_HEIGHT_M:
            kind = "bin / box / bollard / hydrant"
        elif footprint > SMALL_FOOTPRINT_M and top < LOW_WIDE_HEIGHT_M:
            kind = "low wide (furniture, planter, merchandise, stairs)"
        else:
            kind = "other (tall: kiosk, standing person, parked bike, tree pit)"
        records.append({
            "s_start": round(float(grid.station[rows[0]] - CELL / 2), 2), "s_end": round(float(grid.station[rows[-1]] + CELL / 2), 2), "side": side,
            "offset_from_path_m": round(float(np.abs(grid.offset[cols]).mean()), 2), "along_m": along, "across_m": across, "top_m": round(top, 2),
            "canopy_m2_near": round(canopy_m2, 1), "kind": kind,
            "clear_width_beside_m": round(float(np.nanmin(sides[side]["width"][rows])), 2) if np.isfinite(sides[side]["width"][rows]).any() else np.nan,
        })
    return pd.DataFrame(records)


def obstacle_summary(table):
    if len(table) == 0:
        return {}
    result = {}
    for kind, group in table.groupby("kind"):
        beside = group["clear_width_beside_m"]
        result[kind] = {"count": int(len(group)), "leaves_below_1_2_m": int((beside < SIDEWALK_MIN_M).sum()), "leaves_below_0_915_m": int((beside < ADA_PASS_M).sum())}
    return result


def map_tilt(grid, ground, road, curbs):
    slopes = []
    for index in range(0, grid.rows, 4):
        for name, sign in (("left", 1), ("right", -1)):
            reach = curbs[name][index] - 0.5
            if not np.isfinite(reach) or reach < 2.0:
                continue
            distance = sign * grid.offset
            mask = (distance > 0.5) & (distance < reach) & np.isfinite(ground[index])
            if mask.sum() < 6:
                continue
            slopes.append((name, np.polyfit(distance[mask], ground[index, mask], 1)[0]))
    left = [value for name, value in slopes if name == "left"]
    right = [value for name, value in slopes if name == "right"]
    if not left or not right:
        return 0.0
    return float((np.median(left) - np.median(right)) / 2)


def ground_colour(grid, row, col, h, ground, colour):
    near = np.abs(h - ground[row, col]) < 0.08
    sums = np.zeros((grid.rows, grid.cols, 3))
    counts = np.zeros((grid.rows, grid.cols))
    np.add.at(sums, (row[near], col[near]), colour[near])
    np.add.at(counts, (row[near], col[near]), 1)
    return (sums / np.maximum(counts, 1)[:, :, None]).astype(np.float32)


def tactile_pads(colour_grid):
    scale = np.percentile(colour_grid[colour_grid.sum(axis=2) > 0], 99)
    rgb = np.clip(colour_grid / max(scale, 1e-6), 0, 1)
    high = rgb.max(axis=2)
    warm = (rgb[:, :, 0] >= rgb[:, :, 1]) & (rgb[:, :, 1] >= rgb[:, :, 2]) & (rgb[:, :, 1] > 0.45 * rgb[:, :, 0])
    mask = warm & (rgb[:, :, 0] - rgb[:, :, 2] > PAD_WARMTH) & (high > PAD_VALUE)
    mask = ndimage.binary_closing(mask, structure=np.ones((2, 2)))
    labels, count = ndimage.label(mask)
    pads = np.zeros_like(mask)
    for number, piece in enumerate(ndimage.find_objects(labels)):
        blob = labels[piece] == number + 1
        area = blob.sum() * CELL * CELL
        along = (piece[0].stop - piece[0].start) * CELL
        across = (piece[1].stop - piece[1].start) * CELL
        if area < PAD_MIN_M2 or max(along, across) > PAD_MAX_EXTENT_M or max(along, across) > PAD_MAX_ASPECT * min(along, across):
            continue
        pads[piece] |= blob
    return pads


def kerb_step(grid, ground, sides, curbs, name, index):
    sign = sides[name]["sign"]
    curb = curbs[name][index]
    distance = sign * grid.offset
    outer = (distance > curb + STEP_NEAR_M) & (distance < curb + STEP_FAR_M)
    inner = (distance > curb - STEP_FAR_M) & (distance < curb - STEP_NEAR_M)
    up = ground[index, outer]
    down = ground[index, inner]
    if np.isfinite(up).sum() < 1 or np.isfinite(down).sum() < 1:
        return np.nan
    return float(np.nanmedian(up) - np.nanmedian(down))


def kerb_ramps(grid, ground, road, sides, curbs, zones, colour_grid):
    relative = ground - road[:, None]
    smooth = ndimage.generic_filter(np.nan_to_num(relative, nan=-9.0), np.median, size=3)
    smooth[~np.isfinite(relative)] = np.nan
    raised = np.nan_to_num(smooth, nan=-9) > RAMP_HIGH_M
    street = (np.nan_to_num(smooth, nan=9) < RAMP_LOW_M) & (np.nan_to_num(smooth, nan=9) > -0.15)
    middle = np.isfinite(smooth) & ~raised & ~street & (np.nan_to_num(smooth, nan=-9) > -0.15)
    middle = ndimage.binary_opening(middle, structure=np.ones((3, 3)))
    near_raised = ndimage.binary_dilation(raised, iterations=1)
    near_street = ndimage.binary_dilation(street, iterations=1)
    steep = raised & ndimage.binary_dilation(street, iterations=STEEP_REACH_CELLS)
    filled_height = np.nan_to_num(smooth, nan=0.0)
    local_step = ndimage.maximum_filter(filled_height, size=3) - ndimage.minimum_filter(filled_height, size=3)
    labels, count = ndimage.label(middle)
    ramp = np.zeros_like(middle)
    for number, piece in enumerate(ndimage.find_objects(labels)):
        blob = labels == number + 1
        extent = max(piece[0].stop - piece[0].start, piece[1].stop - piece[1].start) * CELL
        if blob.sum() < RAMP_MIN_CELLS or extent > RAMP_MAX_EXTENT_M:
            continue
        if np.median(local_step[blob]) > RAMP_GENTLE_M:
            continue
        if (blob & near_raised).any() and (blob & near_street).any():
            ramp |= blob
    pads = tactile_pads(colour_grid)
    np.savez_compressed(LANE_PROFILE_DIR / "corner_grids.npz", height=smooth, ramp=ramp, steep=steep, pads=pads, station=grid.station, offset=grid.offset, rgb=colour_grid)
    records = []
    for number, (low, high) in enumerate(zones):
        for end, edge in (("approach", low), ("departure", high)):
            for name, side in sides.items():
                curb = curbs[name]
                rows = np.where((grid.station > edge - CORNER_AFTER_M) & (grid.station < edge + CORNER_AFTER_M))[0]
                if len(rows) == 0:
                    continue
                if end == "approach":
                    rows = rows[grid.station[rows] > edge - CORNER_BEFORE_M]
                else:
                    rows = rows[grid.station[rows] < edge + CORNER_BEFORE_M]
                typical = float(np.nanmedian(curb))
                distance = side["sign"] * grid.offset
                cols = np.where((distance > typical - CORNER_INNER_M) & (distance < typical + CORNER_OUTER_M))[0]
                window = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
                cover = float(np.isfinite(smooth[window]).mean())
                steep_m = float(steep[window].sum() * CELL)
                ramp_labels, ramp_count = ndimage.label(ramp[window])
                ramp_area = float(ramp[window].sum() * CELL * CELL)
                _, pad_count = ndimage.label(pads[window])
                if cover < CORNER_MIN_COVER:
                    status = "not enough data"
                elif pad_count > 0:
                    status = "ramp (tactile warning pad seen)"
                elif ramp_count > 0:
                    status = "possible ramp (shape only)"
                elif steep_m >= KERB_MIN_STEEP_M:
                    status = "kerb, no ramp evidence"
                else:
                    status = "unclear"
                records.append({
                    "zone": number, "end": end, "side": name, "corner_s_m": round(float(edge), 1), "coverage": round(cover, 2),
                    "steep_kerb_m": round(steep_m, 1), "ramps": int(ramp_count), "ramp_area_m2": round(ramp_area, 2), "tactile_pads": int(pad_count), "status": status,
                })
    return pd.DataFrame(records)


def ramp_summary(corners):
    if len(corners) == 0:
        return {"corners_seen": 0}
    counts = corners["status"].value_counts().to_dict()
    return {"corners_examined": int(len(corners)), "status_counts": {key: int(value) for key, value in counts.items()},
        "method": f"0.25 m ground grid, 3x3 median; ramp = connected surface {RAMP_LOW_M}-{RAMP_HIGH_M} m above road, >= {RAMP_MIN_CELLS} cells after 0.75 m opening, touching both road and raised sidewalk; window {CORNER_BEFORE_M} m before to {CORNER_AFTER_M} m into each curb gap"}


def driveway_slopes(grid, ground, road, sides, curbs, zones, tilt):
    records = []
    slopes = {"left": [], "right": []}
    apron = {"left": [], "right": []}
    crossing = in_zones(grid.station, zones)
    for name, side in sides.items():
        steps = np.full(grid.rows, np.nan)
        for index in range(grid.rows):
            if crossing[index] or not np.isfinite(side["curb"][index]):
                continue
            steps[index] = kerb_step(grid, ground, sides, curbs, name, index)
        smooth = pd.Series(steps).rolling(4, center=True, min_periods=2).median().to_numpy()
        low = np.nan_to_num(smooth, nan=1.0) < DRIVEWAY_STEP_M
        labels, count = ndimage.label(low)
        cuts = np.zeros(grid.rows, dtype=bool)
        for piece in ndimage.find_objects(labels):
            length = (piece[0].stop - piece[0].start) * CELL
            around = smooth[max(piece[0].start - 12, 0):piece[0].stop + 12]
            if DRIVEWAY_MIN_M <= length <= DRIVEWAY_MAX_M and np.nanmedian(around) > DRIVEWAY_STEP_M and np.nanmax(around) > KERB_STEP_M:
                cuts[piece[0]] = True
                records.append({"side": name, "s_start": round(float(grid.station[piece[0].start]), 1), "s_end": round(float(grid.station[piece[0].stop - 1]), 1), "length_m": length})
        distance = side["sign"] * grid.offset
        for index in range(0, grid.rows, 2):
            curb = side["curb"][index]
            facade = side["facade"][index]
            if not (np.isfinite(curb) and np.isfinite(facade)) or facade - curb < 1.0 or crossing[index]:
                continue
            mask = (distance > curb + 0.3) & (distance < facade - 0.3) & np.isfinite(ground[index])
            if mask.sum() < 3:
                continue
            slope = np.polyfit(distance[mask], ground[index, mask], 1)[0] - side["sign"] * tilt
            if cuts[max(index - 4, 0):index + 5].any():
                apron[name].append(slope)
            else:
                slopes[name].append(slope)
    result = {"driveway_cuts": {name: int(sum(1 for record in records if record["side"] == name)) for name in sides},
        "note": "slope > 0 falls toward the street; corrected for map roll estimated from the two road halves (assumes a symmetric crown); SLAM map is not gravity-levelled, so treat as +-1 % at best"}
    if len(slopes["left"]) >= 5 and len(slopes["right"]) >= 5:
        result["mean_of_both_sidewalks_cross_slope_pct_roll_free"] = round(100 * float((np.median(slopes["left"]) + np.median(slopes["right"])) / 2), 2)
    result["roll_correction_applied_pct"] = round(100 * tilt, 2)
    for name in sides:
        values = np.array(slopes[name])
        if len(values) >= 5:
            result[name] = {"sidewalk_cross_slope_median_pct": round(100 * float(np.median(values)), 2),
                "pct_steeper_than_2pct": round(100 * float((np.abs(values) > SLOPE_LIMIT).mean()), 1), "samples": int(len(values))}
        values = np.array(apron[name])
        if len(values) >= 3:
            result[name + "_at_driveways"] = {"cross_slope_median_pct": round(100 * float(np.median(values)), 2),
                "pct_steeper_than_2pct": round(100 * float((np.abs(values) > SLOPE_LIMIT).mean()), 1), "samples": int(len(values))}
    return pd.DataFrame(records), result


def passing_distances(detections, objects, path, curbs, grid, zones, ego):
    kinds = dict(zip(objects["track_id"], objects["kind"]))
    frame = detections.copy()
    frame["kind"] = frame["track_id"].map(kinds)
    s, d, _ = path.local(frame[["x", "y", "z"]].to_numpy())
    frame["s"] = s
    frame["d"] = d
    row, _ = grid.index(s, d)
    curb = np.where(d > 0, curbs["left"][row], curbs["right"][row])
    frame["on_roadway"] = np.abs(d) < curb - ROADWAY_MARGIN_M
    frame["in_intersection"] = in_zones(s, zones)
    people = frame[frame["kind"].isin(["pedestrian", "cyclist"]) & frame["on_roadway"]]
    motor = frame[frame["kind"].isin(["car", "large"])]
    records = []
    joined = people.merge(motor, on="frame", suffixes=("_p", "_v"))
    joined = joined[np.abs(joined["s_p"] - joined["s_v"]) < BESIDE_ALONG_M]
    for _, pair in joined.iterrows():
        half = PERSON_HALF_M if pair["kind_p"] == "pedestrian" else BIKE_HALF_M
        records.append({"frame": int(pair["frame"]), "person_track": int(pair["track_id_p"]), "person_kind": pair["kind_p"], "vehicle": f"track {int(pair['track_id_v'])}",
            "edge_gap_m": round(float(abs(pair["d_p"] - pair["d_v"]) - CAR_HALF_M - half), 2), "in_intersection": bool(pair["in_intersection_p"])})
    ego_s, _, _ = path.local(np.column_stack([ego["x"], ego["y"], np.zeros(len(ego))]))
    for _, person in people.iterrows():
        half = PERSON_HALF_M if person["kind"] == "pedestrian" else BIKE_HALF_M
        if abs(person["s"] - ego_s[int(person["frame"])]) < BESIDE_ALONG_M:
            records.append({"frame": int(person["frame"]), "person_track": int(person["track_id"]), "person_kind": person["kind"], "vehicle": "ego (recording car)",
                "edge_gap_m": round(float(abs(person["d"]) - EGO_HALF_M - half), 2), "in_intersection": bool(person["in_intersection"])})
    table = pd.DataFrame(records, columns=["frame", "person_track", "person_kind", "vehicle", "edge_gap_m", "in_intersection"])
    table["situation"] = np.where(table["edge_gap_m"] < 0, "in vehicle's path (crossing in front/behind)", "beside (lateral pass)")
    return table


def passing_summary(passes):
    if len(passes) == 0:
        return {"events": 0}
    in_path = passes[passes["edge_gap_m"] < 0]
    passes = passes[(passes["edge_gap_m"] >= 0) & ~passes["in_intersection"]]
    worst = passes.groupby(["person_track", "vehicle", "person_kind"])["edge_gap_m"].min().reset_index()
    return {"pairs_in_vehicle_path_crossing": int(in_path.groupby(["person_track", "vehicle"]).ngroups),
        "vehicle_person_pairs_beside_midblock": int(len(worst)),
        "pairs_closer_than_0_9_m": int((worst["edge_gap_m"] < PASSING_M).sum()),
        "pairs_closer_than_1_5_m": int((worst["edge_gap_m"] < 1.5).sum()),
        "pairs": worst.sort_values("edge_gap_m").head(20).to_dict("records"),
        "rule": f"person (pedestrian/cyclist track) in the roadway, vehicle within {BESIDE_ALONG_M} m along the street in the same frame; edge gap = lateral centre gap - {CAR_HALF_M} - person half-width"}


def block_series(stations, sidewalk, zones, ego, objects, path):
    edges = [0.0]
    for low, high in zones:
        edges.extend([low, high])
    edges.append(path.length)
    ego_s, _, _ = path.local(np.column_stack([ego["x"], ego["y"], np.zeros(len(ego))]))
    if len(objects):
        object_s, _, _ = path.local(np.column_stack([objects["x_mid"], objects["y_mid"], np.zeros(len(objects))]))
    else:
        object_s = np.array([])
    rows = []
    for number in range(0, len(edges) - 1, 2):
        low, high = edges[number], edges[number + 1]
        if high - low < 5:
            continue
        part = stations[(stations["s"] >= low) & (stations["s"] < high)]
        walk = sidewalk[(sidewalk["s"] >= low) & (sidewalk["s"] < high)]
        record = {"block": len(rows), "s_start": round(low, 1), "s_end": round(high, 1), "length_m": round(high - low, 1),
            "curb_to_curb_median_m": round(float(part["curb_to_curb_m"].median()), 2),
            "clear_between_parked_median_m": round(float(part["clear_width_m"].median()), 2),
            "parked_left_pct": round(100 * float(part["left_parked"].mean()), 1), "parked_right_pct": round(100 * float(part["right_parked"].mean()), 1)}
        for index, label in enumerate(["pass_outside_door_zone_pct", "pass_only_in_door_zone_pct", "no_legal_pass_pct"]):
            record[label] = round(100 * float((part["category"] == index).mean()), 1)
        for name in ("left", "right"):
            width = walk[name + "_clear_m"]
            record[name + "_sidewalk_clear_median_m"] = round(float(width.median()), 2) if width.notna().any() else np.nan
            record[name + "_sidewalk_clear_min_m"] = round(float(width.min()), 2) if width.notna().any() else np.nan
            record[name + "_sidewalk_pct_below_1_8"] = round(100 * float((width[width.notna()] < SIDEWALK_GOAL_M).mean()), 1) if width.notna().any() else np.nan
        inside = (ego_s >= low) & (ego_s < high)
        record["ego_median_kmh"] = round(float(ego.loc[inside, "speed_kmh"].median()), 1) if inside.any() else np.nan
        record["ego_seconds"] = round(float(inside.sum() * np.median(np.diff(ego["t"]))), 1)
        if len(object_s):
            here = objects[(object_s >= low) & (object_s < high) & objects["kind"].isin(["car", "large"]) & (objects["duration_s"] >= VEHICLE_MIN_DURATION_S)]
            record["vehicles_seen"] = int(here["object_id"].nunique())
            record["vehicle_speed_median_kmh"] = round(float(here["speed_median_kmh"].median()), 1) if len(here) else np.nan
        rows.append(record)
    return pd.DataFrame(rows)


def street_rows(name, stats, stations, sidewalk, blocks, target):
    traffic = stats["traffic"].get("vehicle_speed", {})
    geometry = stats["geometry"] if isinstance(stats["geometry"], dict) else {}
    lanes = stats.get("lanes", {})
    walk = stats.get("sidewalk", {})
    record = {"recording": name, "street": stats["street"], "duration_s": stats["duration_s"], "driven_m": stats["driven_m"],
        "ego_median_kmh_moving": stats["ego"].get("median_kmh_while_moving"), "ego_stopped_pct": stats["ego"]["share_time_stopped_pct"],
        "curb_to_curb_median_m": geometry.get("curb_to_curb_median_m"), "clear_between_parked_median_m": geometry.get("clear_between_parked_median_m"),
        "parking_left_pct": geometry.get("parking_pct_of_length", {}).get("left"), "parking_right_pct": geometry.get("parking_pct_of_length", {}).get("right"),
        "painted_line_offsets_m": " ".join(str(value) for value in lanes.get("edge_and_line_offsets_m", [])),
        "spaces_between_lines_m": " ".join(str(value) for value in lanes.get("spaces_between_m", [])),
        "yellow_line": lanes.get("yellow_line_present"),
        "vehicles_measured": traffic.get("count", 0), "vehicle_median_kmh": traffic.get("median_kmh"), "vehicle_median_ci95": traffic.get("median_ci95"),
        "vehicle_p85_kmh": traffic.get("p85_kmh"), "vehicle_p85_ci95": traffic.get("p85_ci95"), "vehicle_max_kmh": traffic.get("max_kmh"),
        "vehicles_per_min": stats["traffic"]["per_minute"].get("car", 0) + stats["traffic"]["per_minute"].get("large", 0),
        "pedestrians_per_min": stats["traffic"]["per_minute"].get("pedestrian", 0), "cyclists_per_min": stats["traffic"]["per_minute"].get("cyclist", 0)}
    for label, value in geometry.get("room_to_pass_pct", {}).items():
        record["pass: " + label + " %"] = value
    for side in ("left", "right"):
        info = walk.get(side, {})
        record[side + "_sidewalk_clear_min_m"] = info.get("clear_min_m")
        record[side + "_sidewalk_clear_median_m"] = info.get("clear_median_m")
        record[side + "_pct_below_1_2"] = info.get("pct_below_1_2")
        record[side + "_pct_below_1_8"] = info.get("pct_below_1_8")
    ramps = stats.get("kerb_ramps", {}).get("status_counts", {})
    record["corners_examined"] = sum(ramps.values())
    record["corners_tactile_pad_seen"] = ramps.get("ramp (tactile warning pad seen)", 0)
    record["corners_possible_ramp_shape_only"] = ramps.get("possible ramp (shape only)", 0)
    record["corners_kerb_no_ramp_evidence"] = ramps.get("kerb, no ramp evidence", 0)
    record["corners_unclear_or_no_data"] = ramps.get("unclear", 0) + ramps.get("not enough data", 0)
    pd.DataFrame([record]).to_csv(target / "street_row.csv", index=False)


def still(name, target):
    poses = np.load(OUT_DIR / name / "poses.npy")
    path = Trajectory(poses)
    cloud = o3d.io.read_point_cloud(str(OUT_DIR / name / "map.ply"))
    xyz = np.asarray(cloud.points)
    rgb = np.asarray(cloud.colors)
    del cloud
    s, d, h = path.local(xyz)
    limit = corridor_limit(target, path)
    row = np.clip((s / STEP).astype(int), 0, len(limit["left"]) - 1)
    side_limit = np.where(d > 0, limit["left"][row], limit["right"][row])
    keep = (np.abs(d) < side_limit) & (h > -4) & (h < 25) & (s > -20) & (s < path.length + 40)
    detections = target / "tracks_extent.csv"
    if detections.exists():
        moving = pd.read_csv(detections)
        tree = cKDTree(moving[["x", "y"]].to_numpy())
        near, _ = tree.query(xyz[:, :2], distance_upper_bound=STILL_PERSON_CLEAR_M, workers=-1)
        grid = Grid(path.length + 60)
        inside = keep & (s >= 0)
        ground = grid.lowest(s[inside], d[inside], h[inside])
        row, col = grid.index(np.clip(s, 0, None), d)
        floor = np.nan_to_num(ground[row, col], nan=-99.0)
        keep &= ~(np.isfinite(near) & (h > floor + STILL_GROUND_KEEP_M))
    xyz = xyz[keep]
    rgb = rgb[keep]
    start = min(0.12 * path.length, 15.0)
    if path.length < 40:
        start = 0.0
    index = int(start / 0.1)
    eye_xy = path.xy[min(index, len(path.xy) - 1)]
    tangent = path.tangent[min(index, len(path.xy) - 1)]
    eye = np.array([eye_xy[0], eye_xy[1], path.z[min(index, len(path.z) - 1)] + STILL_EYE_M - 2.0])
    look = np.array([eye_xy[0] + tangent[0] * STILL_LOOK_M, eye_xy[1] + tangent[1] * STILL_LOOK_M, eye[2] - STILL_EYE_M])
    image = splat(xyz, rgb, eye, look)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.imsave(target / f"still_{name}.png", image)
    plt.imsave(RESULT_DIR / f"still_{name}.png", image)
    print("still", name, flush=True)


def corridor_limit(target, path):
    count = int(path.length / STEP) + 1
    limit = {"left": np.full(count, MAX_OFFSET), "right": np.full(count, MAX_OFFSET)}
    table_path = target / "sidewalk_width.csv"
    if not table_path.exists():
        return limit
    table = pd.read_csv(table_path)
    for name in ("left", "right"):
        facade = (table[name + "_curb_m"] + table[name + "_sidewalk_total_m"]).to_numpy()
        series = pd.Series(facade).interpolate(limit_direction="both").to_numpy()
        if np.isfinite(series).any():
            values = np.minimum(series + FACADE_MARGIN_M, MAX_OFFSET)
            limit[name][:len(values)] = values[:count]
            limit[name][len(values):] = values[-1]
    return limit


def splat(xyz, rgb, eye, look):
    forward = look - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rel = xyz - eye
    z = rel @ forward
    x = rel @ right
    y = rel @ up
    front = z > 0.5
    focal = STILL_WIDTH / 2 / np.tan(np.radians(STILL_FOV_DEG / 2))
    u = (STILL_WIDTH / 2 + focal * x[front] / z[front]).astype(int)
    v = (STILL_HEIGHT / 2 - focal * y[front] / z[front]).astype(int)
    depth = z[front]
    colour = rgb[front]
    inside = (u >= 0) & (u < STILL_WIDTH) & (v >= 0) & (v < STILL_HEIGHT)
    u, v, depth, colour = u[inside], v[inside], depth[inside], colour[inside]
    order = np.argsort(-depth)
    u, v, depth, colour = u[order], v[order], depth[order], colour[order]
    buffer = np.full((STILL_HEIGHT, STILL_WIDTH), np.inf)
    image = np.zeros((STILL_HEIGHT, STILL_WIDTH, 3))
    radius = np.clip((40.0 / depth).astype(int), 1, 4)
    for size in range(1, 5):
        pick = radius >= size
        for du in range(-size + 1, size):
            for dv in range(-size + 1, size):
                uu = np.clip(u[pick] + du, 0, STILL_WIDTH - 1)
                vv = np.clip(v[pick] + dv, 0, STILL_HEIGHT - 1)
                nearer = depth[pick] < buffer[vv, uu]
                image[vv[nearer], uu[nearer]] = colour[pick][nearer]
                buffer[vv[nearer], uu[nearer]] = depth[pick][nearer]
    empty = ~np.isfinite(buffer)
    high = np.percentile(image[~empty], 99) if (~empty).any() else 1.0
    image = np.clip(image / max(high, 1e-6), 0, 1) ** 0.8
    sky = np.linspace(0.78, 0.92, STILL_HEIGHT)[:, None, None] * np.array([0.82, 0.88, 0.95])[None, None, :]
    image[empty] = np.broadcast_to(sky, image.shape)[empty]
    return image


if __name__ == "__main__":
    main()
