"""Cyclist passing space block by block, over every Ouster SF street drive we have.

Reuses the Jackson St method (legal_pass.py): kerb-to-kerb width minus parked vehicles, against
car 1.9 m + 3 ft 0.9 m + bike 0.75 m (+ 1 m per door zone). Drives are cut into blocks by matching the
georeferenced path to SF street centrelines (CNN), and each block is joined to the SFMTA bike network.

stages: fetch | dynamic | georef <clip> | segments | analyse | report
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

import legal_pass as lp  # noqa: E402
import sidewalk_squeeze as ss  # noqa: E402
from geo import level_rotation, rigid_2d, to_enu, to_latlon  # noqa: E402
from settings import DATA_DIR

ROOT = DATA_DIR
OUT = ROOT / "out" / "streets"
CACHE = OUT / "cache"
OPENDATA = ROOT / "data" / "opendata"
TREES_CACHE = ROOT / "out" / "trees" / "cache"
USER_AGENT = "lidar-research-client"
STREETS_URL = "https://data.sfgov.org/resource/3psu-pn9h.geojson"
BIKEWAYS_URL = "https://data.sfgov.org/resource/ygmz-vaxd.geojson"

ss.MAX_OFFSET = 20.0  # California St is ~20 m kerb to kerb; Jackson St needed 14 m
CLIPS = ("chinatown", "embarcadero", "brake_lights", "traffic_cops")
PATH_STEP_M = 0.5
MATCH_REACH_M = 9.0
MATCH_ANGLE_DEG = 25.0
GAP_SAMPLES = 6
MIN_BLOCK_M = 35.0
EXTEND_M = 15.0
TILE_M = 8.0
CROP_M = ss.MAX_OFFSET + 2.0
OCC_VOXEL = 0.3
DYN_RANGE_M = (2.0, 25.0)
DYN_COLUMN_STEP = 2
DYN_VISIBLE_M = 18.0
DYN_RATIO = 0.05
DYN_MIN_VISIBLE = 25
WORKERS = 20
GPS_MIN_LAT = 1.0
FACILITY = {"CLASS I": "path", "CLASS II": "painted lane", "CLASS III": "shared route", "CLASS IV": "protected lane"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=["fetch", "dynamic", "georef", "segments", "passes", "analyse", "report"])
    parser.add_argument("clip", nargs="?")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    started = time.time()
    if args.stage == "fetch":
        fetch()
        fetch_crashes()
    elif args.stage == "dynamic":
        dynamic_pacific()
    elif args.stage == "georef":
        georef_clip(args.clip)
    elif args.stage == "segments":
        make_segments()
    elif args.stage == "passes":
        build_passes()
        fix_pass_files()
    elif args.stage == "analyse":
        analyse_all()
    elif args.stage == "report":
        import street_network_report
        street_network_report.report()
    print(f"{args.stage} {time.time() - started:.0f} s", flush=True)


# ---------------------------------------------------------------- kerb finder for crowned streets

KERB_MIN_M = 0.10  # SF kerbs are ~15 cm; single-pass road heights wobble by ~7 cm on cross-sloped streets


def kerb_step_profile(profile, distance, road):
    """Walk out from the path; the kerb is the first 7-35 cm step up from the gutter (the lowest road point so far)
    followed by a flat run (sidewalk). Jackson St's rule measured the rise from the road under the car, which misses
    kerbs on steep, crowned Pacific Heights streets where the gutter sits ~30 cm below the crown."""
    finite = np.flatnonzero(np.isfinite(profile) & (distance >= ss.ROAD_HALF))
    gutter = np.inf
    for position, index in enumerate(finite):
        value = profile[index]
        ahead = finite[position + 1:position + 3]
        ahead = ahead[distance[ahead] - distance[index] <= 0.6]
        for step in ahead:
            rise = profile[step] - min(gutter, value)
            if not (KERB_MIN_M <= rise <= ss.CURB_MAX):
                continue
            run = profile[step:step + ss.CURB_RUN_CELLS]
            if np.isfinite(run).sum() < ss.CURB_RUN_CELLS - 1 or np.nanmax(np.abs(run - profile[step])) > 0.06:
                continue
            level = float(np.nanmedian(run))
            end, gap = step, 0
            for probe in range(step, len(profile)):
                if distance[probe] - distance[step] > ss.MAX_SIDEWALK:
                    break
                if np.isfinite(profile[probe]) and abs(profile[probe] - level) < ss.SIDEWALK_TOLERANCE:
                    end, gap = probe, 0
                else:
                    gap += 1
                    if gap > ss.FACADE_GAP_CELLS:
                        break
            return distance[step] - ss.CELL / 2, distance[end] + ss.CELL / 2, level
        if value - gutter > ss.CURB_MAX:
            continue  # car body or wall remnant: don't let it reset the gutter
        gutter = min(gutter, value)
    return None


ss.scan_profile = kerb_step_profile


# ---------------------------------------------------------------- open data

def fetch():
    OPENDATA.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    streets = session.get(STREETS_URL, params={"$limit": 50000, "$select": "cnn, streetname, oneway, active, classcode, f_st, t_st, line"}, timeout=300).json()
    (OPENDATA / "sf_streets.geojson").write_text(json.dumps(streets))
    bikes = session.get(BIKEWAYS_URL, params={"$limit": 50000}, timeout=300).json()
    (OPENDATA / "sf_bikeways.geojson").write_text(json.dumps(bikes))
    oneway = pd.Series([f["properties"].get("oneway") for f in streets["features"]]).value_counts(dropna=False).to_dict()
    print(f"streets {len(streets['features'])} oneway {oneway}  bikeways {len(bikes['features'])}", flush=True)


CRASHES_URL = "https://data.sfgov.org/resource/ubvf-ztfx.json"
CRASH_SINCE = "2016-11-01"  # ten full years before the last record (2026-10-31)


def fetch_crashes():
    """Injury crashes involving a bicycle, citywide, last ten years (DataSF: Traffic Crashes Resulting in Injury)."""
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    rows = session.get(CRASHES_URL, params={
        "$limit": 50000,
        "$select": "unique_id, cnn_sgmt_fkey, cnn_intrsctn_fkey, collision_datetime, collision_severity, dph_col_grp_description, "
                   "type_of_collision, vz_pcf_description, party1_type, party2_type, number_killed, number_injured, tb_latitude, tb_longitude",
        "$where": f"collision_datetime >= '{CRASH_SINCE}' AND dph_col_grp_description like '%Bicycle%'"}, timeout=300).json()
    (OPENDATA / "sf_bike_crashes.json").write_text(json.dumps(rows))
    kinds = pd.Series([r.get("dph_col_grp_description") for r in rows]).value_counts().to_dict()
    print(f"bike-involved injury crashes since {CRASH_SINCE}: {len(rows)}  {kinds}", flush=True)


def load_streets():
    data = json.loads((OPENDATA / "sf_streets.geojson").read_text())
    rows, points, owner, bearing = [], [], [], []
    for feature in data["features"]:
        props = feature["properties"]
        geometry = feature.get("geometry")
        if not geometry or str(props.get("active", "true")).lower() not in ("true", "1"):
            continue
        lines = geometry["coordinates"] if geometry["type"] == "MultiLineString" else [geometry["coordinates"]]
        number = len(rows)
        rows.append({"cnn": str(props["cnn"]).split(".")[0], "street": props.get("streetname", ""), "oneway": props.get("oneway"),
                     "from_st": props.get("f_st", ""), "to_st": props.get("t_st", ""), "classcode": props.get("classcode")})
        for line in lines:
            lonlat = np.asarray(line, dtype=np.float64)
            xy = to_enu(lonlat[:, 1], lonlat[:, 0])
            for a, b in zip(xy[:-1], xy[1:]):
                length = np.linalg.norm(b - a)
                count = max(int(length), 1)
                t = (np.arange(count) + 0.5) / count
                points.append(a + (b - a) * t[:, None])
                owner.append(np.full(count, number))
                bearing.append(np.full(count, np.arctan2(b[1] - a[1], b[0] - a[0])))
    return pd.DataFrame(rows), np.concatenate(points), np.concatenate(owner), np.concatenate(bearing)


def load_bikeways():
    data = json.loads((OPENDATA / "sf_bikeways.geojson").read_text())
    best = {}
    rank = {"CLASS III": 1, "CLASS II": 2, "CLASS I": 3, "CLASS IV": 4}
    for feature in data["features"]:
        props = feature["properties"]
        cnn = str(props.get("cnn", "")).split(".")[0]
        kind = props.get("facility_t")
        if not cnn or kind not in rank:
            continue
        entry = best.setdefault(cnn, {"facility": None, "rank": 0, "buffered": False, "sharrow": False, "directions": set()})
        entry["directions"].add(props.get("dir"))
        entry["buffered"] |= props.get("buffered") == "YES"
        entry["sharrow"] |= str(props.get("sharrow")) not in ("0", "None", "")
        if rank[kind] > entry["rank"]:
            entry["facility"], entry["rank"] = kind, rank[kind]
    return best


# ---------------------------------------------------------------- drives

def drive_inputs(name):
    """Path (N,3) ENU, frame times, and a loader for map points in the same frame."""
    if name == "pacific":
        path = np.load(TREES_CACHE / "pacific_path.npy")
        return path[:, :3], path[:, 3]
    poses = np.load(ROOT / "out" / name / "poses.npy")
    times = np.load(ROOT / "out" / name / "times.npy")
    georef = json.loads((CACHE / f"{name}_georef.json").read_text())
    return to_enu_frame(poses[:, :3, 3], georef), times


def to_enu_frame(xyz, georef):
    out = np.asarray(xyz, dtype=np.float64).copy()
    rotation = np.array(georef["rotation"])
    out[:, :2] = out[:, :2] @ rotation.T + np.array(georef["shift"])
    return out


def load_points(name):
    """xyz ENU (float32), brightness 0..1 (paint detector input), dynamic mask removed."""
    if name == "pacific":
        data = np.load(TREES_CACHE / "pacific_map.npz", mmap_mode="r")
        xyz = np.asarray(data["xyz"])
        refl = np.asarray(data["refl"])  # already a per-voxel mean
        dynamic = CACHE / "pacific_dynamic_points.npy"
        keep = ~np.load(dynamic) if dynamic.exists() else np.ones(len(xyz), dtype=bool)
        print(f"pacific points {len(xyz)}  dynamic removed {int((~keep).sum())}", flush=True)
        return xyz[keep], (np.clip(refl[keep] / 255.0, 0, 1)).astype(np.float32)
    import open3d as o3d
    cloud = o3d.io.read_point_cloud(str(ROOT / "out" / name / "map.ply"))
    georef = json.loads((CACHE / f"{name}_georef.json").read_text())
    xyz = to_enu_frame(np.asarray(cloud.points), georef).astype(np.float32)
    return xyz, np.asarray(cloud.colors).mean(axis=1).astype(np.float32)


def load_tracks(name):
    if name == "pacific":
        return None
    tracks = pd.read_csv(ROOT / "out" / name / "tracks.csv")
    georef = json.loads((CACHE / f"{name}_georef.json").read_text())
    tracks[["x", "y", "z"]] = to_enu_frame(tracks[["x", "y", "z"]].to_numpy(), georef)
    return tracks


# ---------------------------------------------------------------- moving objects (pacific)

DYN = {}


def dynamic_init(path):
    from ouster.sdk import core, open_source
    source = open_source(str(path))
    DYN["source"] = source
    DYN["lut"] = core.XYZLut(source[0][0].sensor_info)


def dynamic_worker(frames):
    source, lut = DYN["source"], DYN["lut"]
    parts = []
    for index in frames:
        frame = source[index][0]
        rng = frame.field("RANGE")[:, ::DYN_COLUMN_STEP]
        column_poses = np.asarray(frame.body_to_world).reshape(-1, 4, 4)[::DYN_COLUMN_STEP]
        xyz = lut(frame.field("RANGE"))[:, ::DYN_COLUMN_STEP]
        world = np.einsum("wij,hwj->hwi", column_poses[:, :3, :3], xyz) + column_poses[None, :, :3, 3]
        distance = rng.astype(np.float64) / 1000.0
        valid = (distance > DYN_RANGE_M[0]) & (distance < DYN_RANGE_M[1])
        parts.append(np.unique(occ_keys(world[valid])))
    keys = np.concatenate(parts)
    unique, counts = np.unique(keys, return_counts=True)
    return unique, counts.astype(np.int32)


def occ_keys(xyz):
    cells = np.floor(np.asarray(xyz) / OCC_VOXEL).astype(np.int64) + (1 << 20)
    return (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]


def occ_centres(keys):
    mask = (1 << 21) - 1
    cells = np.stack([(keys >> 42) & mask, (keys >> 21) & mask, keys & mask], axis=1)
    return (cells - (1 << 20) + 0.5) * OCC_VOXEL


def dynamic_pacific():
    """Same rule as extract_movement.py: a voxel occupied in < 5 % of the frames that could see it is moving."""
    from ouster.sdk import open_source
    slam = TREES_CACHE / "pacific_opt.osf"
    count = len(open_source(str(slam)))
    blocks = np.array_split(np.arange(count), WORKERS * 6)
    with Pool(WORKERS, initializer=dynamic_init, initargs=(slam,)) as pool:
        results = pool.map(dynamic_worker, [block.tolist() for block in blocks])
    keys = np.concatenate([r[0] for r in results])
    counts = np.concatenate([r[1] for r in results])
    unique, inverse = np.unique(keys, return_inverse=True)
    total = np.zeros(len(unique), dtype=np.int32)
    np.add.at(total, inverse, counts)
    raw = np.load(TREES_CACHE / "pacific_trajectory_raw.npz")
    tree = cKDTree(raw["poses"][:, :3, 3])
    visible = np.maximum(tree.query_ball_point(occ_centres(unique), DYN_VISIBLE_M, return_length=True, workers=-1), 1)
    dynamic_keys = np.sort(unique[(total / visible < DYN_RATIO) & (visible >= DYN_MIN_VISIBLE)])
    print(f"occupied voxels {len(unique)}  dynamic {len(dynamic_keys)}", flush=True)
    np.save(CACHE / "pacific_dynamic_keys.npy", dynamic_keys)

    georef = json.loads((TREES_CACHE / "pacific_georef.json").read_text())
    level = np.array(georef["level"])
    rotation = np.array(georef["rotation"])
    shift = np.array(georef["shift"])
    data = np.load(TREES_CACHE / "pacific_map.npz", mmap_mode="r")
    xyz = np.asarray(data["xyz"], dtype=np.float64)
    icp_rotation, icp_shift = footprint_icp()
    xyz[:, :2] = (xyz[:, :2] - icp_shift) @ icp_rotation  # undo footprint registration, then the GPS fit, then levelling
    xyz[:, :2] = (xyz[:, :2] - shift) @ rotation
    slam_xyz = xyz @ level
    mask = np.isin(occ_keys(slam_xyz), dynamic_keys)
    np.save(CACHE / "pacific_dynamic_points.npy", mask)
    print(f"map points {len(mask)}  on moving objects {int(mask.sum())} ({100 * mask.mean():.2f} %)", flush=True)


# ---------------------------------------------------------------- one pass per block (pacific)
# The merged drive map stacks road surfaces 0.5-0.9 m apart where the car passed a street twice (SLAM height drift).
# Each block is rebuilt from the frames of the single pass it was cut from.

PASS = {}
PASS_VOXEL = 0.1
PASS_RANGE_M = (1.5, 30.0)


def footprint_icp():
    """Rotation and shift from street_trees' building-footprint registration. It was applied to pacific_map.npz and
    pacific_path.npy but is not part of georef['rotation'/'shift'], so points rebuilt from raw frames need it too."""
    icp = json.loads((TREES_CACHE / "pacific_georef.json").read_text())["footprint_icp"]
    angle = np.radians(icp["rotation_deg"])
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]), np.array(icp["shift_m"])


def apply_icp(xyz):
    rotation, shift = footprint_icp()
    xyz = np.array(xyz, dtype=np.float64, copy=True)
    xyz[:, :2] = xyz[:, :2] @ rotation.T + shift
    return xyz


def fix_pass_files():
    """One-off: bring pass files written before the footprint registration was applied into the path's frame."""
    for file in sorted((CACHE / "passes").glob("*.npz")):
        data = dict(np.load(file))
        if int(data.get("icp_applied", 0)):
            continue
        data["xyz"] = apply_icp(data["xyz"]).astype(np.float32)
        data["icp_applied"] = np.array(1)
        np.savez(file, **data)
        print(f"  {file.name}: footprint registration applied", flush=True)


def pass_init(path):
    from ouster.sdk import core, open_source
    source = open_source(str(path))
    PASS["source"] = source
    PASS["lut"] = core.XYZLut(source[0][0].sensor_info)
    PASS["dynamic"] = np.load(CACHE / "pacific_dynamic_keys.npy")
    georef = json.loads((TREES_CACHE / "pacific_georef.json").read_text())
    PASS["level"] = np.array(georef["level"])
    PASS["rotation"] = np.array(georef["rotation"])
    PASS["shift"] = np.array(georef["shift"])


def pass_worker(job):
    block_id, frames = job
    source, lut = PASS["source"], PASS["lut"]
    keys_all, refl_all = [], []
    for index in frames:
        frame = source[index][0]
        column_poses = np.asarray(frame.body_to_world).reshape(-1, 4, 4)
        rng = frame.field("RANGE")
        distance = rng.astype(np.float64) / 1000.0
        valid = (distance > PASS_RANGE_M[0]) & (distance < PASS_RANGE_M[1])
        world = (np.einsum("wij,hwj->hwi", column_poses[:, :3, :3], lut(rng)) + column_poses[None, :, :3, 3])[valid]
        moving = np.isin(occ_keys(world), PASS["dynamic"])
        world = world[~moving]
        cells = np.floor(world / PASS_VOXEL).astype(np.int64) + (1 << 20)
        keys_all.append((cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2])
        refl_all.append(frame.field("REFLECTIVITY")[valid][~moving].astype(np.float32))
    keys = np.concatenate(keys_all)
    refl = np.concatenate(refl_all)
    unique, inverse = np.unique(keys, return_inverse=True)
    mean = np.bincount(inverse, weights=refl) / np.bincount(inverse)
    xyz = (occ_centres_at(unique, PASS_VOXEL)) @ PASS["level"].T
    xyz[:, :2] = xyz[:, :2] @ PASS["rotation"].T + PASS["shift"]
    xyz = apply_icp(xyz)  # same final frame as pacific_path.npy (GPS fit, then footprint registration)
    np.savez(CACHE / "passes" / f"{block_id}.npz", xyz=xyz.astype(np.float32), bright=np.clip(mean / 255.0, 0, 1).astype(np.float32),
             icp_applied=np.array(1))
    return block_id, len(frames), len(unique)


def occ_centres_at(keys, size):
    mask = (1 << 21) - 1
    cells = np.stack([(keys >> 42) & mask, (keys >> 21) & mask, keys & mask], axis=1)
    return (cells - (1 << 20) + 0.5) * size


def pass_key(block):
    return f"{block['cnn']}_{block['t'][0]:.2f}"


def build_passes():
    (CACHE / "passes").mkdir(exist_ok=True)
    times = np.load(TREES_CACHE / "pacific_path.npy")[:, 3]
    blocks = [b for b in json.loads((OUT / "blocks.json").read_text()) if b["drive"] == "pacific"]
    jobs = []
    for block in blocks:
        low = int(np.searchsorted(times, block["t"][0])) - 20
        high = int(np.searchsorted(times, block["t"][1])) + 20
        jobs.append((pass_key(block), list(range(max(low, 0), min(high, len(times))))))
    jobs = [job for job in jobs if not (CACHE / "passes" / f"{job[0]}.npz").exists()]
    with Pool(WORKERS, initializer=pass_init, initargs=(TREES_CACHE / "pacific_opt.osf",)) as pool:
        for block_id, frames, voxels in pool.imap_unordered(pass_worker, jobs):
            print(f"  {block_id}: {frames} frames, {voxels} voxels", flush=True)


# ---------------------------------------------------------------- georeference a clip from its own GPS

def georef_clip(name):
    from ouster.sdk import open_source
    slam = ROOT / "out" / name / f"{name}_slam.osf"
    source = open_source(str(slam))
    poses = np.load(ROOT / "out" / name / "poses.npy")
    fixes = []
    for index in range(len(source)):
        frame = source[index][0]
        if "POSITION_LAT_LONG" not in frame.fields:
            break
        latlong = frame.field("POSITION_LAT_LONG").reshape(-1)[:2].astype(np.float64)
        if abs(latlong[0]) > GPS_MIN_LAT:
            fixes.append((index, latlong[0], latlong[1]))
    report = {"drive": name, "frames": len(source), "gps_frames": len(fixes)}
    if len(fixes) < 20:
        report.update({"status": "no GPS", "rotation": np.eye(2).tolist(), "shift": [0.0, 0.0]})
        print(report)
        (CACHE / f"{name}_georef.json").write_text(json.dumps(report, indent=2))
        return
    fixes = np.array(fixes)
    _, first = np.unique(fixes[:, 1:], axis=0, return_index=True)
    fixes = fixes[np.sort(first)]
    slam_xy = poses[fixes[:, 0].astype(int), :2, 3]
    gps_xy = to_enu(fixes[:, 1], fixes[:, 2])
    keep = np.ones(len(fixes), dtype=bool)
    for _ in range(3):
        rotation, shift = rigid_2d(slam_xy[keep], gps_xy[keep])
        residual = np.linalg.norm(slam_xy @ rotation.T + shift - gps_xy, axis=1)
        keep = residual < 2.5 * np.median(residual)
    rotation, shift = rigid_2d(slam_xy[keep], gps_xy[keep])
    residual = np.linalg.norm(slam_xy @ rotation.T + shift - gps_xy, axis=1)
    span = np.linalg.norm(gps_xy.max(axis=0) - gps_xy.min(axis=0))
    report.update({"status": "ok", "fixes": int(len(fixes)), "inliers": int(keep.sum()), "span_m": float(span),
                   "residual_median_m": float(np.median(residual[keep])), "residual_p90_m": float(np.percentile(residual[keep], 90)),
                   "rotation": rotation.tolist(), "shift": shift.tolist()})
    centre = to_latlon(*(poses[len(poses) // 2, :2, 3] @ rotation.T + shift))
    report["centre_latlon"] = [float(centre[0]), float(centre[1])]
    print(json.dumps(report, indent=2), flush=True)
    (CACHE / f"{name}_georef.json").write_text(json.dumps(report, indent=2))


# ---------------------------------------------------------------- blocks

def resample(path, times):
    step = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
    station = np.concatenate([[0], np.cumsum(step)])
    grid = np.arange(0, station[-1], PATH_STEP_M)
    _, unique = np.unique(station, return_index=True)
    station, path, times = station[unique], path[unique], times[unique]
    xyz = np.stack([np.interp(grid, station, path[:, k]) for k in range(3)], axis=1)
    return xyz, np.interp(grid, station, times)


def match_blocks(name, streets, points, owner, bearing, tree):
    path, times = drive_inputs(name)
    xyz, t = resample(path, times)
    heading = np.gradient(xyz[:, :2], axis=0)
    heading = np.arctan2(heading[:, 1], heading[:, 0])
    candidates = tree.query_ball_point(xyz[:, :2], MATCH_REACH_M, workers=-1)
    label = np.full(len(xyz), -1)
    for index, near in enumerate(candidates):
        if not near:
            continue
        near = np.asarray(near)
        diff = np.abs((bearing[near] - heading[index] + np.pi / 2) % np.pi - np.pi / 2)
        ok = near[diff < np.radians(MATCH_ANGLE_DEG)]
        if len(ok):
            distance = np.linalg.norm(points[ok] - xyz[index, :2], axis=1)
            nearest = ok[np.argmin(distance)]
            forward = np.cos(heading[index] - bearing[nearest]) > 0
            label[index] = 2 * owner[nearest] + int(forward)  # a U-turn on the same block starts a new pass
    runs = []
    start = 0
    for index in range(1, len(label) + 1):
        if index == len(label) or label[index] != label[start]:
            runs.append([label[start], start, index])
            start = index
    merged = []
    for run in runs:
        if merged and run[0] == -1 and run[2] - run[1] <= GAP_SAMPLES:
            merged[-1][2] = run[2]
            continue
        if merged and merged[-1][0] == run[0]:
            merged[-1][2] = run[2]
            continue
        merged.append(run)
    blocks = []
    for number, start, stop in merged:
        length = (stop - start) * PATH_STEP_M
        if number < 0 or length < MIN_BLOCK_M:
            continue
        info = streets.iloc[number // 2].to_dict()
        reach = int(EXTEND_M / PATH_STEP_M)
        low, high = max(start - reach, 0), min(stop + reach, len(xyz))
        blocks.append({"drive": name, "cnn": info["cnn"], "street": info["street"], "from_st": info["from_st"], "to_st": info["to_st"],
                       "oneway": info["oneway"], "classcode": info["classcode"], "length_m": round(length, 1),
                       "core": [round((start - low) * PATH_STEP_M, 1), round((stop - low) * PATH_STEP_M, 1)],
                       "t": [round(float(t[low]), 2), round(float(t[high - 1]), 2)], "path": xyz[low:high].round(3).tolist()})
    return blocks


def make_segments():
    streets, points, owner, bearing = load_streets()
    bikes = load_bikeways()
    tree = cKDTree(points)
    drives = ["pacific"] + [name for name in CLIPS if georef_ok(name)]
    blocks = []
    for name in drives:
        found = match_blocks(name, streets, points, owner, bearing, tree)
        print(f"{name}: {len(found)} block passes", flush=True)
        blocks.extend(found)
    for name in CLIPS:
        file = CACHE / f"{name}_georef.json"
        if file.exists() and not georef_ok(name):
            blocks.append(whole_clip(name))
    best = {}
    for block in blocks:
        key = block["cnn"] or block["drive"]
        block["passes"] = sum(1 for other in blocks if (other["cnn"] or other["drive"]) == key)
        if key not in best or block["length_m"] > best[key]["length_m"]:
            best[key] = block
    chosen = sorted(best.values(), key=lambda b: (b["drive"], b["t"][0]))
    for number, block in enumerate(chosen):
        block["id"] = f"b{number:03d}"
        bike = bikes.get(block["cnn"])
        block["bike_facility"] = block.get("fixed_facility") or (FACILITY.get(bike["facility"], "none") if bike else "none")
        block["bike_buffered"] = bool(bike and bike["buffered"])
    annotate_osm([b for b in chosen if b["cnn"]])
    for block in chosen:
        if not block["cnn"]:
            continue
        osm = block.get("osm") or {}
        block["one_way"] = osm.get("oneway") in ("yes", "-1") if osm else str(block["oneway"]).upper() in ("F", "T")
        block["lanes"] = osm.get("lanes")
    (OUT / "blocks.json").write_text(json.dumps(chosen))
    table = pd.DataFrame([{k: v for k, v in b.items() if k not in ("path", "osm")} for b in chosen])
    print(table[["id", "drive", "street", "from_st", "to_st", "one_way", "lanes", "length_m", "passes", "bike_facility"]].to_string(), flush=True)


OVERPASS_URLS = ("https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter")
OSM_ROADS = ("primary", "secondary", "tertiary", "residential", "unclassified", "living_street")


def osm_ways(blocks):
    """OSM highway ways (with geometry) around all blocks; cached per bounding box."""
    xy = np.concatenate([np.asarray(b["path"])[:, :2] for b in blocks])
    south, west = to_latlon(*(xy.min(axis=0) - 60))
    north, east = to_latlon(*(xy.max(axis=0) + 60))
    box = f"{south:.4f},{west:.4f},{north:.4f},{east:.4f}"
    cache = OPENDATA / f"osm_ways_{box.replace(',', '_')}.json"
    if not cache.exists():
        query = f'[out:json][timeout:120];way["highway"~"^({"|".join(OSM_ROADS)})$"]({box});out geom tags;'
        for attempt in range(6):
            url = OVERPASS_URLS[attempt % len(OVERPASS_URLS)]
            try:
                reply = requests.post(url, data={"data": query}, headers={"User-Agent": USER_AGENT}, timeout=180)
                reply.raise_for_status()
                json.loads(reply.text)
                break
            except (requests.RequestException, ValueError) as error:
                print(f"overpass {url}: {error}", flush=True)
                time.sleep(10)
        else:
            raise RuntimeError("Overpass unavailable")
        cache.write_text(reply.text, encoding="utf-8")
    ways = json.loads(cache.read_text(encoding="utf-8"))["elements"]
    points, owner, bearing = [], [], []
    for number, way in enumerate(ways):
        geometry = np.array([[node["lat"], node["lon"]] for node in way["geometry"]])
        xy = to_enu(geometry[:, 0], geometry[:, 1])
        for a, b in zip(xy[:-1], xy[1:]):
            count = max(int(np.linalg.norm(b - a)), 1)
            t = (np.arange(count) + 0.5) / count
            points.append(a + (b - a) * t[:, None])
            owner.append(np.full(count, number))
            bearing.append(np.full(count, np.arctan2(b[1] - a[1], b[0] - a[0])))
    return ways, np.concatenate(points), np.concatenate(owner), np.concatenate(bearing)


def annotate_osm(blocks):
    ways, points, owner, bearing = osm_ways(blocks)
    tree = cKDTree(points)
    for block in blocks:
        path = np.asarray(block["path"])
        low, high = (np.asarray(block["core"]) / PATH_STEP_M).astype(int)
        votes = {}
        for index in range(low, min(high, len(path) - 1), 4):
            heading = np.arctan2(*(path[index + 1, :2] - path[index, :2])[::-1])
            for near in tree.query_ball_point(path[index, :2], MATCH_REACH_M):
                if abs((bearing[near] - heading + np.pi / 2) % np.pi - np.pi / 2) < np.radians(MATCH_ANGLE_DEG):
                    votes[owner[near]] = votes.get(owner[near], 0) + 1
        if not votes:
            block["osm"] = None
            continue
        tags = ways[max(votes, key=votes.get)]["tags"]
        block["osm"] = {key: tags.get(key) for key in ("name", "highway", "oneway", "lanes", "maxspeed", "cycleway", "cycleway:right",
                                                       "cycleway:left", "cycleway:both", "parking:both", "parking:lane:both")}


# Clips without GPS fixes: one stretch each, street and layout from the recording title and earlier work.
# Each carriageway of a divided road carries one direction, so it is treated as one-way.
CLIP_FACTS = {
    "chinatown": {"street": "JACKSON ST (Chinatown)", "one_way": True, "bike_facility": "none"},
    "embarcadero": {"street": "THE EMBARCADERO", "one_way": True, "bike_facility": "unknown (no GPS)"},
    "brake_lights": {"street": "GOUGH ST (rain-free clip)", "one_way": None, "bike_facility": "unknown (no GPS)"},
    "traffic_cops": {"street": "unknown intersection", "one_way": None, "bike_facility": "unknown (no GPS)"},
}


def whole_clip(name):
    path, times = drive_inputs(name)
    xyz, t = resample(path, times)
    facts = CLIP_FACTS[name]
    return {"drive": name, "cnn": None, "street": facts["street"], "from_st": "", "to_st": "", "oneway": None, "classcode": None,
            "length_m": round(len(xyz) * PATH_STEP_M, 1), "core": [0.0, round(len(xyz) * PATH_STEP_M, 1)],
            "t": [round(float(t[0]), 2), round(float(t[-1]), 2)], "path": xyz.round(3).tolist(),
            "one_way": facts["one_way"], "lanes": None, "fixed_facility": facts["bike_facility"], "osm": None}


def georef_ok(name):
    file = CACHE / f"{name}_georef.json"
    return file.exists() and json.loads(file.read_text()).get("status") == "ok"


# ---------------------------------------------------------------- per-block analysis (legal_pass core)

def tiles_of(xy):
    cells = np.floor(np.asarray(xy) / TILE_M).astype(np.int64)
    return cells[:, 0] * 1_000_003 + cells[:, 1]


def analyse_all():
    blocks = json.loads((OUT / "blocks.json").read_text())
    (OUT / "blocks").mkdir(exist_ok=True)
    results, all_stations, all_cars = [], [], []
    for name in sorted({b["drive"] for b in blocks}):
        if name == "pacific":
            jobs = []
            for block in [b for b in blocks if b["drive"] == name]:
                file = CACHE / "passes" / f"{pass_key(block)}.npz"
                if not file.exists():
                    results.append({**{k: v for k, v in block.items() if k != "path"}, "status": "pending: single-pass points not built yet"})
                    continue
                data = np.load(file)
                jobs.append((block, data["xyz"].astype(np.float64), data["bright"], None))
            run_jobs(name, jobs, results, all_stations, all_cars)
            continue
        xyz, bright = load_points(name)
        tracks = load_tracks(name)
        order = np.argsort(tiles_of(xyz[:, :2]), kind="stable")
        keys = tiles_of(xyz[order, :2])
        jobs = []
        for block in [b for b in blocks if b["drive"] == name]:
            path = np.asarray(block["path"])
            reach = int(np.ceil(CROP_M / TILE_M))
            base = np.unique(tiles_of(path[::4, :2]))
            wanted = np.unique([k + dx * 1_000_003 + dy for k in base for dx in range(-reach, reach + 1) for dy in range(-reach, reach + 1)])
            low = np.searchsorted(keys, wanted)
            high = np.searchsorted(keys, wanted, side="right")
            pick = order[np.concatenate([np.arange(a, b) for a, b in zip(low, high)])]
            near = cKDTree(path[:, :2]).query(xyz[pick, :2], distance_upper_bound=CROP_M, workers=-1)[0] < CROP_M
            pick = pick[near]
            mine = None
            if tracks is not None:
                mine = tracks[(tracks["t"] >= block["t"][0] - 1) & (tracks["t"] <= block["t"][1] + 1)]
            jobs.append((block, xyz[pick].astype(np.float64), bright[pick], mine))
        del order, keys
        run_jobs(name, jobs, results, all_stations, all_cars)
        del xyz, bright
    pd.concat(all_stations).to_csv(OUT / "stations.csv", index=False)
    pd.concat(all_cars).to_csv(OUT / "parked_vehicles.csv", index=False)
    (OUT / "block_results.json").write_text(json.dumps(results, indent=2))


def run_jobs(name, jobs, results, all_stations, all_cars):
    print(f"{name}: {len(jobs)} blocks", flush=True)
    with Pool(min(WORKERS, len(jobs))) as pool:
        for outcome in pool.imap(analyse_block, jobs):
            results.append(outcome["summary"])
            print(f"  {outcome['summary']['id']} {outcome['summary']['street']:<14} {outcome['summary'].get('status')}", flush=True)
            if outcome["stations"] is not None:
                all_stations.append(outcome["stations"])
                all_cars.append(outcome["cars"])


def analyse_block(job):
    block, xyz, bright, tracks = job
    summary = {k: v for k, v in block.items() if k != "path"}
    try:
        stations, cars, extra = measure(block, xyz, bright, tracks)
    except Exception as error:  # a block where kerbs or road can't be found is reported, not hidden
        summary["status"] = f"failed: {type(error).__name__}: {error}"
        return {"summary": summary, "stations": None, "cars": None}
    summary.update(extra)
    summary["status"] = "ok"
    return {"summary": summary, "stations": stations, "cars": cars}


def measure(block, xyz, bright, tracks):
    path_xyz = np.asarray(block["path"])
    poses = np.tile(np.eye(4), (len(path_xyz), 1, 1))
    poses[:, :3, 3] = path_xyz
    path = ss.Trajectory(poses)
    s, d, h = path.local(xyz)
    keep = (np.abs(d) < ss.MAX_OFFSET) & (s >= 0) & (s <= path.length) & (h > -4.0) & (h < 4.0)
    s, d, h, colour = s[keep], d[keep], h[keep], np.repeat(bright[keep][:, None], 3, axis=1)
    grid = ss.Grid(path.length)
    ground = grid.lowest(s, d, h)
    sides = {name: ss.find_sidewalk(grid, ground, sign) for sign, name in ((1, "left"), (-1, "right"))}
    seen = {name: np.isfinite(side["curb"]) for name, side in sides.items()}
    if min(seen["left"].mean(), seen["right"].mean()) < 0.2:
        raise ValueError(f"kerb found on {100 * seen['left'].mean():.0f}% (left) / {100 * seen['right'].mean():.0f}% (right) of rows")
    curb_zones = ss.intersection_zones(sides, path.length)
    road = lp.road_level(grid, ground)
    curbs = {name: lp.robust_curb(side["curb"]) for name, side in sides.items()}
    row, col = grid.index(s, d)
    above = h - road[row]
    occupied, height = lp.vehicle_cells(grid, row, col, d, above, curbs)
    moving = None
    if tracks is not None and len(tracks):
        moving = lp.moving_tracks(tracks, path)
        lp.erase_moving(grid, occupied, moving)
    cars = lp.parked_vehicles(grid, occupied, height, curbs)
    crosswalks = lp.find_crosswalks(grid, row, col, d, above, colour, curbs, curb_zones)
    zones = lp.painted_zones(curb_zones, crosswalks["crosswalks"])
    cars, stopped = lp.outside_zones(cars, zones)
    stations = lp.station_table(grid, cars, curbs, zones, crosswalks["fraction"])

    per_step = int(ss.STEP / ss.CELL)
    starts = range(0, grid.rows - per_step + 1, per_step)
    for name in ("left", "right"):
        stations[name + "_curb_m"] = [float(np.mean(curbs[name][a:a + per_step])) for a in starts]
        stations[name + "_kerb_seen"] = [bool(seen[name][a:a + per_step].any()) for a in starts]
    core_low, core_high = block["core"]
    stations["core"] = (stations["s"] >= core_low) & (stations["s"] <= core_high)
    stations["measured"] = stations["core"] & ~stations["in_intersection"] & stations["left_kerb_seen"] & stations["right_kerb_seen"]
    centre = (stations["left_curb_m"] - stations["right_curb_m"]) / 2
    stations["kerb_to_kerb_m"] = stations["left_curb_m"] + stations["right_curb_m"]
    window = int(lp.LINE_WINDOW_M / lp.STEP) + 1
    base = lp.CAR_WIDTH_M + lp.PASSING_M + lp.BIKE_M
    for name, sign in (("right", 1), ("left", -1)):
        half = (stations[name + "_edge_m"] + sign * centre).rolling(window, center=True, min_periods=1).min()
        stations[f"half_{name}_m"] = half
        need = base + lp.DOOR_M * stations[name + "_parked"].astype(int)
        category = np.full(len(stations), 2)
        category[half >= base] = 1
        category[half >= need] = 0
        stations[f"category_{name}_dir"] = category
    stations.insert(0, "block", block["id"])
    stations.insert(1, "cnn", block["cnn"])
    measured = stations[stations["measured"]]
    extra = { "length_measured_m": round(len(measured) * lp.STEP, 1),
        "kerb_to_kerb_median_m": round(float(measured["kerb_to_kerb_m"].median()), 2) if len(measured) else None,
        "clear_width_median_m": round(float(measured["clear_width_m"].median()), 2) if len(measured) else None,
        "parked_vehicles": int(sum(1 for c in cars if core_low <= (c["s_start"] + c["s_end"]) / 2 <= core_high)),
        "vehicles_in_intersections": len(stopped),
        "crosswalks_painted": int(sum(1 for c in crosswalks["crosswalks"] if c["source"] == "paint")),
        "cyclists_tracked": int(moving[moving["class"] == "cyclist"]["track_id"].nunique()) if moving is not None else None,
    }
    if moving is not None and (moving["class"] == "cyclist").any():
        passes = lp.close_passes(tracks, path, zones, grid, curbs)
        extra["cyclists"] = [{k: p[k] for k in ("cyclist_track", "frames", "cars_alongside_frames", "min_edge_gap_m", "close_pass_frames",
                                                 "close_pass_frames_on_roadway")} for p in passes]
    if len(measured):
        for label, column in (("whole_road", "category"), ("right_dir", "category_right_dir"), ("left_dir", "category_left_dir")):
            for value, key in ((0, "legal_outside_doors"), (1, "door_zone_only"), (2, "no_legal_pass")):
                extra[f"pct_{label}_{key}"] = round(100 * float((measured[column] == value).mean()), 1)
    surface = np.abs(above) < 0.15
    total = np.zeros((grid.rows, grid.cols))
    shade = np.zeros((grid.rows, grid.cols))
    np.add.at(total, (row[surface], col[surface]), 1)
    np.add.at(shade, (row[surface], col[surface]), colour[surface, 0])
    tall = np.zeros((grid.rows, grid.cols), dtype=np.float32)
    low_enough = above < 2.5  # vehicles, kerbside clutter; not tree canopy or awnings
    np.maximum.at(tall, (row[low_enough], col[low_enough]), np.clip(above[low_enough], 0, 2.5).astype(np.float32))
    np.savez_compressed(OUT / "blocks" / f"{block['id']}.npz", ground=(ground - road[:, None]).astype(np.float16),
                        shade=(shade / np.maximum(total, 1)).astype(np.float16), tall=tall.astype(np.float16),
                        left=curbs["left"], right=curbs["right"], seen_left=seen["left"], seen_right=seen["right"],
                        station=grid.station, offset=grid.offset, zones=np.array(zones).reshape(-1, 2), core=np.array(block["core"]))
    car_rows = pd.DataFrame(cars)
    if len(car_rows):
        car_rows.insert(0, "block", block["id"])
    return stations, car_rows, extra


if __name__ == "__main__":
    main()
