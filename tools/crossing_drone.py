import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from ouster.sdk import core, open_source
from settings import DATA_DIR

DRONE = DATA_DIR / "out" / "drone_traffic"
SLAM_OSF = DRONE / "drone_slam.osf"
RESULT = DATA_DIR / "out" / "crossings" / "drone"
LAT0 = 37.76
LON0 = -122.44
EARTH_M = 6371000.0
FINE_M = 0.2
WINDOW_M = 56.0
MIN_RANGE_M = 5.0
MAX_RANGE_M = 260.0
GROUND_BELOW_M = 0.3
GROUND_ABOVE_M = 0.45
MIN_OBSERVED = 20
WORKERS = 24


def main():
    RESULT.mkdir(parents=True, exist_ok=True)
    windows = intersection_windows()
    (RESULT / "windows.json").write_text(json.dumps(windows, indent=1))
    print("windows", len(windows), flush=True)
    count = len(np.load(DRONE / "poses.npy"))
    bounds = np.linspace(0, count, WORKERS + 1).astype(int)
    jobs = [(int(bounds[index]), int(bounds[index + 1])) for index in range(WORKERS)]
    total = None
    with Pool(WORKERS) as pool:
        for part in pool.imap_unordered(process_chunk, jobs):
            if total is None:
                total = part
            else:
                for name in ("n", "refl", "rgb", "z"):
                    total[name] += part[name]
                total["zmin"] = np.fmin(total["zmin"], part["zmin"])
            print("chunk done", flush=True)
    np.savez_compressed(RESULT / "fine.npz", n=total["n"].astype(np.float32), refl=(total["refl"] / np.maximum(total["n"], 1)).astype(np.float32), rgb=(total["rgb"] / np.maximum(total["n"], 1)[..., None]).astype(np.float32), z=(total["z"] / np.maximum(total["n"], 1)).astype(np.float32), zmin=total["zmin"].astype(np.float32))
    print("done", flush=True)


def intersection_windows():
    georef = json.loads((DRONE / "georef_v2.json").read_text())
    rotation = np.array(georef["R"])
    translation = np.array(georef["t"])
    grid = json.loads((DRONE / "grid.json").read_text())
    observed = np.load(DRONE / "ground.npz")["observed"]
    data = json.loads((DRONE / "ref" / "sf_streets_centrelines.geojson").read_text())
    names = {}
    where = {}
    for feature in data["features"]:
        geometry = feature["geometry"]
        if geometry is None or geometry["type"] != "LineString":
            continue
        coordinates = geometry["coordinates"]
        for key, point in ((feature["properties"].get("f_node_cnn"), coordinates[0]), (feature["properties"].get("t_node_cnn"), coordinates[-1])):
            if key is None:
                continue
            names.setdefault(key, set()).add(feature["properties"]["streetname"])
            where[key] = point
    windows = []
    half = WINDOW_M / 2
    for key, streets in names.items():
        if len(streets) < 2:
            continue
        local = (to_metres(np.array([where[key]])) - translation) @ rotation
        ix = int((local[0, 0] - grid["origin"][0]) / grid["cell"])
        iy = int((local[0, 1] - grid["origin"][1]) / grid["cell"])
        if ix < 0 or iy < 0 or ix >= observed.shape[1] or iy >= observed.shape[0]:
            continue
        if observed[iy, ix] < MIN_OBSERVED:
            continue
        windows.append({"cnn": key, "streets": sorted(streets), "lon": where[key][0], "lat": where[key][1], "x0": float(local[0, 0] - half), "y0": float(local[0, 1] - half)})
    return windows


def process_chunk(job):
    start, end = job
    windows = json.loads((RESULT / "windows.json").read_text())
    grid = json.loads((DRONE / "grid.json").read_text())
    ground = np.load(DRONE / "ground.npz")["ground"]
    scale = json.loads((DRONE / "colour_scale.json").read_text())["scale"]
    t0 = grid["t0"]
    origin = np.array(grid["origin"])
    coarse = grid["cell"]
    side = int(round(WINDOW_M / FINE_M))
    corners = np.array([[item["x0"], item["y0"]] for item in windows])
    owner = np.full(ground.shape, -1, np.int32)
    for number, (x0, y0) in enumerate(corners):
        ix0 = int((x0 - origin[0]) / coarse)
        iy0 = int((y0 - origin[1]) / coarse)
        span = int(WINDOW_M / coarse)
        owner[max(iy0, 0):iy0 + span, max(ix0, 0):ix0 + span] = number
    shape = (len(windows), side, side)
    result = {"n": np.zeros(shape), "refl": np.zeros(shape), "rgb": np.zeros(shape + (3,)), "z": np.zeros(shape), "zmin": np.full(shape, np.nan)}
    source = open_source(str(SLAM_OSF))
    lut = core.XYZLut(source[start][0].sensor_info)
    for index in range(start, end):
        frame = source[index][0]
        rng = frame.field("RANGE")
        distance = rng.astype(np.float64) / 1000.0
        valid = (distance > MIN_RANGE_M) & (distance < MAX_RANGE_M)
        xyz = lut(rng)
        poses = np.asarray(frame.body_to_world).reshape(-1, 4, 4)
        world = np.einsum("wij,hwj->hwi", poses[:, :3, :3], xyz) + poses[None, :, :3, 3]
        points = world[valid]
        refl = frame.field("REFLECTIVITY")[valid].astype(np.float64)
        rgb = np.clip(frame.field("RGB")[valid].astype(np.float64) / scale, 0, 1)
        ix = np.floor((points[:, 0] - origin[0]) / coarse).astype(np.int64)
        iy = np.floor((points[:, 1] - origin[1]) / coarse).astype(np.int64)
        inside = (ix >= 0) & (iy >= 0) & (ix < ground.shape[1]) & (iy < ground.shape[0])
        ix, iy, points, refl, rgb = ix[inside], iy[inside], points[inside], refl[inside], rgb[inside]
        number = owner[iy, ix]
        level = ground[iy, ix]
        keep = (number >= 0) & np.isfinite(level) & (points[:, 2] > level - GROUND_BELOW_M) & (points[:, 2] < level + GROUND_ABOVE_M)
        number, points, refl, rgb = number[keep], points[keep], refl[keep], rgb[keep]
        fx = np.floor((points[:, 0] - corners[number, 0]) / FINE_M).astype(np.int64)
        fy = np.floor((points[:, 1] - corners[number, 1]) / FINE_M).astype(np.int64)
        good = (fx >= 0) & (fy >= 0) & (fx < side) & (fy < side)
        cell = (number[good], fy[good], fx[good])
        np.add.at(result["n"], cell, 1)
        np.add.at(result["refl"], cell, refl[good])
        np.add.at(result["z"], cell, points[good, 2])
        for channel in range(3):
            np.add.at(result["rgb"][..., channel], cell, rgb[good, channel])
        np.fmin.at(result["zmin"], cell, points[good, 2])
    return result


def to_metres(lonlat):
    x = np.radians(lonlat[:, 0] - LON0) * EARTH_M * np.cos(np.radians(LAT0))
    y = np.radians(lonlat[:, 1] - LAT0) * EARTH_M
    return np.stack([x, y], axis=1)


if __name__ == "__main__":
    main()
