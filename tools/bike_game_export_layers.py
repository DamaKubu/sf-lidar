"""Richer point layers for the bike game (out/streets/game_layers/).

Same six blocks, street frame and int16 centimetre positions as bike_game_export.py (so the dots line up with
levels.json), but rebuilt from the raw frames at 5 cm with both returns, so every point carries lidar attributes:
calibrated reflectivity, near-IR ambient, see-through share (dual return), moving flag, kind, surface normal
(and the colour scan's RGB on the Chinatown block). Byte layout: FORMAT.md written next to the files.
Run:  python tools/bike_game_export_layers.py [level ...]
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import bike_game_export as bge  # noqa: E402
import street_corridor as bv  # noqa: E402
import legal_pass as lp  # noqa: E402
import sidewalk_squeeze as ss  # noqa: E402
import street_network as sn  # noqa: E402
from settings import DATA_DIR

ROOT = DATA_DIR
OUT = ROOT / "out" / "streets"
LAYERS = OUT / "game_layers"
PACIFIC_OSF = sn.TREES_CACHE / "pacific_opt.osf"
CHINATOWN_OSF = ROOT / "out" / "chinatown" / "chinatown_slam.osf"
VOXEL_M = 0.05           # raw hits gathered per 5 cm voxel (the passes behind the current levels used 10 cm)
THIN_M = 0.065           # one point per 6.5 cm cell in the street frame (current levels: 12 cm)
MAX_POINTS = {"pacific": 600_000, "chinatown": 480_000}  # random cap after thinning: ~6.3 bytes a point in the PNG, under 4 MB a block
RANGE_M = (1.5, 30.0)    # same window as the passes
FRAME_MARGIN = 20        # frames before/after the block's time span, as street_network.build_passes
CHUNK_FRAMES = 6
WORKERS = 24
NORMAL_K = 12
SENSOR_HEIGHT_M = 2.0    # normals are flipped to face a sensor on the drive line this high above the road
MAP_MATCH_M = 0.15       # Chinatown: voxels further than this from the static colour map count as moving
NIR_FULL = {"pacific": 700.0, "chinatown": 6000.0}   # NEAR_IR photon counts mapped to 255 (sqrt curve)
COLUMNS = ["n", "n2", "through", "moving", "refl", "nir"]
PLANES = ["refl", "nir", "through", "flags", "normal"]
RGB_PLANES = ["r", "g", "b"]
KIND_BITS = 3
MOVING_BIT = 4
BEHIND_BIT = 8

WORK = {}


def main():
    LAYERS.mkdir(parents=True, exist_ok=True)
    only = [int(a) for a in sys.argv[1:]]
    blocks = {b["id"]: b for b in json.loads((OUT / "blocks.json").read_text())}
    cars = pd.read_csv(OUT / "parked_vehicles.csv")
    index_file = LAYERS / "layers.json"
    meta = json.loads(index_file.read_text()) if index_file.exists() else {"levels": {}}
    for number, (block_id, name, crop) in enumerate(bge.LEVELS):
        if only and number not in only:
            continue
        started = time.time()
        block = blocks[block_id]
        saved = np.load(OUT / "blocks" / f"{block_id}.npz")
        length = float(saved["station"][-1] + 0.125)
        s0, s1 = crop if crop else (0.0, length)
        voxels = scan_block(block)
        part = street_points(block, voxels, (s0, s1), cars, saved)
        part = thin(part, number, block["drive"])
        payload, planes = pack(part, s0)
        file = f"layers{number}.png"
        bge.write_png(LAYERS / file, payload)
        size = (LAYERS / file).stat().st_size
        meta["levels"][str(number)] = {"name": name, "file": file, "points": int(len(part["s"])), "length": round(s1 - s0, 2),
                                       "planes": planes, "bytes": size}
        print(f"level {number} {name}: {len(part['s']):,} points, {size / 1e6:.2f} MB, "
              f"moving {int(part['moving'].sum()):,}, behind {int(part['behind'].sum()):,}, {time.time() - started:.0f} s", flush=True)
        describe(part)
    meta.update({"credit": "Ouster public sample data", "thin_m": THIN_M, "voxel_m": VOXEL_M, "nir_full": NIR_FULL, "format": "FORMAT.md"})
    index_file.write_text(json.dumps(meta, indent=1))


def scan_block(block):
    """Per 5 cm voxel (world frame of levels.json): hit counts and attribute means from both returns of the block's pass."""
    if block["drive"] == "pacific":
        times = np.load(sn.TREES_CACHE / "pacific_path.npy")[:, 3]
        low = max(int(np.searchsorted(times, block["t"][0])) - FRAME_MARGIN, 0)
        high = min(int(np.searchsorted(times, block["t"][1])) + FRAME_MARGIN, len(times))
        path, frames = PACIFIC_OSF, np.arange(low, high)
    else:
        from ouster.sdk import open_source
        path, frames = CHINATOWN_OSF, np.arange(len(open_source(str(CHINATOWN_OSF))))
    chunks = [c.tolist() for c in np.array_split(frames, max(1, len(frames) // CHUNK_FRAMES))]
    with Pool(WORKERS, initializer=scan_init, initargs=(str(path), block["drive"])) as pool:
        results = pool.map(scan_worker, chunks)
    keys = np.concatenate([r[0] for r in results])
    sums = np.concatenate([r[1] for r in results])
    unique, inverse = np.unique(keys, return_inverse=True)
    total = np.zeros((len(unique), sums.shape[1]), np.float64)
    for column in range(sums.shape[1]):
        total[:, column] = np.bincount(inverse, weights=sums[:, column], minlength=len(unique))
    xyz = sn.occ_centres_at(unique, VOXEL_M)
    if block["drive"] == "pacific":
        georef = json.loads((sn.TREES_CACHE / "pacific_georef.json").read_text())
        xyz = xyz @ np.array(georef["level"]).T
        xyz[:, :2] = xyz[:, :2] @ np.array(georef["rotation"]).T + np.array(georef["shift"])
        xyz = sn.apply_icp(xyz)
    else:
        xyz = sn.to_enu_frame(xyz, json.loads((sn.CACHE / f"{block['drive']}_georef.json").read_text()))
    out = {"xyz": xyz}
    for column, name in enumerate(COLUMNS):
        out[name] = total[:, column]
    print(f"  {block['id']}: {len(frames)} frames, {len(keys):,} chunk voxels, {len(unique):,} voxels", flush=True)
    return out


def scan_init(path, drive):
    from ouster.sdk import core, open_source
    source = open_source(path)
    WORK["source"] = source
    WORK["lut"] = core.XYZLut(source[0][0].sensor_info)
    WORK["drive"] = drive
    WORK["dynamic"] = np.load(sn.CACHE / "pacific_dynamic_keys.npy") if drive == "pacific" else None


def scan_worker(frames):
    source, lut = WORK["source"], WORK["lut"]
    keys_all, rows_all = [], []
    for index in frames:
        frame = source[index][0]
        poses = np.asarray(frame.body_to_world).reshape(-1, 4, 4)
        dual = "RANGE2" in frame.fields
        nir = frame.field("NEAR_IR").astype(np.float32)
        second = frame.field("RANGE2") > 0 if dual else np.zeros(nir.shape, bool)
        returns = [("RANGE", "REFLECTIVITY", 1)]
        if dual:
            returns.append(("RANGE2", "REFLECTIVITY2", 2))
        for range_name, refl_name, ret in returns:
            rng = frame.field(range_name)
            distance = rng.astype(np.float64) / 1000.0
            valid = (distance > RANGE_M[0]) & (distance < RANGE_M[1])
            world = (np.einsum("wij,hwj->hwi", poses[:, :3, :3], lut(rng)) + poses[None, :, :3, 3])[valid]
            if WORK["dynamic"] is not None:
                moving = np.isin(sn.occ_keys(world), WORK["dynamic"])
            else:
                moving = np.zeros(len(world), bool)
            if ret == 2:
                through = np.ones(len(world), np.float32)
            else:
                through = second[valid].astype(np.float32)
            cells = np.floor(world / VOXEL_M).astype(np.int64) + (1 << 20)
            keys_all.append((cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2])
            rows_all.append(np.stack([np.ones(len(world), np.float32), np.full(len(world), float(ret == 2), np.float32), through,
                                      moving.astype(np.float32), frame.field(refl_name)[valid].astype(np.float32), nir[valid]], axis=1))
    keys = np.concatenate(keys_all)
    rows = np.concatenate(rows_all)
    unique, inverse = np.unique(keys, return_inverse=True)
    sums = np.zeros((len(unique), rows.shape[1]), np.float64)
    for column in range(rows.shape[1]):
        sums[:, column] = np.bincount(inverse, weights=rows[:, column], minlength=len(unique))
    return unique, sums


def street_points(block, voxels, window, cars, saved):
    """bikes_video.tour_block for the voxels: street frame, corridor crop and kinds. The road level comes from the same
    points the current levels were cut from, so z (height above the road) matches them."""
    path_xyz = np.asarray(block["path"])
    poses = np.tile(np.eye(4), (len(path_xyz), 1, 1))
    poses[:, :3, 3] = path_xyz
    path = ss.Trajectory(poses)
    base, base_rgb = reference_points(block, path_xyz)
    grid = ss.Grid(path.length)
    bs, bd, bh = path.local(base)
    inside = (bs >= 0) & (bs <= path.length) & (np.abs(bd) < ss.MAX_OFFSET) & (bh > -4) & (bh < 12)
    road = lp.road_level(grid, grid.lowest(bs[inside], bd[inside], bh[inside]))
    s, d, h = path.local(voxels["xyz"])
    keep = (s >= window[0]) & (s <= window[1]) & (np.abs(d) < ss.MAX_OFFSET) & (h > -4) & (h < 12)
    row, _ = grid.index(s[keep], d[keep])
    above = h[keep] - road[row]
    curb = np.where(d[keep] > 0, saved["left"][row], saved["right"][row])
    corridor = (np.abs(d[keep]) < curb + bv.CORRIDOR_SIDEWALK_M) & (above < bv.CORRIDOR_TOP_M) & (above > -0.5)
    pick = np.flatnonzero(keep)[corridor]
    part = {"s": s[pick], "d": d[pick], "z": above[corridor]}
    n = voxels["n"][pick]
    part["n"] = n
    part["refl"] = voxels["refl"][pick] / n
    part["nir"] = voxels["nir"][pick] / n
    part["through"] = voxels["through"][pick] / n
    part["behind"] = voxels["n2"][pick] >= n
    part["moving"] = voxels["moving"][pick] * 2 > n
    curb = curb[corridor]
    kind = np.zeros(len(pick), np.uint8)
    kind[(np.abs(part["d"]) > curb) & (part["z"] < 0.4)] = 1
    kind[part["z"] >= 0.25] = 2
    for _, car in cars[cars["block"] == block["id"]].iterrows():
        sign = 1 if car["side"] == "left" else -1
        lowd, highd = sorted((sign * car["inner_m"], sign * car["outer_m"]))
        kind[(part["s"] > car["s_start"]) & (part["s"] < car["s_end"]) & (part["d"] > lowd - 0.2) & (part["d"] < highd + 0.2)
             & (part["z"] > 0.15) & (part["z"] < 2.8)] = 3
    part["kind"] = kind
    if base_rgb is not None:
        distance, nearest = cKDTree(base).query(voxels["xyz"][pick], workers=-1)
        part["rgb"] = base_rgb[nearest]
        part["moving"] = part["moving"] | (distance > MAP_MATCH_M)
    return part


def reference_points(block, path_xyz):
    """The points bike_game_export.py used for this block (road level, Chinatown colours)."""
    if block["drive"] == "pacific":
        return np.load(sn.CACHE / "passes" / f"{sn.pass_key(block)}.npz")["xyz"].astype(np.float64), None
    import open3d as o3d
    cloud = o3d.io.read_point_cloud(str(ROOT / "out" / block["drive"] / "map.ply"))
    xyz, rgb = np.asarray(cloud.points), np.asarray(cloud.colors).astype(np.float32)
    lo, hi = path_xyz[:, :2].min(axis=0) - 30, path_xyz[:, :2].max(axis=0) + 30
    box = np.all((xyz[:, :2] > lo) & (xyz[:, :2] < hi), axis=1)
    return xyz[box], rgb[box]


def thin(part, number, drive):
    """One point per THIN_M cell (the best-observed voxel wins), random cap, normals, then sorted along the street."""
    order = np.argsort(-part["n"], kind="stable")
    part = {k: v[order] for k, v in part.items()}
    cells = np.floor(np.stack([part["s"], part["d"], part["z"]], axis=1) / THIN_M).astype(np.int64)
    _, first = np.unique(cells, axis=0, return_index=True)
    part = {k: v[first] for k, v in part.items()}
    print(f"    {len(part['s']):,} points after {THIN_M} m thinning", flush=True)
    if len(part["s"]) > MAX_POINTS[drive]:
        pick = np.random.default_rng(number).choice(len(part["s"]), MAX_POINTS[drive], replace=False)
        part = {k: v[pick] for k, v in part.items()}
    part["normal"] = normals(part)
    order = np.lexsort((part["z"], part["d"], np.floor(part["s"] / 2.0)))
    return {k: v[order] for k, v in part.items()}


def normals(part):
    """PCA normal of the NORMAL_K nearest points, flipped to face a sensor on the drive line."""
    xyz = np.stack([part["s"], part["d"], part["z"]], axis=1)
    _, near = cKDTree(xyz).query(xyz, k=NORMAL_K, workers=-1)
    local = xyz[near] - xyz[near].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", local, local)
    _, vectors = np.linalg.eigh(cov)
    normal = vectors[:, :, 0]
    sensor = np.stack([part["s"], np.zeros(len(xyz)), np.full(len(xyz), SENSOR_HEIGHT_M)], axis=1)
    flip = np.sum(normal * (sensor - xyz), axis=1) < 0
    normal[flip] *= -1
    return normal


def pack(part, s0):
    """int16 s, d, z planes (cm, as the current levels), then one uint8 plane per attribute."""
    drive = "chinatown" if "rgb" in part else "pacific"
    cm = np.stack([np.round((part["s"] - s0) * 100), np.round(part["d"] * 100), np.round(part["z"] * 100)]).astype(np.int16)
    flags = part["kind"].astype(np.uint8) | (part["moving"].astype(np.uint8) * MOVING_BIT) | (part["behind"].astype(np.uint8) * BEHIND_BIT)
    planes = [byte(part["refl"]), byte(255 * np.sqrt(np.clip(part["nir"] / NIR_FULL[drive], 0, 1))), byte(255 * part["through"]), flags,
              octahedral(part["normal"])]
    names = list(PLANES)
    if "rgb" in part:
        rgb = np.clip(part["rgb"] * 1.08, 0, 1) * 255
        planes += [byte(rgb[:, 0]), byte(rgb[:, 1]), byte(rgb[:, 2])]
        names += RGB_PLANES
    return cm.tobytes() + np.stack(planes).tobytes(), names


def octahedral(normal):
    """Unit normal (s, d, z) to one byte: octahedral map, u in the high 4 bits, v in the low 4 bits, 0..15 for -1..1."""
    n = normal / np.sum(np.abs(normal), axis=1, keepdims=True)
    u, v = n[:, 0].copy(), n[:, 1].copy()
    low = n[:, 2] < 0
    u[low] = (1 - np.abs(n[low, 1])) * np.sign(n[low, 0] + 1e-12)
    v[low] = (1 - np.abs(n[low, 0])) * np.sign(n[low, 1] + 1e-12)
    return (byte((u + 1) * 7.5) << 4) | byte((v + 1) * 7.5)


def byte(values):
    return np.clip(np.round(values), 0, 255).astype(np.uint8)


def describe(part):
    for name in ("refl", "nir", "through", "n"):
        p = np.percentile(part[name], [1, 50, 90, 99])
        print(f"    {name:8s} p1 {p[0]:8.1f}  p50 {p[1]:8.1f}  p90 {p[2]:8.1f}  p99 {p[3]:8.1f}", flush=True)
    print(f"    kinds {np.bincount(part['kind'], minlength=4).tolist()}", flush=True)


if __name__ == "__main__":
    main()
