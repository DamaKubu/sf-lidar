"""Bike game blocks from the Ouster Rev8 (OS1 Max, OS-1-256-RGB) recordings (out/streets/game_rev8/).

Every point keeps its own native colour: the RGB field of each return, not a colour map. Steps:
  scan <drive>   all frames of the SLAM-posed OSF, every return 1-35 m, into 5 cm voxels per 20 m strip of the drive:
                 hit count, frames hit, mean reflectivity and near-IR, range-weighted linear RGB (near hits count more),
                 then a second pass that keeps only colour samples close to the voxel's mean (drops brake-light glow,
                 reflections and passing cars painted over the road) and counts how often each voxel was seen through
                 (free space: a return far behind it in the same pixel). Seen through more often than hit = moving.
  export [N ...] street frame, kinds, kerbs, parked cars, free width / pass class per 0.5 m (the street analysis of the
                 clip blocks b000-b002), range-dependent thinning (5 cm near the rider, 8 cm above / behind the
                 sidewalk), priority sampling to the byte budget, layers PNG as FORMAT.md (+ r, g, b planes).
Output: rev8_layers<N>.png, layers_rev8.json, levels_rev8.json.
Run:  python tools/bike_game_export_rev8.py scan brake_lights | embarcadero | chinatown
      python tools/bike_game_export_rev8.py export [N ...]
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree

import bike_game_export as bge  # noqa: E402
import bike_game_export_layers as bgl  # noqa: E402
import street_corridor as bv  # noqa: E402
import legal_pass as lp  # noqa: E402
import sidewalk_squeeze as ss  # noqa: E402
import street_network as sn  # noqa: E402
from settings import DATA_DIR

ROOT = DATA_DIR
OUT = ROOT / "out" / "streets"
REV8 = OUT / "game_rev8"
CACHE = REV8 / "cache"
SENSOR = "OS1 Max Rev8"
CREDIT = "Ouster public sample data (Ouster Studio), OS1 Max Rev8"
# (clip block, drive, street, from, to, crop along the clip block in m, one_way, recording)
BLOCKS = [("b000", "brake_lights", "Gough St", None, None, (0.0, 135.0), True, "Drive-on-Gough-Street-Brakelights-Signal-change.osf"),
          ("b000", "brake_lights", "Gough St", None, None, (135.0, 230.5), True, "Drive-on-Gough-Street-Brakelights-Signal-change.osf"),
          ("b002", "embarcadero", "The Embarcadero", None, None, (0.0, 189.0), True, "Traffic-lights-on-Embarcadero.osf"),
          ("b001", "chinatown", "Jackson St", None, None, (45.0, 188.0), True, "chinatown.osf"),
          ("b001", "chinatown", "Jackson St", None, None, (188.0, 309.0), True, "chinatown.osf")]
VOXEL_M = 0.05
RANGE_M = (1.0, 35.0)
STRIP_M = 20.0
LOOKUP_CELL_M = 0.5
LOOKUP_REACH_M = 18.0
LOOKUP_PAD_M = 25.0
PATH_STEP_M = 0.5
REDUCE_EVERY = 25
COLOUR_NEAR_M = 8.0          # colour weight 1 / (1 + (range / 8 m)^2)
COLOUR_PERCENTILE = 99
COLOUR_INLIER = 0.35         # second pass: |log ratio| to the voxel mean, every channel
COLOUR_EPS = 0.02
COLOUR_MIN_SHARE = 0.25      # fewer inlier weight than this share of all: keep the plain mean
FREE_STEP = 2                # free-space test on every 2nd frame
FREE_RANGE_M = (2.0, 25.0)
FREE_MARGIN_M = 0.25
FREE_MARGIN_PER_M = 0.03
FREE_WINDOW = (3, 5)         # rows x columns: the voxel is seen through only if all these pixels end behind it
MIN_FREE = 2
MOVING_ABOVE_M = 0.15        # free-space flags only count above the road (grazing rays "see through" the asphalt)
WORKERS = 30
THIN_NEAR_M = 0.05
THIN_FAR_M = 0.08
NEAR_BEYOND_KERB_M = 2.5
NEAR_TOP_M = 3.5
FEATURE_CELL_M = 0.1
PRIORITY = {"near": 1.0, "far": 0.35, "moving": 0.12}
MAX_BYTES = 5_000_000
START_POINTS = 640_000
POINT_STEP = 0.94
GAMMA = 1 / 2.2
WHITE_BALANCE = 0.5          # half-way to a neutral grey road (asphalt median), per block
NIR_MEDIAN_BYTE = 0.5        # near-IR scale: the median point maps to sqrt 0.5 (byte ~128)
COLUMNS = ["n", "nfr", "refl", "nir", "w", "r", "g", "b"]
ROBUST = ["rw", "rr", "rg", "rb", "free"]

WORK = {}


def main():
    REV8.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "scan":
        scan(sys.argv[2])
    elif sys.argv[1] == "selftest":
        selftest(sys.argv[2])
    else:
        export([int(a) for a in sys.argv[2:]])


# ---------------------------------------------------------------- scan: per-strip voxels with own colour

def scan(drive):
    from ouster.sdk import open_source
    started = time.time()
    osf = ROOT / "out" / drive / f"{drive}_slam.osf"
    source = open_source(str(osf))
    count = len(source)
    scale = colour_scale(source, count)
    lookup = path_lookup(np.load(ROOT / "out" / drive / "poses.npy")[:, :3, 3])
    frame_s = lookup_s(lookup, np.load(ROOT / "out" / drive / "poses.npy")[:, :3, 3])
    length = float(lookup["s_max"])
    jobs = []
    for k in range(int(np.ceil(length / STRIP_M))):
        s0, s1 = k * STRIP_M, (k + 1) * STRIP_M
        frames = np.flatnonzero((frame_s >= s0 - RANGE_M[1]) & (frame_s < s1 + RANGE_M[1]) & (frame_s >= 0))
        if len(frames):
            jobs.append((drive, k, s0, s1, frames.tolist()))
    print(f"{drive}: {count} frames, path {length:.0f} m, {len(jobs)} strips, colour scale {scale:.2f}", flush=True)
    with Pool(min(WORKERS, len(jobs)), initializer=scan_init, initargs=(str(osf), lookup, scale)) as pool:
        files = pool.map(scan_strip, jobs)
    meta = {"drive": drive, "frames": count, "scale": scale, "strips": [str(f.name) for f in files], "voxel_m": VOXEL_M}
    (CACHE / f"{drive}_scan.json").write_text(json.dumps(meta, indent=1))
    print(f"{drive}: done in {time.time() - started:.0f} s", flush=True)


def colour_scale(source, count):
    samples = []
    for index in np.linspace(0, count - 1, 8).astype(int):
        rgb = source[int(index)][0].field("RGB").astype(np.float32)
        samples.append(np.percentile(rgb[rgb > 0], COLOUR_PERCENTILE))
    return float(np.median(samples))


def path_lookup(positions):
    """0.5 m grid around the drive: distance along the drive of the nearest path point (-1 further than 18 m)."""
    steps = np.linalg.norm(np.diff(positions[:, :2], axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(steps)])
    keep = np.concatenate([[True], steps > 1e-3])
    samples = np.arange(0.0, along[keep][-1], PATH_STEP_M)
    xy = np.stack([np.interp(samples, along[keep], positions[keep, 0]), np.interp(samples, along[keep], positions[keep, 1])], axis=1)
    low = xy.min(axis=0) - LOOKUP_PAD_M
    high = xy.max(axis=0) + LOOKUP_PAD_M
    shape = np.ceil((high - low) / LOOKUP_CELL_M).astype(int)
    gx, gy = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    centres = np.stack([gx.ravel(), gy.ravel()], axis=1) * LOOKUP_CELL_M + low + LOOKUP_CELL_M / 2
    distance, nearest = cKDTree(xy).query(centres, workers=-1)
    table = np.where(distance < LOOKUP_REACH_M, samples[nearest], -1.0).astype(np.float32).reshape(shape)
    return {"low": low, "table": table, "s_max": samples[-1]}


def lookup_s(lookup, xyz):
    cell = np.floor((np.asarray(xyz)[:, :2] - lookup["low"]) / LOOKUP_CELL_M).astype(np.int64)
    shape = lookup["table"].shape
    inside = (cell[:, 0] >= 0) & (cell[:, 0] < shape[0]) & (cell[:, 1] >= 0) & (cell[:, 1] < shape[1])
    out = np.full(len(cell), -1.0, np.float32)
    out[inside] = lookup["table"][cell[inside, 0], cell[inside, 1]]
    return out


def voxel_keys(xyz):
    cells = np.floor(xyz / VOXEL_M).astype(np.int64) + (1 << 20)
    return (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]


def scan_init(path, lookup, scale):
    from ouster.sdk import core, open_source
    source = open_source(path)
    info = source[0][0].sensor_info
    lut = core.XYZLut(info)
    height, width = info.format.pixels_per_column, info.format.columns_per_frame
    far = lut(np.full((height, width), 100_000, np.uint32)).astype(np.float64)
    close = lut(np.full((height, width), 1_000, np.uint32)).astype(np.float64)
    direction = (far - close) / 99.0
    offset = close - direction
    azimuth = np.arctan2(direction[..., 1], direction[..., 0])
    elevation = np.arcsin(direction[..., 2]).mean(axis=1)
    step = 2 * np.pi / width
    columns = np.arange(width)
    slope = np.sign(np.mean(np.angle(np.exp(1j * np.diff(azimuth, axis=1)))))
    phase = np.angle(np.mean(np.exp(1j * (azimuth - slope * step * columns[None, :])), axis=1))
    WORK.update({"source": source, "lut": lut, "lookup": lookup, "scale": scale, "height": height, "width": width,
                 "elevation": elevation, "phase": phase, "offset": offset, "slope": slope, "step": step})


def frame_points(index, s0, s1):
    """World points of one frame whose voxel lies in the strip: keys, range, reflectivity, near-IR, linear RGB."""
    frame = WORK["source"][index][0]
    poses = np.asarray(frame.body_to_world).reshape(-1, 4, 4)
    rng = frame.field("RANGE")
    distance = rng.astype(np.float64) / 1000.0
    valid = (distance > RANGE_M[0]) & (distance < RANGE_M[1])
    world = (np.einsum("wij,hwj->hwi", poses[:, :3, :3], WORK["lut"](rng)) + poses[None, :, :3, 3])[valid]
    keys = voxel_keys(world)
    centre = (np.floor(world / VOXEL_M) + 0.5) * VOXEL_M
    s = lookup_s(WORK["lookup"], centre)
    mine = (s >= s0) & (s < s1)
    rgb = frame.field("RGB")[valid][mine].astype(np.float32) / WORK["scale"]
    points = {"key": keys[mine], "range": distance[valid][mine].astype(np.float32),
              "refl": frame.field("REFLECTIVITY")[valid][mine].astype(np.float32),
              "nir": frame.field("NEAR_IR")[valid][mine].astype(np.float32), "rgb": np.clip(rgb, 0, 1.5)}
    return points, frame, poses


def reduce_rows(keys, rows):
    unique, inverse = np.unique(keys, return_inverse=True)
    sums = np.zeros((len(unique), rows.shape[1]), np.float64)
    for column in range(rows.shape[1]):
        sums[:, column] = np.bincount(inverse, weights=rows[:, column], minlength=len(unique))
    return unique, sums


def scan_strip(job):
    drive, number, s0, s1, frames = job
    started = time.time()
    keys_all, sums_all = [], []
    pending_keys, pending_rows = [], []
    for k, index in enumerate(frames):
        p, _, _ = frame_points(index, s0, s1)
        weight = (1.0 / (1.0 + (p["range"] / COLOUR_NEAR_M) ** 2)) * (p["rgb"].sum(axis=1) > 0)
        rows = np.stack([np.ones(len(weight), np.float32), np.zeros(len(weight), np.float32), p["refl"], p["nir"], weight,
                         weight * p["rgb"][:, 0], weight * p["rgb"][:, 1], weight * p["rgb"][:, 2]], axis=1)
        unique, sums = reduce_rows(p["key"], rows)
        sums[:, 1] = 1.0
        pending_keys.append(unique)
        pending_rows.append(sums)
        if len(pending_keys) >= REDUCE_EVERY or k == len(frames) - 1:
            unique, sums = reduce_rows(np.concatenate(pending_keys), np.concatenate(pending_rows))
            keys_all.append(unique)
            sums_all.append(sums)
            pending_keys, pending_rows = [], []
    keys, sums = reduce_rows(np.concatenate(keys_all), np.concatenate(sums_all))
    mean = sums[:, 5:8] / np.maximum(sums[:, 4:5], 1e-9)
    centres = (((keys[:, None] >> np.array([42, 21, 0])) & ((1 << 21) - 1)) - (1 << 20) + 0.5) * VOXEL_M
    robust = np.zeros((len(keys), len(ROBUST)), np.float64)
    for k, index in enumerate(frames):
        p, frame, poses = frame_points(index, s0, s1)
        where = np.searchsorted(keys, p["key"])
        weight = (1.0 / (1.0 + (p["range"] / COLOUR_NEAR_M) ** 2)) * (p["rgb"].sum(axis=1) > 0)
        ratio = np.abs(np.log((p["rgb"] + COLOUR_EPS) / (mean[where] + COLOUR_EPS))).max(axis=1)
        good = weight * (ratio < COLOUR_INLIER)
        robust[:, 0] += np.bincount(where, weights=good, minlength=len(keys))
        for c in range(3):
            robust[:, 1 + c] += np.bincount(where, weights=good * p["rgb"][:, c], minlength=len(keys))
        if index % FREE_STEP == 0:
            free = seen_through(centres, frame, poses)
            robust[free, 4] += 1
    np.savez(CACHE / f"{drive}_strip_{number:03d}.npz", keys=keys, sums=sums.astype(np.float32), robust=robust.astype(np.float32))
    print(f"  strip {number} ({s0:.0f}-{s1:.0f} m): {len(frames)} frames, {len(keys):,} voxels, "
          f"moving candidates {int((robust[:, 4] * FREE_STEP > np.maximum(sums[:, 1], MIN_FREE)).sum()):,}, {time.time() - started:.0f} s", flush=True)
    return CACHE / f"{drive}_strip_{number:03d}.npz"



def seen_through(centres, frame, poses):
    """Indices of voxel centres that this frame saw through: every pixel of a small window around the voxel's pixel
    returned from further away than the voxel (plus a margin). No return (0) never counts as seen through."""
    middle = poses[len(poses) // 2]
    offset = centres - middle[:3, 3]
    near = np.flatnonzero(np.einsum("ij,ij->i", offset, offset) < FREE_RANGE_M[1] ** 2)
    if len(near) == 0:
        return near
    row, column, distance, inside = project(centres[near], poses)
    rng = frame.field("RANGE").astype(np.float32) / 1000.0
    lowest = minimum_filter(rng, size=FREE_WINDOW, mode="wrap")
    behind = lowest[row, column] > distance + FREE_MARGIN_M + FREE_MARGIN_PER_M * distance
    return near[inside & behind & (distance > FREE_RANGE_M[0])]


def project(points, poses):
    """Pixel (row, measurement column) of world points in a frame with per-column poses: first with the middle pose,
    then twice more with the pose of the column found."""
    column = np.full(len(points), len(poses) // 2)
    row = np.full(len(points), len(WORK["elevation"]) // 2)
    beams = WORK["elevation"]
    for _ in range(4):
        local = np.einsum("nji,nj->ni", poses[column, :3, :3], points - poses[column, :3, 3]) - WORK["offset"][row, column]
        distance = np.linalg.norm(local, axis=1)
        elevation = np.arcsin(local[:, 2] / np.maximum(distance, 1e-6))
        row = np.clip(np.searchsorted(-beams, -elevation), 0, len(beams) - 1)
        above = np.clip(row - 1, 0, len(beams) - 1)
        row = np.where(np.abs(beams[above] - elevation) < np.abs(beams[row] - elevation), above, row)
        azimuth = np.arctan2(local[:, 1], local[:, 0])
        turn = np.angle(np.exp(1j * (azimuth - WORK["phase"][row]))) / (WORK["slope"] * WORK["step"])
        column = np.mod(np.round(turn).astype(np.int64), WORK["width"])
    inside = (elevation < beams[0] + 0.004) & (elevation > beams[-1] - 0.004)
    return row, column, distance, inside


def selftest(drive):
    """Project one frame's own returns back into it: share landing on their own pixel (row and column within 1)."""
    from ouster.sdk import open_source
    osf = ROOT / "out" / drive / f"{drive}_slam.osf"
    source = open_source(str(osf))
    scan_init(str(osf), None, 1.0)
    frame = source[len(source) // 2][0]
    poses = np.asarray(frame.body_to_world).reshape(-1, 4, 4)
    rng = frame.field("RANGE")
    world = np.einsum("wij,hwj->hwi", poses[:, :3, :3], WORK["lut"](rng)) + poses[None, :, :3, 3]
    rows, cols = np.nonzero(rng > 3000)
    pick = np.random.default_rng(0).choice(len(rows), 200_000, replace=False)
    row, column, distance, inside = project(world[rows[pick], cols[pick]], poses)
    dc = np.abs(np.mod(column - cols[pick] + WORK["width"] // 2, WORK["width"]) - WORK["width"] // 2)
    print(f"{drive}: row exact {np.mean(row == rows[pick]):.3f} within 1 {np.mean(np.abs(row - rows[pick]) <= 1):.3f}; "
          f"column exact {np.mean(dc == 0):.3f} within 1 {np.mean(dc <= 1):.3f}; range error p50 "
          f"{np.median(np.abs(distance - rng[rows[pick], cols[pick]] / 1000.0)):.3f} m; slope {WORK['slope']}", flush=True)


# ---------------------------------------------------------------- export: street frame, thinning, layers, levels

def export(only):
    blocks = {b["id"]: b for b in json.loads((OUT / "blocks.json").read_text())}
    cars = pd.read_csv(OUT / "parked_vehicles.csv")
    stations = pd.read_csv(OUT / "stations.csv")
    levels_file, layers_file = REV8 / "levels_rev8.json", REV8 / "layers_rev8.json"
    levels = json.loads(levels_file.read_text()) if levels_file.exists() else {"credit": CREDIT, "sensor": SENSOR, "levels": []}
    layers = json.loads(layers_file.read_text()) if layers_file.exists() else {"credit": CREDIT, "format": "FORMAT.md", "levels": {}}
    loaded = {}
    for number, (block_id, drive, street, from_st, to_st, crop, one_way, recording) in enumerate(BLOCKS):
        if only and number not in only:
            continue
        started = time.time()
        if drive not in loaded:
            loaded = {drive: load_voxels(drive)}
        voxels = loaded[drive]
        block = blocks[block_id]
        saved = np.load(OUT / "blocks" / f"{block_id}.npz")
        s0, s1 = crop
        part = street_points(block, voxels, (s0, s1), cars, saved)
        name = level_name(street, from_st, to_st, number, one_way)
        file = f"rev8_layers{number}.png"
        nir_full = float(np.median(part["nir"][~part["moving"]]) / NIR_MEDIAN_BYTE ** 2)
        road = np.median(part["rgb"][(part["kind"] == 0) & ~part["moving"]], axis=0)
        balance = (road.mean() / road) ** WHITE_BALANCE
        cap = START_POINTS
        while True:
            kept = sample(part, cap, number)
            payload, planes = pack(kept, s0, nir_full, balance)
            bge.write_png(REV8 / file, payload)
            size = (REV8 / file).stat().st_size
            if size <= MAX_BYTES:
                break
            print(f"    {size / 1e6:.2f} MB with {cap:,} points, trying fewer", flush=True)
            cap = int(cap * POINT_STEP)
        layers["levels"][str(number)] = {"name": name, "file": file, "points": int(len(kept["s"])), "length": round(s1 - s0, 2),
                                         "planes": planes, "bytes": size, "nir_full": round(nir_full, 1),
                                         "white_balance": np.round(balance, 3).tolist()}
        entry = level_entry(block, saved, part, (s0, s1), cars, stations, one_way)
        entry.update({"name": name, "file": file, "points": int(len(kept["s"])), "street": street, "from": from_st, "to": to_st,
                      "sensor": SENSOR, "recording": recording, "clip_block": block_id, "clip_s": [s0, s1]})
        while len(levels["levels"]) <= number:
            levels["levels"].append(None)
        levels["levels"][number] = entry
        print(f"level {number} {name}: {len(kept['s']):,} of {len(part['s']):,} points, {size / 1e6:.2f} MB, "
              f"moving {int(kept['moving'].sum()):,}, {len(entry['cars'])} cars, pct {entry['pct']}, {time.time() - started:.0f} s", flush=True)
        layers_file.write_text(json.dumps(layers, indent=1))
        levels_file.write_text(json.dumps(levels))


def level_name(street, from_st, to_st, number, one_way):
    if from_st is None:
        same = [b for b in BLOCKS if b[2] == street]
        part = [b for b in range(len(BLOCKS)) if BLOCKS[b][2] == street].index(number) + 1
        name = f"{street} · Rev8 colour" + (f" {part}/{len(same)}" if len(same) > 1 else "")
    else:
        name = f"{street} · {from_st}–{to_st}"
    if one_way:
        name += " (one-way)"
    return name


def load_voxels(drive):
    meta = json.loads((CACHE / f"{drive}_scan.json").read_text())
    keys, sums, robust = [], [], []
    for file in meta["strips"]:
        data = np.load(CACHE / file)
        keys.append(data["keys"])
        sums.append(data["sums"])
        robust.append(data["robust"])
    keys = np.concatenate(keys)
    sums = np.concatenate(sums).astype(np.float64)
    robust = np.concatenate(robust).astype(np.float64)
    cells = ((keys[:, None] >> np.array([42, 21, 0])) & ((1 << 21) - 1)) - (1 << 20)
    xyz = sn.to_enu_frame((cells + 0.5) * VOXEL_M, json.loads((sn.CACHE / f"{drive}_georef.json").read_text()))
    n = sums[:, 0]
    mean = sums[:, 5:8] / np.maximum(sums[:, 4:5], 1e-9)
    trimmed = robust[:, 1:4] / np.maximum(robust[:, 0:1], 1e-9)
    use = robust[:, 0] >= COLOUR_MIN_SHARE * sums[:, 4]
    colour = np.where(use[:, None], trimmed, mean)
    moving = robust[:, 4] * FREE_STEP > np.maximum(sums[:, 1], MIN_FREE)
    print(f"{drive}: {len(keys):,} voxels, trimmed colour on {100 * use.mean():.1f} %, seen-through (moving) {100 * moving.mean():.2f} %", flush=True)
    return {"xyz": xyz, "n": n, "frames": sums[:, 1], "refl": sums[:, 2] / n, "nir": sums[:, 3] / n, "rgb": colour,
            "coloured": sums[:, 4] > 0, "free_moving": moving}


def street_points(block, voxels, window, cars, saved):
    """bike_game_export_layers.street_points with the voxels' own colour and the free-space moving flag."""
    path_xyz = np.asarray(block["path"])
    poses = np.tile(np.eye(4), (len(path_xyz), 1, 1))
    poses[:, :3, 3] = path_xyz
    path = ss.Trajectory(poses)
    base, _ = bgl.reference_points(block, path_xyz)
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
    part = {"s": s[pick], "d": d[pick], "z": above[corridor], "n": voxels["n"][pick], "refl": voxels["refl"][pick],
            "nir": voxels["nir"][pick], "rgb": voxels["rgb"][pick], "through": np.zeros(len(pick)),
            "behind": np.zeros(len(pick), bool), "curb": curb[corridor]}
    part["moving"] = voxels["free_moving"][pick] & (part["z"] > MOVING_ABOVE_M)
    kind = np.zeros(len(pick), np.uint8)
    kind[(np.abs(part["d"]) > part["curb"]) & (part["z"] < 0.4)] = 1
    kind[part["z"] >= 0.25] = 2
    for _, car in cars[cars["block"] == block["id"]].iterrows():
        sign = 1 if car["side"] == "left" else -1
        lowd, highd = sorted((sign * car["inner_m"], sign * car["outer_m"]))
        kind[(part["s"] > car["s_start"]) & (part["s"] < car["s_end"]) & (part["d"] > lowd - 0.2) & (part["d"] < highd + 0.2)
             & (part["z"] > 0.15) & (part["z"] < 2.8)] = 3
    part["kind"] = kind
    part["moving"] = part["moving"] & (kind != 3)
    coloured = voxels["coloured"][pick]
    print(f"    {len(pick):,} corridor voxels, moving {int(part['moving'].sum()):,}, without colour {int((~coloured).sum()):,}", flush=True)
    return {k: v[coloured] for k, v in part.items()}


def sample(part, cap, number):
    """Range-dependent thinning (5 cm cells near the rider, 8 cm above / behind the sidewalk; the best-observed voxel per
    cell), then priority sampling down to cap: near points first, far ones next, moving ones last."""
    near = (np.abs(part["d"]) < part["curb"] + NEAR_BEYOND_KERB_M) & (part["z"] < NEAR_TOP_M)
    order = np.argsort(-part["n"], kind="stable")
    chosen = []
    for zone, size in ((near, THIN_NEAR_M), (~near, THIN_FAR_M)):
        index = order[zone[order]]
        cells = np.floor(np.stack([part["s"][index], part["d"][index], part["z"][index]], axis=1) / size).astype(np.int64)
        _, first = np.unique(cells, axis=0, return_index=True)
        chosen.append(index[first])
    chosen = np.concatenate(chosen)
    if len(chosen) > cap:
        weight = np.where(near[chosen], PRIORITY["near"], PRIORITY["far"])
        weight = np.where(part["moving"][chosen], PRIORITY["moving"], weight)
        u = np.random.default_rng(number).random(len(chosen))
        score = np.log(u) / weight
        chosen = chosen[np.argpartition(-score, cap)[:cap]]
    kept = {k: v[chosen] for k, v in part.items()}
    kept["normal"] = bgl.normals(kept)
    order = np.lexsort((kept["z"], kept["d"], np.floor(kept["s"] / 2.0)))
    return {k: v[order] for k, v in kept.items()}


def tone(rgb):
    return np.clip(rgb, 0, 1) ** GAMMA * 255


def pack(part, s0, nir_full, balance):
    cm = np.stack([np.round((part["s"] - s0) * 100), np.round(part["d"] * 100), np.round(part["z"] * 100)]).astype(np.int16)
    flags = part["kind"].astype(np.uint8) | (part["moving"].astype(np.uint8) * bgl.MOVING_BIT) | (part["behind"].astype(np.uint8) * bgl.BEHIND_BIT)
    colour = tone(part["rgb"] * balance)
    planes = [bgl.byte(part["refl"]), bgl.byte(255 * np.sqrt(np.clip(part["nir"] / nir_full, 0, 1))), bgl.byte(255 * part["through"]), flags,
              bgl.octahedral(part["normal"]), bgl.byte(colour[:, 0]), bgl.byte(colour[:, 1]), bgl.byte(colour[:, 2])]
    return cm.tobytes() + np.stack(planes).tobytes(), list(bgl.PLANES) + list(bgl.RGB_PLANES)


def level_entry(block, saved, part, window, cars, stations, one_way):
    """bike_game_export_more.export_level for a crop of a clip block, scene features from the Rev8 points."""
    s0, s1 = window
    static = ~part["moving"]
    cells = np.floor(np.stack([part["s"][static], part["d"][static], part["z"][static]], axis=1) / FEATURE_CELL_M).astype(np.int64)
    _, first = np.unique(cells, axis=0, return_index=True)
    pick = np.flatnonzero(static)[first]
    scene = bge.features({k: part[k][pick] for k in ("s", "d", "z", "kind")}, saved, s0, s1)
    rows = (saved["station"] >= s0) & (saved["station"] <= s1)
    mine = stations[(stations["block"] == block["id"]) & stations["s"].between(s0, s1)]
    parked = cars[(cars["block"] == block["id"]) & (cars["s_end"] > s0) & (cars["s_start"] < s1)]
    if one_way:
        free, cls = mine["clear_width_m"], mine["category"]
    else:
        free, cls = mine["half_right_m"], mine["category_right_dir"]
    measured = mine["measured"].astype(bool).to_numpy()
    counted = cls.astype(int).to_numpy()[measured]
    shares = np.bincount(counted, minlength=3) / max(len(counted), 1) * 100
    return {"length": round(s1 - s0, 2), "one_way": one_way, "colour_scan": True,
            "kerb_step": 0.25, "kerb_left": np.round(saved["left"][rows], 3).tolist(), "kerb_right": np.round(saved["right"][rows], 3).tolist(),
            "cars": [{"side": c["side"], "s0": round(max(c["s_start"] - s0, 0.0), 2), "s1": round(min(c["s_end"] - s0, s1 - s0), 2),
                      "inner": round(c["inner_m"], 2), "outer": round(c["outer_m"], 2), "h": round(min(c["height_m"], 2.2), 2)}
                     for _, c in parked.iterrows()],
            "stations": {"s": np.round(mine["s"].to_numpy() - s0, 2).tolist(), "free": np.round(free.to_numpy(), 2).tolist(),
                         "cls": cls.astype(int).tolist(), "measured": measured.tolist()},
            "pct": [round(float(v), 1) for v in shares],
            "kerb_to_kerb": float(np.median(mine["kerb_to_kerb_m"].to_numpy()[measured])) if measured.any() else None,
            "scene": scene}


if __name__ == "__main__":
    main()
