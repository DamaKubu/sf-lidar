"""Final video: static native-colour scene and live (moving) points per drive -> out/final_video/scene/<drive>_{static,live}.npz."""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates, median_filter, uniform_filter
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bike_game_export_rev8 as rev8
from sidewalk_squeeze import STEP, Trajectory
from settings import DATA_DIR

ROOT = DATA_DIR
OUT = ROOT / "out"
SCENE = OUT / "final_video" / "scene"
FACADE_MARGIN_M = 0.45
NO_FACADE_M = 5.0
LANE_TOP_M = 3.6
LANE_BOTTOM_M = 0.075
GROUND_M = 0.075
PARKED_DEPTH_M = 2.3
NEIGHBOURS = 7
MAX_SPACING_M = 0.22
LIVE_RANGE_M = (1.8, 34.0)
WORK = {}


def main():
    SCENE.mkdir(parents=True, exist_ok=True)
    for drive in sys.argv[1:]:
        started = time.time()
        scene = static_scene(drive)
        print(drive, "static", f"{len(scene['xyz']):,}", f"{time.time() - started:.0f} s", flush=True)
        live_points(drive)
        print(drive, "done", f"{time.time() - started:.0f} s", flush=True)


def limits(drive, path):
    st = pd.read_csv(OUT / "parking" / f"{drive}_final" / "stations.csv")
    n = int(path.length / STEP) + 2
    out = {}
    grid = (np.arange(n) + 0.5) * STEP
    for side in ("left", "right"):
        curb = np.interp(grid, st["s"], st[side + "_curb_m"].interpolate(limit_direction="both"))
        walk = np.interp(grid, st["s"], st[side + "_sidewalk_m"].interpolate(limit_direction="both").fillna(NO_FACADE_M))
        inner = np.interp(grid, st["s"], (st[side + "_car_inner_m"]).fillna(st[side + "_curb_m"]).interpolate(limit_direction="both"))
        walk = median_filter(walk, 9)
        lane = np.minimum(inner - 0.1, curb - PARKED_DEPTH_M) if drive != "embarcadero" else curb - 0.3
        out[side] = {"curb": curb, "face": curb + walk, "lane": np.maximum(lane, 1.2)}
    zone = np.interp(grid, st["s"], st["in_zone"].astype(float)) > 0.5
    out["zone"] = zone
    return out


def static_scene(drive):
    meta = json.loads((rev8.CACHE / f"{drive}_scan.json").read_text())
    keys, sums, robust = [], [], []
    for file in meta["strips"]:
        data = np.load(rev8.CACHE / file)
        keys.append(data["keys"]); sums.append(data["sums"]); robust.append(data["robust"])
    keys, sums, robust = np.concatenate(keys), np.concatenate(sums), np.concatenate(robust)
    cells = ((keys[:, None] >> np.array([42, 21, 0])) & ((1 << 21) - 1)) - (1 << 20)
    xyz = ((cells + 0.5) * rev8.VOXEL_M).astype(np.float32)
    mean = sums[:, 5:8] / np.maximum(sums[:, 4:5], 1e-9)
    trimmed = robust[:, 1:4] / np.maximum(robust[:, 0:1], 1e-9)
    use = robust[:, 0] >= rev8.COLOUR_MIN_SHARE * sums[:, 4]
    rgb = np.where(use[:, None], trimmed, mean).astype(np.float32)
    path = Trajectory(np.load(OUT / drive / "poses.npy"))
    s, d, h = path.local(xyz.astype(np.float64))
    lim = limits(drive, path)
    bin_ = np.clip((s / STEP).astype(int), 0, len(lim["zone"]) - 1)
    ground = ground_level(s, d, h)
    above = (h - ground).astype(np.float32)
    left = d > 0
    pick = lambda name: np.where(left, lim["left"][name][bin_], lim["right"][name][bin_])
    zone = lim["zone"][bin_] | (s < 0) | (s > path.length)
    a = np.abs(d)
    moving = (robust[:, 4] * rev8.FREE_STEP > np.maximum(sums[:, 1], rev8.MIN_FREE)) & (above > LANE_BOTTOM_M)
    lane = np.where(zone, np.maximum(pick("curb"), 7.0), pick("lane"))
    in_lane = (a < lane) & (above > LANE_BOTTOM_M) & (above < LANE_TOP_M)
    faint = (sums[:, 1] < 2) & (above > 0.2)
    dynamic = moving | in_lane
    behind = (a > pick("face") + FACADE_MARGIN_M) & ~zone
    keep = ~dynamic & ~behind & ~faint & (sums[:, 4] > 0)
    keep_live = np.sort(keys[dynamic & ~behind])
    np.save(SCENE / f"{drive}_dynamic_keys.npy", keep_live)
    xyz, rgb, s, d, above, zone = xyz[keep], rgb[keep], s[keep], d[keep], above[keep], zone[keep]
    distance, index = cKDTree(xyz).query(xyz, k=NEIGHBOURS, workers=-1)
    spacing = distance[:, 4]
    near = distance[:, 1:].mean(axis=1)
    good = (near < MAX_SPACING_M) | (above > 6)
    good &= near < 0.6
    local = xyz[index] - xyz[index].mean(axis=1, keepdims=True)
    covariance = np.einsum("nki,nkj->nij", local, local)
    values, vectors = np.linalg.eigh(covariance.astype(np.float32))
    planar = np.clip((values[:, 1] - values[:, 0]) / np.maximum(values[:, 2], 1e-9), 0, 1)
    smooth = 0.75 * rgb + 0.25 * np.median(rgb[index], axis=1)
    size = np.clip(spacing, 0.045, 0.3)
    size = np.where(planar < 0.35, np.minimum(size, 0.07), size)
    size = np.where((planar < 0.35) & (above > 4.5), 0.032, size)
    normal = vectors[:, :, 0].astype(np.float32)
    flat = above < GROUND_M
    xyz[flat, 2] -= above[flat]
    normal[flat] = (0, 0, 1)
    planar = np.where(flat, 1.0, planar)
    size = np.where(flat, np.clip(spacing, 0.06, 0.4), size)
    scene = {"xyz": xyz[good], "rgb": smooth[good], "radius": size[good].astype(np.float32),
             "normal": normal[good], "planar": planar[good].astype(np.float32),
             "s": s[good].astype(np.float32), "d": d[good].astype(np.float32), "above": above[good]}
    for name, value in scene.items():
        np.save(SCENE / f"{drive}_static_{name}.npy", value)
    print(drive, "voxels", len(keys), "moving", int(moving.sum()), "lane", int(in_lane.sum()), "behind", int(behind.sum()), flush=True)
    return scene


def ground_level(s, d, h):
    """Lowest returns per 0.5 m cell, median-smoothed; the height the point stands on."""
    cs = np.clip(((s + 20) / 0.5).astype(int), 0, 2000)
    cd = np.clip(((d + 30) / 0.5).astype(int), 0, 119)
    cell = cs * 120 + cd
    order = np.lexsort((h, cell))
    c = cell[order]
    first = np.flatnonzero(np.r_[True, c[1:] != c[:-1]])
    count = np.diff(np.r_[first, len(c)])
    low = np.full(2001 * 120, np.nan)
    low[c[first]] = h[order][first + np.minimum(count - 1, (count * 0.02).astype(int))]
    low = low.reshape(2001, 120)
    road = np.nanmedian(low[:, 55:65], axis=1, keepdims=True)
    low = np.where(np.abs(low - road) < 0.7 + 0.13 * np.abs((np.arange(120) + 0.5) / 2 - 30), low, np.nan)
    low = pd.DataFrame(low).interpolate(axis=1, limit_direction="both").interpolate(limit_direction="both").to_numpy()
    low = uniform_filter(median_filter(low, size=(5, 3)), size=(3, 1))
    return map_coordinates(low, [(s + 20) / 0.5 - 0.5, (d + 30) / 0.5 - 0.5], order=1, mode="nearest")


def live_init(drive, scale, keys, tracks):
    from ouster.sdk import core, open_source
    source = open_source(str(OUT / drive / f"{drive}_slam.osf"))
    WORK.update({"source": source, "lut": core.XYZLut(source[0][0].sensor_info), "scale": scale, "keys": np.load(keys), "tracks": tracks})


def live_frame(index):
    frame = WORK["source"][index][0]
    poses = np.asarray(frame.body_to_world).reshape(-1, 4, 4)
    rng = frame.field("RANGE")
    distance = rng / 1000.0
    valid = (distance > LIVE_RANGE_M[0]) & (distance < LIVE_RANGE_M[1])
    world = (np.einsum("wij,hwj->hwi", poses[:, :3, :3], WORK["lut"](rng)) + poses[None, :, :3, 3])[valid]
    keys = rev8.voxel_keys(world)
    where = np.clip(np.searchsorted(WORK["keys"], keys), 0, len(WORK["keys"]) - 1)
    hit = WORK["keys"][where] == keys
    rgb = frame.field("RGB")[valid][hit].astype(np.float32) / WORK["scale"]
    xyz = world[hit].astype(np.float32)
    velocity = np.zeros((len(xyz), 2), np.float32)
    track = np.full(len(xyz), -1, np.int32)
    now = WORK["tracks"].get(index)
    if now is not None and len(xyz):
        gap, nearest = cKDTree(now[:, 1:3]).query(xyz[:, :2])
        reach = now[nearest, 5]
        ok = gap < reach
        velocity[ok] = now[nearest[ok], 3:5]
        track[ok] = now[nearest[ok], 0]
    spacing = np.full(len(xyz), 0.06, np.float32)
    if len(xyz) > 8:
        gaps, _ = cKDTree(xyz).query(xyz, k=5)
        spacing = np.clip(gaps[:, 4], 0.03, 0.16).astype(np.float32)
        ok = gaps[:, 3] < 0.45
        xyz, rgb, velocity, track, spacing = xyz[ok], rgb[ok], velocity[ok], track[ok], spacing[ok]
    return index, xyz, np.clip(rgb, 0, 1.5).astype(np.float32), spacing, velocity, track


def smooth_tracks(drive):
    e = pd.read_csv(OUT / "streets" / "rideability" / drive / "tracks_extent.csv")
    rows = {}
    for number, item in e.groupby("track_id"):
        if len(item) < 5:
            continue
        t = item["t"].to_numpy()
        window = min(len(item) // 2 * 2 - 1, 7)
        x = item["x"].rolling(window, center=True, min_periods=1).mean().to_numpy()
        y = item["y"].rolling(window, center=True, min_periods=1).mean().to_numpy()
        vx, vy = np.gradient(x, t), np.gradient(y, t)
        reach = np.maximum(0.6 * item["major_m"].median() + 0.6, 0.9)
        if item["class"].iloc[0] in ("car", "large"):
            reach = max(reach, 2.8)
        for k, f in enumerate(item["frame"].to_numpy()):
            rows.setdefault(int(f), []).append((number, item["x"].iloc[k], item["y"].iloc[k], vx[k], vy[k], reach))
    return {k: np.array(v) for k, v in rows.items()}


def live_points(drive):
    from ouster.sdk import open_source
    source = open_source(str(OUT / drive / f"{drive}_slam.osf"))
    count = len(source)
    scale = json.loads((rev8.CACHE / f"{drive}_scan.json").read_text())["scale"]
    del source
    with Pool(24, initializer=live_init, initargs=(drive, scale, SCENE / f"{drive}_dynamic_keys.npy", smooth_tracks(drive))) as pool:
        rows = sorted(pool.imap_unordered(live_frame, range(count)), key=lambda r: r[0])
    sizes = np.array([len(r[1]) for r in rows])
    np.savez(SCENE / f"{drive}_live.npz", start=np.r_[0, np.cumsum(sizes)], xyz=np.concatenate([r[1] for r in rows]),
             rgb=np.concatenate([r[2] for r in rows]), radius=np.concatenate([r[3] for r in rows]),
             velocity=np.concatenate([r[4] for r in rows]), track=np.concatenate([r[5] for r in rows]))
    print(drive, "live points", sizes.sum(), "median per frame", np.median(sizes), flush=True)


if __name__ == "__main__":
    main()
