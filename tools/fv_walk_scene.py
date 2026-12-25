"""Final video: a finer copy of one stretch of the static scene for the sidewalk shot (2 cm voxels instead of 5).
fv_walk_scene.py <drive> <from s> <to s> <moment s>. Every sweep that passed the stretch is accumulated again; only points lying on the
already cleaned static scene are kept, and on the sidewalk only what stood still for a second, so people walking past and
anything behind the shop fronts stay out. The people of one single moment, when the car was at <moment s>, are saved apart."""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bike_game_export_rev8 as rev8
from sidewalk_squeeze import Trajectory
from settings import DATA_DIR

ROOT = DATA_DIR
OUT = ROOT / "out"
SCENE = OUT / "final_video" / "scene"
VOXEL_M = 0.02
RANGE_M = (1.8, 24.0)
ON_SCENE_M = 0.055
NEIGHBOURS = 20
GROUND_M = 0.075
STILL_M, STILL_S = 0.05, 2.0   # a spot on the sidewalk must stay filled this long: drops what is left of people walking past
STILL_ABOVE_M, STILL_ACROSS_M = (0.12, 2.3), (4.4, 9.5)
WORK = {}


def init(drive, scale, low, high):
    from ouster.sdk import core, open_source
    source = open_source(str(OUT / drive / f"{drive}_slam.osf"))
    load = lambda n: np.load(SCENE / f"{drive}_p_{n}.npy", mmap_mode="r")
    a, b = np.searchsorted(load("s"), [low, high])
    xyz = np.asarray(load("xyz")[a:b])
    above = np.asarray(load("above")[a:b])
    WORK.update({"source": source, "lut": core.XYZLut(source[0][0].sensor_info), "scale": scale, "tree": cKDTree(xyz), "above": above,
                 "box": (xyz.min(axis=0) - 0.1, xyz.max(axis=0) + 0.1)})


def sweep(index):
    frame = WORK["source"][index][0]
    poses = np.asarray(frame.body_to_world).reshape(-1, 4, 4)
    rng = frame.field("RANGE")
    distance = rng / 1000.0
    valid = (distance > RANGE_M[0]) & (distance < RANGE_M[1])
    world = (np.einsum("wij,hwj->hwi", poses[:, :3, :3], WORK["lut"](rng)) + poses[None, :, :3, 3])[valid]
    low, high = WORK["box"]
    inside = ((world > low) & (world < high)).all(axis=1)
    world, distance = world[inside], distance[valid][inside]
    rgb = np.clip(frame.field("RGB")[valid][inside].astype(np.float32) / WORK["scale"], 0, 1.5)
    if len(world) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), np.float32), np.zeros(0), np.zeros(0, np.int32)
    gap, _ = WORK["tree"].query(world, distance_upper_bound=ON_SCENE_M)
    good = (gap < ON_SCENE_M) & (rgb.max(axis=1) > 0)
    return world[good], rgb[good], distance[good], np.full(good.sum(), index, np.int32)


def still(xyz, frame, path, period):
    """False where a spot on the sidewalk was filled only briefly."""
    cells = np.floor(xyz / STILL_M).astype(np.int64) + (1 << 20)
    _, inverse = np.unique((cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2], return_inverse=True)
    first, last = np.full(inverse.max() + 1, 1 << 30), np.zeros(inverse.max() + 1, np.int64)
    np.minimum.at(first, inverse, frame)
    np.maximum.at(last, inverse, frame)
    _, d, _ = path.local(xyz)
    _, nearest = WORK["tree"].query(xyz, workers=-1)
    above = WORK["above"][nearest]
    judged = (np.abs(d) > STILL_ACROSS_M[0]) & (np.abs(d) < STILL_ACROSS_M[1]) & (above > STILL_ABOVE_M[0]) & (above < STILL_ABOVE_M[1])
    return ~judged | ((last - first)[inverse] * period >= STILL_S)


def voxels(xyz, rgb, distance):
    """Mean position and colour per voxel; near sweeps count most, they are the sharp ones."""
    cells = np.floor(xyz / VOXEL_M).astype(np.int64) + (1 << 20)
    keys = (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]
    unique, inverse, count = np.unique(keys, return_inverse=True, return_counts=True)
    weight = distance ** -4.0
    total = np.bincount(inverse, weight)
    mean = lambda v: np.stack([np.bincount(inverse, weight * v[:, k]) / total for k in range(3)], axis=1)
    return mean(xyz), mean(rgb).astype(np.float32), count


def main():
    drive, low, high = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    started = time.time()
    poses = np.load(OUT / drive / "poses.npy")
    path = Trajectory(poses)
    ego = path.local(poses[:, :3, 3])[0]
    frames = np.flatnonzero((ego > low - RANGE_M[1]) & (ego < high + RANGE_M[1]))
    scale = json.loads((rev8.CACHE / f"{drive}_scan.json").read_text())["scale"]
    with Pool(24, initializer=init, initargs=(drive, scale, low, high)) as pool:
        rows = pool.map(sweep, frames.tolist(), chunksize=2)
    raw = [np.concatenate([r[k] for r in rows]) for k in range(4)]
    print(len(frames), "sweeps", f"{len(raw[0]):,} points", f"{time.time() - started:.0f} s", flush=True)
    init(drive, scale, low, high)
    period = np.median(np.diff(np.load(OUT / drive / "times.npy").astype(float)))
    keep = still(raw[0], raw[3], path, period)
    print(f"{1 - keep.mean():.1%} dropped as passing by", flush=True)
    xyz, rgb, count = voxels(*(r[keep] for r in raw[:3]))
    _, nearest = WORK["tree"].query(xyz, workers=-1)
    flat = WORK["above"][nearest] < GROUND_M

    distance, index = cKDTree(xyz).query(xyz, k=NEIGHBOURS, workers=-1)
    normal, planar, moved = np.empty((len(xyz), 3), np.float32), np.empty(len(xyz), np.float32), xyz.copy()
    for a in range(0, len(xyz), 400_000):
        part = slice(a, a + 400_000)
        cloud = xyz[index[part]]
        centre = cloud.mean(axis=1)
        local = (cloud - centre[:, None]).astype(np.float32)
        values, vectors = np.linalg.eigh(np.einsum("nki,nkj->nij", local, local))
        n = vectors[:, :, 0]
        p = np.clip((values[:, 1] - values[:, 0]) / np.maximum(values[:, 2], 1e-9), 0, 1)
        out_of_plane = np.einsum("ni,ni->n", xyz[part] - centre, n)
        normal[part], planar[part] = n, p
        moved[part] -= (np.clip(p * 2.2 - 0.3, 0, 1) * out_of_plane)[:, None] * n
    good = (distance[:, 6] < 0.09) & ((count > 1) | (distance[:, 6] < 0.045))
    normal[flat], planar[flat] = (0, 0, 1), 1.0
    radius = np.clip(distance[:, 5], 0.02, np.where(flat, 0.2, 0.12))
    radius = np.where((planar < 0.3) & ~flat, np.minimum(radius, 0.035), radius)

    asphalt = np.load(SCENE / f"{drive}_p_scale.npy")
    rgb = rgb * asphalt
    level = rgb @ np.array([0.3, 0.59, 0.11], np.float32)
    s, d, _ = path.local(moved)
    above = WORK["above"][nearest]
    rgb *= np.minimum(1, np.where(above > 3, 0.42, 0.9) / np.maximum(level, 1e-4))[:, None].astype(np.float32)
    order = np.flatnonzero(good)[np.argsort(s[good])]
    fields = {"xyz": moved, "rgb": rgb, "radius": radius, "normal": normal, "planar": planar, "s": s, "d": d, "above": above}
    for name, value in fields.items():
        np.save(SCENE / f"walk_{name}.npy", np.ascontiguousarray(value[order].astype(np.float32)))
    print(f"{len(order):,} voxels", f"{time.time() - started:.0f} s", flush=True)
    moment(drive, scale, path, int(np.abs(ego - float(sys.argv[4])).argmin()), cKDTree(moved[order]), moved[flat], asphalt)


def moment(drive, scale, path, index, scene, ground, asphalt):
    """Whoever stood or walked on the left sidewalk in one sweep and is not part of the still scene."""
    frame = WORK["source"][index][0]
    poses = np.asarray(frame.body_to_world).reshape(-1, 4, 4)
    rng = frame.field("RANGE")
    valid = (rng > 1000 * RANGE_M[0]) & (rng < 1000 * RANGE_M[1])
    xyz = (np.einsum("wij,hwj->hwi", poses[:, :3, :3], WORK["lut"](rng)) + poses[None, :, :3, 3])[valid]
    rgb = np.clip(frame.field("RGB")[valid].astype(np.float32) / scale, 0, 1.5) * asphalt
    s, d, _ = path.local(xyz)
    low, high = WORK["box"]
    near = (d > STILL_ACROSS_M[0]) & (d < 7.6) & ((xyz > low) & (xyz < high)).all(axis=1)
    xyz, rgb, s, d = xyz[near], rgb[near], s[near], d[near]
    _, below = cKDTree(ground[:, :2]).query(xyz[:, :2])
    above = xyz[:, 2] - ground[below, 2]
    loose = (above > 0.06) & (above < 2.0) & (scene.query(xyz)[0] > 0.05)
    xyz, rgb, s, d, above = xyz[loose], rgb[loose], s[loose], d[loose], above[loose]
    pairs = cKDTree(xyz).query_pairs(0.13, output_type="ndarray")
    _, group = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(xyz), len(xyz))), directed=False)
    size, top = np.bincount(group), np.zeros(group.max() + 1)
    np.maximum.at(top, group, above)
    person = (size[group] > 250) & (top[group] > 1.1)
    xyz, rgb, s, d, above = xyz[person], rgb[person], s[person], d[person], above[person]
    distance, index_ = cKDTree(xyz).query(xyz, k=10)
    local = xyz[index_] - xyz[index_].mean(axis=1, keepdims=True)
    values, vectors = np.linalg.eigh(np.einsum("nki,nkj->nij", local, local))
    planar = np.clip((values[:, 1] - values[:, 0]) / np.maximum(values[:, 2], 1e-9), 0, 1)
    fields = {"xyz": xyz, "rgb": rgb, "radius": np.clip(distance[:, 5], 0.025, 0.07), "normal": vectors[:, :, 0], "planar": planar, "s": s, "d": d, "above": above}
    for name, value in fields.items():
        np.save(SCENE / f"walkers_{name}.npy", np.ascontiguousarray(value.astype(np.float32)))
    print("people at sweep", index, f"{len(xyz):,} points", flush=True)


if __name__ == "__main__":
    main()
