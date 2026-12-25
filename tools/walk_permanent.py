"""Permanent clear width of the Jackson Street sidewalks, measured again from every sweep.
Stage 1 (collect): every sidewalk return of every sweep in 5 cm voxels, and for each voxel how many sweeps hit it and how many
looked straight through it. Something that walks away is looked through later; a wall, pole or table never is."""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fv_kit import OUT, street

DRIVE = "chinatown"
FOLDER = OUT / "walk_check"
VOXEL_M = 0.05
RANGE_M = (1.5, 20.0)
ACROSS_M = (2.5, 10.5)
UP_M = (-0.6, 4.0)
THROUGH_M = 0.30     # a ray that ends this much farther than the voxel went through it
SHIFT = 1 << 20
WORK = {}


def init(voxels=None):
    from ouster.sdk import core, open_source
    source = open_source(str(OUT / DRIVE / f"{DRIVE}_slam.osf"))
    info = source[0][0].sensor_info
    lut = core.XYZLut(info)
    height, width = info.h, info.w
    far, near = lut(np.full((height, width), 20000, np.uint32)), lut(np.full((height, width), 10000, np.uint32))
    ray = (far - near) / 10.0
    WORK.update({"source": source, "lut": lut, "place": street(DRIVE), "origin": (near - 10 * ray).mean(axis=(0, 1)),
                 "elevation": np.degrees(np.arcsin(ray[:, 0, 2])), "azimuth": np.degrees(np.arctan2(ray[:, 0, 1], ray[:, 0, 0])),
                 "voxels": None if voxels is None else np.load(voxels, mmap_mode="r")})


def key(xyz):
    cell = np.floor(xyz / VOXEL_M).astype(np.int64) + SHIFT
    return (cell[..., 0] << 42) | (cell[..., 1] << 21) | cell[..., 2]


def centre(keys):
    mask = (1 << 21) - 1
    return (np.stack([keys >> 42, (keys >> 21) & mask, keys & mask], axis=1) - SHIFT + 0.5) * VOXEL_M


def collect(index):
    frame, place = WORK["source"][index][0], WORK["place"]
    poses = np.asarray(frame.body_to_world).reshape(-1, 4, 4)
    rng = frame.field("RANGE")
    good = (rng > 1000 * RANGE_M[0]) & (rng < 1000 * RANGE_M[1])
    xyz = (np.einsum("wij,hwj->hwi", poses[:, :3, :3], WORK["lut"](rng)) + poses[None, :, :3, 3])[good]
    rgb, distance = frame.field("RGB")[good].astype(np.float32), rng[good] / 1000.0
    s, d, _ = place.path.local(xyz)
    up = xyz[:, 2] - place.z(s)
    near = (np.abs(d) > ACROSS_M[0]) & (np.abs(d) < ACROSS_M[1]) & (up > UP_M[0]) & (up < UP_M[1]) & (s > 0) & (s < place.path.length)
    xyz, rgb, distance = xyz[near], rgb[near], distance[near]
    keys, inverse, count = np.unique(key(xyz), return_inverse=True, return_counts=True)
    weight = distance ** -2.0
    total = np.bincount(inverse, weight)
    mean = lambda v: np.stack([np.bincount(inverse, weight * v[:, k]) for k in range(3)], axis=1)
    return keys, mean(xyz), mean(rgb), total, count, np.full(len(keys), index, np.int32)


def look(index):
    """For the voxels near this sweep: 1 hit is counted in collect(); here only 'looked through' and 'hidden'."""
    frame = WORK["source"][index][0]
    poses = np.asarray(frame.body_to_world).reshape(-1, 4, 4)
    rng = frame.field("RANGE") / 1000.0
    height, width = rng.shape
    voxels = WORK["voxels"]
    middle = poses[width // 2, :3, 3]
    near = np.flatnonzero(np.abs(voxels - middle).max(axis=1) < RANGE_M[1])
    points = np.asarray(voxels[near])
    column = np.full(len(points), width // 2)
    for _ in range(3):
        pose = poses[column]
        body = np.einsum("nji,nj->ni", pose[:, :3, :3], points - pose[:, :3, 3]) - WORK["origin"]
        distance = np.linalg.norm(body, axis=1)
        elevation = np.degrees(np.arcsin(body[:, 2] / distance))
        row = np.clip(np.round(np.interp(-elevation, -WORK["elevation"], np.arange(height))), 1, height - 2).astype(int)
        turn = (WORK["azimuth"][row] - np.degrees(np.arctan2(body[:, 1], body[:, 0]))) % 360
        column = np.round(turn / 360 * width).astype(int) % width
    inside = (elevation < WORK["elevation"][1]) & (elevation > WORK["elevation"][-2]) & (distance > RANGE_M[0]) & (distance < RANGE_M[1])
    around = np.stack([rng[row + a, (column + b) % width] for a in (-1, 0, 1) for b in (-1, 0, 1)])
    through = inside & (around > distance + THROUGH_M).all(axis=0)
    return near[through].astype(np.int32)


def main():
    started = time.time()
    frames = range(819)
    with Pool(16, initializer=init) as pool:
        parts = pool.map(collect, frames, chunksize=4)
    keys = np.concatenate([p[0] for p in parts])
    sweep = np.concatenate([p[5] for p in parts])
    unique, inverse = np.unique(keys, return_inverse=True)
    total = np.bincount(inverse, np.concatenate([p[3] for p in parts]))
    gather = lambda k: np.stack([np.bincount(inverse, np.concatenate([p[k][:, a] for p in parts])) / total for a in range(3)], axis=1)
    xyz, rgb = gather(1), gather(2)
    count = np.bincount(inverse, np.concatenate([p[4] for p in parts]))
    hits = np.bincount(inverse)
    first, last = np.full(len(unique), 9999), np.zeros(len(unique), int)
    np.minimum.at(first, inverse, sweep)
    np.maximum.at(last, inverse, sweep)
    place = street(DRIVE)
    s, d, _ = place.path.local(xyz)
    np.save(FOLDER / "voxel_xyz.npy", xyz.astype(np.float32))
    print(f"{len(unique):,} voxels", f"{time.time() - started:.0f} s", flush=True)
    through = np.zeros(len(unique), np.int32)
    with Pool(16, initializer=init, initargs=(FOLDER / "voxel_xyz.npy",)) as pool:
        for index in pool.imap_unordered(look, frames, chunksize=4):
            through[index] += 1
    np.savez(FOLDER / "voxels.npz", xyz=xyz.astype(np.float32), rgb=rgb.astype(np.float32), s=s.astype(np.float32), d=d.astype(np.float32),
             up=(xyz[:, 2] - place.z(s)).astype(np.float32), count=count.astype(np.int32), hits=hits.astype(np.int32), through=through, first=first.astype(np.int16), last=last.astype(np.int16))
    print("done", f"{time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
