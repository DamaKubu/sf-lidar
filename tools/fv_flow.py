"""Final video: gives every untracked moving blob (people in a crowd) its own velocity by matching blobs between sweeps, so they
walk smoothly between the 5 sweeps a second. Rewrites <drive>_l_velocity.npy (the tracker's own values are kept as they are)."""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree
from settings import DATA_DIR

ROOT = DATA_DIR
SCENE = ROOT / "out" / "final_video" / "scene"
CELL_M = 0.15
MAX_SPEED = 2.6
MAX_BLOB_M = 2.5


def blobs(arrays, k):
    start, xyz, track, velocity = arrays
    a, b = int(start[k]), int(start[k + 1])
    p = np.asarray(xyz[a:b])
    if len(p) < 50:
        return a, b, np.zeros(len(p), int), np.zeros((0, 2)), np.zeros(0)
    low = p[:, :2].min(axis=0)
    c = ((p[:, :2] - low) / CELL_M).astype(int)
    count = np.zeros(c.max(axis=0) + 1, int)
    np.add.at(count, (c[:, 0], c[:, 1]), 1)
    names, n = label(count >= 3)
    own = names[c[:, 0], c[:, 1]]
    size = np.maximum(np.bincount(own, minlength=n + 1), 1)
    middle = np.stack([np.bincount(own, p[:, j], n + 1) / size for j in (0, 1)], axis=1)
    spread = np.sqrt(np.bincount(own, ((p[:, :2] - middle[own]) ** 2).sum(axis=1), n + 1) / size)
    good = (size > 25) & (spread < MAX_BLOB_M / 2)
    good[0] = False
    number = np.where(good, np.cumsum(good) - 1, -1)
    return a, b, number[own], middle[good], size[good]


def step(one, two, dt):
    """Velocity of each blob of one from its mutual nearest blob in two; nan where none."""
    out = np.full((len(one[3]), 2), np.nan)
    if len(one[3]) == 0 or len(two[3]) == 0 or dt == 0:
        return out
    far, there = cKDTree(two[3]).query(one[3])
    _, back = cKDTree(one[3]).query(two[3])
    ratio = one[4] / two[4][there]
    ok = (back[there] == np.arange(len(one[3]))) & (far < MAX_SPEED * abs(dt) + 0.05) & (ratio > 0.5) & (ratio < 2)
    out[ok] = (two[3][there[ok]] - one[3][ok]) / dt
    return out


def chunk(job):
    drive, frames = job
    load = lambda n: np.load(SCENE / f"{drive}_l_{n}.npy", mmap_mode="r")
    arrays = load("start"), load("xyz"), load("track"), load("velocity")
    times = np.load(ROOT / "out" / drive / "times.npy").astype(float)
    n = len(arrays[0]) - 1
    out = []
    kept = {}
    for k in frames:
        for j in (k - 1, k, k + 1):
            if 0 <= j < n and j not in kept:
                kept[j] = blobs(arrays, j)
        here = kept[k]
        parts = [step(here, kept[j], times[j] - times[k]) for j in (k - 1, k + 1) if 0 <= j < n]
        with np.errstate(all="ignore"):
            v = np.nan_to_num(np.nanmean(np.stack(parts), axis=0))
        a, b, number = here[:3]
        velocity = np.array(arrays[3][a:b])
        loose = (np.abs(velocity).sum(axis=1) == 0) & (number >= 0)
        velocity[loose] = v[number[loose]]
        out.append((a, b, velocity, float(loose.mean()) if len(loose) else 0.0))
        kept.pop(k - 1, None)
    return out


if __name__ == "__main__":
    for drive in sys.argv[1:]:
        source = SCENE / f"{drive}_l_velocity.npy"
        velocity = np.array(np.load(source))
        n = len(np.load(SCENE / f"{drive}_l_start.npy")) - 1
        share = []
        with Pool(24) as pool:
            for part in pool.imap_unordered(chunk, [(drive, list(x)) for x in np.array_split(np.arange(n), 48)]):
                for a, b, v, s in part:
                    velocity[a:b] = v
                    share.append(s)
        np.save(SCENE / f"{drive}_l_velocity2.npy", velocity.astype(np.float32))
        print(drive, n, "sweeps; share of points given a velocity", round(float(np.mean(share)), 2), "median speed", round(float(np.median(np.linalg.norm(velocity[::97], axis=1))), 2), flush=True)
