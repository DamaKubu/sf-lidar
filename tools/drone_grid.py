import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from ouster.sdk import core, open_source
from settings import DATA_DIR

OUT = DATA_DIR / "out" / "drone_traffic"
SLAM_OSF = OUT / "drone_slam.osf"
CHUNK_DIR = OUT / "chunks"
CELL_M = 0.5
MIN_RANGE_M = 5.0
MAX_RANGE_M = 260.0
WORKERS = 24
POSE_SAMPLE_COLUMN = 2048


def main():
    parser = argparse.ArgumentParser(description="Pass 1: per-frame 2.5D cells (z min/max, time) from the SLAM-posed drone OSF.")
    parser.add_argument("--stage", choices=["poses", "cells"], required=True)
    args = parser.parse_args()
    if args.stage == "poses":
        write_poses()
    else:
        write_cells()


def write_poses():
    source = open_source(str(SLAM_OSF))
    count = len(source)
    rows = []
    for index in range(count):
        frame = source[index][0]
        poses = np.asarray(frame.body_to_world).reshape(-1, 4, 4)
        times = frame.timestamp
        pose = poses[POSE_SAMPLE_COLUMN]
        rows.append([index, float(times[POSE_SAMPLE_COLUMN]) / 1e9, *pose[:3, 3].tolist(), *pose[:3, :3].reshape(-1).tolist()])
    rows = np.array(rows)
    np.save(OUT / "poses.npy", rows)
    (OUT / "colour_scale.json").write_text(json.dumps({"scale": colour_scale(source, 0, count, 8)}))
    t0 = rows[0, 1]
    print("frames", count, "t0", t0)
    for row in rows[:: max(1, count // 40)]:
        print(f"{int(row[0]):5d} t={row[1] - t0:6.1f} xyz=({row[2]:8.1f},{row[3]:8.1f},{row[4]:7.1f})")
    position = rows[:, 2:5]
    step = np.linalg.norm(np.diff(position, axis=0), axis=1)
    print("path length", step.sum(), "max step", step.max())
    print("xyz min", position.min(axis=0), "max", position.max(axis=0))


def write_cells():
    poses = np.load(OUT / "poses.npy")
    count = len(poses)
    centre = poses[:, 2:4].mean(axis=0)
    half = np.abs(poses[:, 2:4] - centre).max() + MAX_RANGE_M
    origin = centre - half
    size = int(np.ceil(2 * half / CELL_M))
    t0 = poses[0, 1]
    grid = {"origin": origin.tolist(), "cell": CELL_M, "size": size, "t0": t0, "frames": count}
    (OUT / "grid.json").write_text(json.dumps(grid))
    CHUNK_DIR.mkdir(exist_ok=True)
    bounds = np.linspace(0, count, WORKERS + 1).astype(int)
    jobs = [(int(bounds[i]), int(bounds[i + 1]), grid) for i in range(WORKERS)]
    with Pool(WORKERS) as pool:
        for done in pool.imap_unordered(process_chunk, jobs):
            print("chunk done", done, flush=True)
    rgb_sum = np.zeros((size * size, 3), np.float64)
    rgb_count = np.zeros(size * size, np.float64)
    top_sum = np.zeros((size * size, 3), np.float64)
    top_count = np.zeros(size * size, np.float64)
    for start, end, _ in jobs:
        part = np.load(CHUNK_DIR / f"rgb_{start:05d}.npz")
        rgb_sum[part["cells"]] += part["rgb"]
        rgb_count[part["cells"]] += part["n"]
    np.savez(OUT / "rgb_map.npz", rgb=(rgb_sum / np.maximum(rgb_count, 1)[:, None]).astype(np.float32).reshape(size, size, 3), n=rgb_count.reshape(size, size).astype(np.float32))
    print("done")


def process_chunk(job):
    start, end, grid = job
    source = open_source(str(SLAM_OSF))
    info = source[start][0].sensor_info
    lut = core.XYZLut(info)
    origin = np.array(grid["origin"])
    size = grid["size"]
    t0 = grid["t0"]
    scale = json.loads((OUT / "colour_scale.json").read_text())["scale"]
    frames = []
    rgb_cells = []
    rgb_values = []
    rgb_counts = []
    for index in range(start, end):
        frame = source[index][0]
        rng = frame.field("RANGE")
        xyz = lut(rng)
        poses = np.asarray(frame.body_to_world).reshape(-1, 4, 4)
        world = np.einsum("wij,hwj->hwi", poses[:, :3, :3], xyz) + poses[None, :, :3, 3]
        times = np.broadcast_to((frame.timestamp.astype(np.float64) / 1e9 - t0)[None, :], rng.shape)
        rgb = frame.field("RGB").astype(np.float32) / scale
        distance = rng.astype(np.float64) / 1000.0
        valid = (distance > MIN_RANGE_M) & (distance < MAX_RANGE_M)
        points = world[valid]
        point_times = times[valid]
        point_rgb = np.clip(rgb[valid], 0, 1)
        point_range = distance[valid]
        ix = np.floor((points[:, 0] - origin[0]) / CELL_M).astype(np.int64)
        iy = np.floor((points[:, 1] - origin[1]) / CELL_M).astype(np.int64)
        inside = (ix >= 0) & (iy >= 0) & (ix < size) & (iy < size)
        cells = iy[inside] * size + ix[inside]
        z = points[inside, 2]
        point_times = point_times[inside]
        point_rgb = point_rgb[inside]
        point_range = point_range[inside]
        order = np.lexsort((z, cells))
        cells = cells[order]
        z = z[order]
        point_times = point_times[order]
        point_rgb = point_rgb[order]
        point_range = point_range[order]
        first = np.flatnonzero(np.r_[True, cells[1:] != cells[:-1]])
        last = np.r_[first[1:], len(cells)] - 1
        counts = last - first + 1
        frames.append({
            "cells": cells[first].astype(np.int32),
            "zmin": z[first].astype(np.float32),
            "zmax": z[last].astype(np.float32),
            "tmax": point_times[last].astype(np.float32),
            "n": np.minimum(counts, 65535).astype(np.uint16),
            "range": point_range[last].astype(np.float16),
        })
        rgb_cells.append(cells[first])
        rgb_values.append(np.add.reduceat(point_rgb.astype(np.float64), first, axis=0))
        rgb_counts.append(counts)
    lengths = np.array([len(item["cells"]) for item in frames])
    packed = {name: np.concatenate([item[name] for item in frames]) for name in frames[0]}
    np.savez(CHUNK_DIR / f"cells_{start:05d}.npz", lengths=lengths, first_frame=start, **packed)
    all_cells = np.concatenate(rgb_cells)
    unique, inverse = np.unique(all_cells, return_inverse=True)
    summed = np.zeros((len(unique), 3))
    np.add.at(summed, inverse, np.concatenate(rgb_values))
    total = np.bincount(inverse, weights=np.concatenate(rgb_counts))
    np.savez(CHUNK_DIR / f"rgb_{start:05d}.npz", cells=unique, rgb=summed, n=total)
    return start


def colour_scale(source, start, end, samples_wanted):
    samples = []
    for index in np.linspace(start, end - 1, samples_wanted).astype(int):
        rgb = source[int(index)][0].field("RGB").astype(np.float32)
        samples.append(np.percentile(rgb[rgb > 0], 99))
    return float(np.median(samples))


if __name__ == "__main__":
    main()
