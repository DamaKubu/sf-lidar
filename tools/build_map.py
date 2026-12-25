import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
from ouster.sdk import core, open_source
from settings import DATA_DIR

OUT_DIR = DATA_DIR / "out"
VOXEL = 0.05
MIN_RANGE_M = 1.5
MAX_RANGE_M = 40.0
FRAME_STEP = 2
CHUNK_FRAMES = 40
COLOUR_PERCENTILE = 99
NS_PER_S = 1e9
OBLIQUE_POINTS = 6000000


def main():
    parser = argparse.ArgumentParser(description="Coloured voxel map, per-frame poses and PNG views from a SLAM-posed OSF.")
    parser.add_argument("slam_osf")
    parser.add_argument("--name", default="chinatown")
    parser.add_argument("--views-only", action="store_true", help="re-render PNG views from an existing map.ply")
    args = parser.parse_args()

    target = OUT_DIR / args.name
    if args.views_only:
        cloud = o3d.io.read_point_cloud(str(target / "map.ply"))
        render_views(np.asarray(cloud.points), np.asarray(cloud.colors), np.load(target / "poses.npy"), target)
        return
    source = open_source(args.slam_osf)
    count = len(source)
    info = source[0][0].sensor_info
    lut = core.XYZLut(info)
    scale = colour_scale(source, count)

    poses = np.zeros((count, 4, 4))
    times = np.zeros(count)
    keys_all, sums_all, counts_all = [], [], []
    pending = []
    for index in range(count):
        frame = source[index][0]
        column_poses = np.asarray(frame.body_to_world).reshape(-1, 4, 4)
        poses[index] = column_poses[len(column_poses) // 2]
        stamps = frame.timestamp
        times[index] = stamps[stamps > 0].mean() / NS_PER_S
        if index % FRAME_STEP != 0:
            continue
        xyz, rgb = world_points(frame, lut, column_poses, scale)
        pending.append(voxel_reduce(xyz, rgb))
        if len(pending) >= CHUNK_FRAMES:
            keys_all.append(merge(pending))
            pending = []
            print(f"frame {index}/{count}")
    if pending:
        keys_all.append(merge(pending))
    keys, sums, counts = merge_reduced(keys_all)
    xyz = (keys_to_xyz(keys) + 0.5) * VOXEL
    rgb = sums / counts[:, None]

    times = times - times[0]
    np.save(target / "poses.npy", poses)
    np.save(target / "times.npy", times)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz)
    cloud.colors = o3d.utility.Vector3dVector(np.clip(rgb, 0, 1))
    o3d.io.write_point_cloud(str(target / "map.ply"), cloud)
    travelled = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1).sum()
    print(f"points {len(xyz)}  travelled {travelled:.1f} m  scale {scale:.3f}")
    render_views(xyz, rgb, poses, target)


def colour_scale(source, count):
    samples = []
    for index in np.linspace(0, count - 1, 8).astype(int):
        rgb = source[int(index)][0].field("RGB").astype(np.float32)
        samples.append(np.percentile(rgb[rgb > 0], COLOUR_PERCENTILE))
    return float(np.median(samples))


def world_points(frame, lut, column_poses, scale):
    rng = frame.field("RANGE")
    xyz = lut(rng)
    rgb = frame.field("RGB").astype(np.float32) / scale
    world = np.einsum("wij,hwj->hwi", column_poses[:, :3, :3], xyz) + column_poses[None, :, :3, 3]
    distance = rng.astype(np.float64) / 1000.0
    valid = (distance > MIN_RANGE_M) & (distance < MAX_RANGE_M)
    return world[valid], np.clip(rgb[valid], 0, 1)


def voxel_keys(xyz):
    cells = np.floor(xyz / VOXEL).astype(np.int64) + (1 << 20)
    return (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]


def keys_to_xyz(keys):
    mask = (1 << 21) - 1
    cells = np.stack([(keys >> 42) & mask, (keys >> 21) & mask, keys & mask], axis=1)
    return (cells - (1 << 20)).astype(np.float64)


def voxel_reduce(xyz, rgb):
    keys = voxel_keys(xyz)
    unique, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    sums = np.zeros((len(unique), 3))
    np.add.at(sums, inverse, rgb)
    return unique, sums, counts


def merge(parts):
    return merge_reduced(parts)


def merge_reduced(parts):
    keys = np.concatenate([part[0] for part in parts])
    sums = np.concatenate([part[1] for part in parts])
    counts = np.concatenate([part[2] for part in parts])
    unique, inverse = np.unique(keys, return_inverse=True)
    merged_sums = np.zeros((len(unique), 3))
    merged_counts = np.zeros(len(unique))
    np.add.at(merged_sums, inverse, sums)
    np.add.at(merged_counts, inverse, counts)
    return unique, merged_sums, merged_counts


def render_views(xyz, rgb, poses, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort(xyz[:, 2])
    figure, axis = plt.subplots(figsize=(20, 8), dpi=120, facecolor="black")
    axis.set_facecolor("black")
    axis.scatter(xyz[order, 0], xyz[order, 1], c=np.clip(rgb[order], 0, 1), s=0.05, linewidths=0)
    axis.plot(poses[:, 0, 3], poses[:, 1, 3], color="white", linewidth=0.8, alpha=0.6)
    axis.set_aspect("equal")
    axis.axis("off")
    figure.savefig(target / "map_top.png", bbox_inches="tight", facecolor="black")
    plt.close(figure)

    for name, azimuth, elevation, span in [("map_oblique.png", -60.0, 35.0, 1.0), ("map_street.png", -80.0, 18.0, 0.35)]:
        render_oblique(xyz, rgb, poses, target / name, azimuth, elevation, span)


def render_oblique(xyz, rgb, poses, path, azimuth, elevation, span):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    centre = poses[len(poses) // 2, :3, 3]
    half = np.abs(poses[:, 0, 3] - centre[0]).max() * span + 10.0
    keep = np.abs(xyz[:, 0] - centre[0]) < half
    picked = np.flatnonzero(keep)
    if len(picked) > OBLIQUE_POINTS:
        picked = np.random.default_rng(0).choice(picked, OBLIQUE_POINTS, replace=False)
    local = xyz[picked] - centre
    a = np.radians(azimuth)
    e = np.radians(elevation)
    right = np.array([np.cos(a), np.sin(a), 0.0])
    forward = np.array([-np.sin(a), np.cos(a), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    screen_x = local @ right
    depth = local @ (forward * np.cos(e) - up * np.sin(e))
    screen_y = local @ (up * np.cos(e) + forward * np.sin(e))
    order = np.argsort(-depth)
    figure, axis = plt.subplots(figsize=(20, 9), dpi=110, facecolor="black")
    axis.set_facecolor("black")
    axis.scatter(screen_x[order], screen_y[order], c=np.clip(rgb[picked][order] * 1.4, 0, 1), s=0.15, linewidths=0)
    axis.set_aspect("equal")
    axis.axis("off")
    figure.savefig(path, bbox_inches="tight", facecolor="black")
    plt.close(figure)


if __name__ == "__main__":
    main()
