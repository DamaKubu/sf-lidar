import argparse
import csv
import subprocess
from pathlib import Path

import numpy as np
import open3d as o3d
from ouster.sdk import core, open_source
from scipy.spatial import cKDTree
from settings import DATA_DIR

OUT_DIR = DATA_DIR / "out"
OCC_VOXEL = 0.3
MIN_RANGE_M = 2.0
MAX_RANGE_M = 25.0
VISIBLE_RADIUS_M = 18.0
COLUMN_STEP = 2
DYNAMIC_RATIO = 0.05
MIN_VISIBLE_FRAMES = 25
SENSOR_HEIGHT_M = 2.0
GROUND_CLEARANCE_M = 0.3
DBSCAN_EPS = 0.45
DBSCAN_MIN_POINTS = 12
TRACK_GATE_M = 2.5
TRACK_MAX_MISSES = 3
MIN_DISPLACEMENT_M = 2.5
MIN_TRACK_FRAMES = 8
COLOUR_PERCENTILE = 99
SMOOTH_WINDOW = 7
IMAGE_PIXELS_PER_M = 8
VIDEO_FPS = 25
VIDEO_SECONDS = 24
TRAIL_SECONDS = 20.0
CLASS_COLOURS = {
    "pedestrian": (0.35, 0.85, 1.0),
    "cyclist": (0.55, 1.0, 0.45),
    "car": (1.0, 0.72, 0.2),
    "large": (1.0, 0.35, 0.45),
}
BACKGROUND = (0.02, 0.025, 0.04)


def main():
    parser = argparse.ArgumentParser(description="Dynamic objects from a SLAM-posed OSF: tracks.csv, trails.png, trails.mp4.")
    parser.add_argument("slam_osf")
    parser.add_argument("--name", default="chinatown")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    target = OUT_DIR / args.name
    source = open_source(args.slam_osf)
    count = len(source)
    lut = core.XYZLut(source[0][0].sensor_info)
    poses = np.load(target / "poses.npy")
    times = np.load(target / "times.npy")
    scale = colour_scale(source, count)

    occupied = count_occupancy(source, count, lut)
    dynamic_keys = find_dynamic(occupied, poses)
    print(f"occupied voxels {len(occupied[0])}  dynamic {len(dynamic_keys)}")

    detections = []
    for index in range(count):
        xyz, rgb = frame_points(source[index][0], lut, scale)
        keys = voxel_keys(xyz)
        mask = np.isin(keys, dynamic_keys) & (xyz[:, 2] > poses[index, 2, 3] - SENSOR_HEIGHT_M + GROUND_CLEARANCE_M)
        detections.append(cluster(xyz[mask], rgb[mask]))
        if index % 100 == 0:
            print(f"frame {index}: {len(detections[-1])} objects")

    tracks = track(detections)
    rows = write_tracks(tracks, times, target / "tracks.csv")
    summary = {}
    for row in rows:
        summary.setdefault(row["class"], set()).add(row["track_id"])
    print({name: len(ids) for name, ids in summary.items()})

    background, extent = background_image(target / "map.ply")
    paths = smooth_paths(rows)
    render_still(background, extent, paths, times[-1], target / "trails.png")
    if not args.no_video:
        render_video(background, extent, paths, times[-1], target)


def colour_scale(source, count):
    samples = []
    for index in np.linspace(0, count - 1, 8).astype(int):
        rgb = source[int(index)][0].field("RGB").astype(np.float32)
        samples.append(np.percentile(rgb[rgb > 0], COLOUR_PERCENTILE))
    return float(np.median(samples))


def frame_points(frame, lut, scale):
    rng = frame.field("RANGE")[:, ::COLUMN_STEP]
    column_poses = np.asarray(frame.body_to_world).reshape(-1, 4, 4)[::COLUMN_STEP]
    xyz = lut(frame.field("RANGE"))[:, ::COLUMN_STEP]
    rgb = frame.field("RGB")[:, ::COLUMN_STEP].astype(np.float32) / scale
    world = np.einsum("wij,hwj->hwi", column_poses[:, :3, :3], xyz) + column_poses[None, :, :3, 3]
    distance = rng.astype(np.float64) / 1000.0
    valid = (distance > MIN_RANGE_M) & (distance < MAX_RANGE_M)
    return world[valid], np.clip(rgb[valid], 0, 1)


def voxel_keys(xyz):
    cells = np.floor(xyz / OCC_VOXEL).astype(np.int64) + (1 << 20)
    return (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]


def keys_to_xyz(keys):
    mask = (1 << 21) - 1
    cells = np.stack([(keys >> 42) & mask, (keys >> 21) & mask, keys & mask], axis=1)
    return (cells - (1 << 20) + 0.5) * OCC_VOXEL


def count_occupancy(source, count, lut):
    parts = []
    for index in range(count):
        frame = source[index][0]
        xyz, _ = frame_points(frame, lut, 1.0)
        parts.append(np.unique(voxel_keys(xyz)))
        if len(parts) >= 50:
            parts = [merge_counts(parts)]
    return merge_counts(parts)


def merge_counts(parts):
    keys = []
    counts = []
    for part in parts:
        if isinstance(part, tuple):
            keys.append(part[0])
            counts.append(part[1])
        else:
            keys.append(part)
            counts.append(np.ones(len(part), dtype=np.int32))
    keys = np.concatenate(keys)
    counts = np.concatenate(counts)
    unique, inverse = np.unique(keys, return_inverse=True)
    total = np.zeros(len(unique), dtype=np.int32)
    np.add.at(total, inverse, counts)
    return unique, total


def find_dynamic(occupied, poses):
    keys, counts = occupied
    centres = keys_to_xyz(keys)
    tree = cKDTree(poses[:, :3, 3])
    visible = tree.query_ball_point(centres, VISIBLE_RADIUS_M, return_length=True, workers=-1)
    visible = np.maximum(visible, 1)
    ratio = counts / visible
    return np.sort(keys[(ratio < DYNAMIC_RATIO) & (visible >= MIN_VISIBLE_FRAMES)])


def cluster(xyz, rgb):
    if len(xyz) < DBSCAN_MIN_POINTS:
        return []
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz)
    labels = np.asarray(cloud.cluster_dbscan(DBSCAN_EPS, DBSCAN_MIN_POINTS))
    objects = []
    for label in range(labels.max() + 1):
        members = labels == label
        points = xyz[members]
        name = classify(points)
        if name is None:
            continue
        objects.append({
            "centre": points.mean(axis=0),
            "class": name,
            "n_points": int(members.sum()),
            "rgb": rgb[members].mean(axis=0),
        })
    return objects


def classify(points):
    size = points.max(axis=0) - points.min(axis=0)
    length = max(size[0], size[1])
    width = min(size[0], size[1])
    height = size[2]
    if height < 0.8 or height > 4.5:
        return None
    if length < 1.2 and width < 1.0 and height < 2.3:
        return "pedestrian"
    if length < 2.4 and width < 1.2 and height < 2.3:
        return "cyclist"
    if length < 6.5 and width < 2.8 and height < 2.6:
        return "car"
    if length < 15.0 and width < 3.5:
        return "large"
    return None


def track(detections):
    active = []
    finished = []
    next_id = 0
    for index, objects in enumerate(detections):
        used = set()
        for current in sorted(active, key=lambda item: item["misses"]):
            last = current["points"][-1][1]["centre"]
            best = None
            best_distance = TRACK_GATE_M
            for number, candidate in enumerate(objects):
                if number in used:
                    continue
                distance = np.linalg.norm(candidate["centre"][:2] - last[:2])
                if distance < best_distance:
                    best = number
                    best_distance = distance
            if best is None:
                current["misses"] += 1
            else:
                used.add(best)
                current["points"].append((index, objects[best]))
                current["misses"] = 0
        still = []
        for current in active:
            if current["misses"] > TRACK_MAX_MISSES:
                finished.append(current)
            else:
                still.append(current)
        active = still
        for number, candidate in enumerate(objects):
            if number not in used:
                active.append({"id": next_id, "points": [(index, candidate)], "misses": 0})
                next_id += 1
    finished.extend(active)
    return [item for item in finished if len(item["points"]) >= MIN_TRACK_FRAMES and moved(item)]


def moved(item):
    centres = np.array([entry[1]["centre"][:2] for entry in item["points"]])
    return np.linalg.norm(centres[-1] - centres[0]) > MIN_DISPLACEMENT_M


def write_tracks(tracks, times, path):
    rows = []
    for new_id, item in enumerate(sorted(tracks, key=lambda entry: entry["points"][0][0])):
        names = [entry[1]["class"] for entry in item["points"]]
        name = max(set(names), key=names.count)
        for index, entry in item["points"]:
            rows.append({
                "track_id": new_id,
                "frame": index,
                "t": round(float(times[index]), 3),
                "x": round(float(entry["centre"][0]), 3),
                "y": round(float(entry["centre"][1]), 3),
                "z": round(float(entry["centre"][2]), 3),
                "class": name,
                "n_points": entry["n_points"],
                "r": round(float(entry["rgb"][0]), 3),
                "g": round(float(entry["rgb"][1]), 3),
                "b": round(float(entry["rgb"][2]), 3),
            })
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def smooth_paths(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["track_id"], []).append(row)
    paths = []
    for entries in grouped.values():
        xy = np.array([[entry["x"], entry["y"]] for entry in entries])
        t = np.array([entry["t"] for entry in entries])
        fine_t = np.linspace(t[0], t[-1], max(len(t) * 4, 2))
        fine = np.stack([np.interp(fine_t, t, xy[:, 0]), np.interp(fine_t, t, xy[:, 1])], axis=1)
        kernel = np.ones(SMOOTH_WINDOW * 4) / (SMOOTH_WINDOW * 4)
        if len(fine) > len(kernel):
            padded = np.pad(fine, ((len(kernel) // 2, len(kernel) - 1 - len(kernel) // 2), (0, 0)), mode="edge")
            fine = np.stack([np.convolve(padded[:, 0], kernel, "valid"), np.convolve(padded[:, 1], kernel, "valid")], axis=1)
        paths.append({"xy": fine, "t": fine_t, "class": entries[0]["class"]})
    return paths


def background_image(map_path):
    cloud = o3d.io.read_point_cloud(str(map_path))
    xyz = np.asarray(cloud.points)
    rgb = np.asarray(cloud.colors)
    low = np.percentile(xyz[:, :2], 0.5, axis=0) - 5
    high = np.percentile(xyz[:, :2], 99.5, axis=0) + 5
    size = np.ceil((high - low) * IMAGE_PIXELS_PER_M).astype(int)
    cols = np.clip(((xyz[:, 0] - low[0]) * IMAGE_PIXELS_PER_M).astype(int), 0, size[0] - 1)
    rows = np.clip(((high[1] - xyz[:, 1]) * IMAGE_PIXELS_PER_M).astype(int), 0, size[1] - 1)
    sums = np.zeros((size[1], size[0], 3))
    counts = np.zeros((size[1], size[0]))
    np.add.at(sums, (rows, cols), rgb)
    np.add.at(counts, (rows, cols), 1)
    image = sums / np.maximum(counts, 1)[:, :, None]
    density = np.clip(np.log1p(counts) / np.log1p(np.percentile(counts[counts > 0], 95)), 0, 1)
    image = np.array(BACKGROUND) + (image * 0.8) * density[:, :, None]
    return np.clip(image, 0, 1), [low[0], high[0], low[1], high[1]]


def draw(axis, background, extent, paths, now, fade):
    from matplotlib.collections import LineCollection

    axis.imshow(background, extent=extent, interpolation="bilinear")
    for glow_width, glow_alpha in [(6.0, 0.04), (3.0, 0.1), (1.4, 0.3), (0.6, 0.95)]:
        for path in paths:
            keep = path["t"] <= now
            if keep.sum() < 2:
                continue
            xy = path["xy"][keep]
            age = now - path["t"][keep]
            alpha = np.clip(1.0 - age / fade, 0.08, 1.0) * glow_alpha
            colour = CLASS_COLOURS[path["class"]]
            colours = np.column_stack([np.tile(colour, (len(xy) - 1, 1)), alpha[1:]])
            segments = np.stack([xy[:-1], xy[1:]], axis=1)
            axis.add_collection(LineCollection(segments, colors=colours, linewidths=glow_width, capstyle="round"))
    axis.set_xlim(extent[0], extent[1])
    axis.set_ylim(extent[2], extent[3])
    axis.set_aspect("equal")
    axis.axis("off")


def legend(axis):
    for number, (name, colour) in enumerate(CLASS_COLOURS.items()):
        axis.text(0.012 + number * 0.09, 0.04, name, color=colour, transform=axis.transAxes, fontsize=13, family="DejaVu Sans", alpha=0.9)


def figure_for(extent, dpi):
    import matplotlib.pyplot as plt

    width = extent[1] - extent[0]
    height = extent[3] - extent[2]
    inches = 19.2
    figure = plt.figure(figsize=(inches, inches * height / width), dpi=dpi, facecolor=BACKGROUND)
    axis = figure.add_axes([0, 0, 1, 1])
    axis.set_facecolor(BACKGROUND)
    return figure, axis


def render_still(background, extent, paths, end, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = figure_for(extent, 150)
    draw(axis, background, extent, paths, end, end * 1.2)
    legend(axis)
    figure.savefig(path, facecolor=BACKGROUND)
    plt.close(figure)


def render_video(background, extent, paths, end, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames_dir = target / "trails_frames"
    frames_dir.mkdir(exist_ok=True)
    total = VIDEO_FPS * VIDEO_SECONDS
    for number, now in enumerate(np.linspace(0, end, total)):
        figure, axis = figure_for(extent, 100)
        draw(axis, background, extent, paths, now, TRAIL_SECONDS)
        legend(axis)
        axis.text(0.985, 0.04, f"{now:5.1f} s", color="white", alpha=0.7, transform=axis.transAxes, ha="right", fontsize=13)
        figure.savefig(frames_dir / f"{number:05d}.png", facecolor=BACKGROUND)
        plt.close(figure)
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(VIDEO_FPS), "-i", str(frames_dir / "%05d.png"),
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "20", str(target / "trails.mp4"),
    ], check=True)
    for frame_path in frames_dir.glob("*.png"):
        frame_path.unlink()
    frames_dir.rmdir()


if __name__ == "__main__":
    main()
