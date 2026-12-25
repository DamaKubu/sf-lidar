import sys
from pathlib import Path

import numpy as np
import pandas as pd
from ouster.sdk import core, open_source
from scipy.spatial import cKDTree
from settings import DATA_DIR

OUT_DIR = DATA_DIR / "out"
TARGET_DIR = OUT_DIR / "waves"
COLUMN_STEP = 2
MIN_RANGE_M = 1.5
MAX_RANGE_M = 90.0
REACH_M = 80.0
PATH_STEP_M = 0.25
CORRIDOR_HALF_M = 1.0
GROUND_HALF_M = 3.5
GROUND_BIN_M = 2.0
GROUND_PERCENTILE = 3
LOW_M = 0.4
HIGH_M = 2.6
NEAR_SKIP_M = 2.5
WINDOW_M = 1.0
MIN_POINTS = 12
MIN_SPAN_M = 0.7
EDGE_PERCENTILE = 5
SENSOR_HEIGHT_M = 2.0


def main():
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:]:
        run(name)


def run(name):
    poses = np.load(OUT_DIR / name / "poses.npy")
    times = np.load(OUT_DIR / name / "times.npy")
    source = open_source(str(OUT_DIR / name / (name + "_slam.osf")))
    count = len(source)
    lut = core.XYZLut(source[0][0].sensor_info)
    centre = poses[:, :3, 3]
    steps = np.linalg.norm(np.diff(centre[:, :2], axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(steps)])
    path_s, path_xyz, path_tangent = dense_path(centre, arc)
    tree = cKDTree(path_xyz[:, :2])
    rows = []
    for index in range(min(count, len(poses))):
        world = frame_points(source[index][0], lut)
        row = {"frame": index, "t": float(times[index]), "ego_s": float(arc[index])}
        row.update(measure(world, arc[index], path_s, path_xyz, path_tangent, tree))
        rows.append(row)
        if index % 100 == 0:
            print(name, "frame", index, row, flush=True)
    pd.DataFrame(rows).to_csv(TARGET_DIR / (name + "_gaps.csv"), index=False)
    print(name, "done", len(rows), flush=True)


def dense_path(centre, arc):
    grid = np.arange(-REACH_M, arc[-1] + REACH_M + PATH_STEP_M, PATH_STEP_M)
    keep = np.concatenate([[True], np.diff(arc) > 1e-3])
    base_s = arc[keep]
    base = centre[keep]
    start_dir = heading_at(base, base_s, 0.0, 5.0)
    end_dir = heading_at(base, base_s, base_s[-1] - 5.0, base_s[-1])
    xyz = np.zeros((len(grid), 3))
    for axis in range(3):
        xyz[:, axis] = np.interp(grid, base_s, base[:, axis])
    before = grid < 0.0
    after = grid > base_s[-1]
    xyz[before, :2] = base[0, :2] + np.outer(grid[before], start_dir)
    xyz[after, :2] = base[-1, :2] + np.outer(grid[after] - base_s[-1], end_dir)
    tangent = np.gradient(xyz[:, :2], axis=0)
    norms = np.linalg.norm(tangent, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return grid, xyz, tangent / norms


def heading_at(base, base_s, from_s, to_s):
    first = base[np.argmin(np.abs(base_s - from_s)), :2]
    second = base[np.argmin(np.abs(base_s - to_s)), :2]
    vector = second - first
    length = np.linalg.norm(vector)
    if length < 0.5:
        return np.array([1.0, 0.0])
    return vector / length


def frame_points(frame, lut):
    rng = frame.field("RANGE")[:, ::COLUMN_STEP]
    column_poses = np.asarray(frame.body_to_world).reshape(-1, 4, 4)[::COLUMN_STEP]
    xyz = lut(frame.field("RANGE"))[:, ::COLUMN_STEP]
    world = np.einsum("wij,hwj->hwi", column_poses[:, :3, :3], xyz) + column_poses[None, :, :3, 3]
    distance = rng.astype(np.float64) / 1000.0
    valid = (distance > MIN_RANGE_M) & (distance < MAX_RANGE_M)
    return world[valid]


def measure(world, ego_s, path_s, path_xyz, path_tangent, tree):
    window = (path_s > ego_s - REACH_M - 2.0) & (path_s < ego_s + REACH_M + 2.0)
    distance, nearest = tree.query(world[:, :2], k=1, distance_upper_bound=GROUND_HALF_M + 1.0)
    found = np.isfinite(distance)
    points = world[found]
    nearest = nearest[found]
    inside = window[nearest]
    points = points[inside]
    nearest = nearest[inside]
    offset = points[:, :2] - path_xyz[nearest, :2]
    tangent = path_tangent[nearest]
    lateral = tangent[:, 0] * offset[:, 1] - tangent[:, 1] * offset[:, 0]
    along = path_s[nearest] - ego_s
    height = height_above_ground(points[:, 2], along, lateral, path_xyz[nearest, 2])
    corridor = (np.abs(lateral) < CORRIDOR_HALF_M) & (height > LOW_M) & (height < HIGH_M)
    result = {}
    ahead = corridor & (along > NEAR_SKIP_M)
    behind = corridor & (along < -NEAR_SKIP_M)
    result.update(first_object(along[ahead], lateral[ahead], height[ahead], "front"))
    result.update(first_object(-along[behind], lateral[behind], height[behind], "rear"))
    return result


def height_above_ground(z, along, lateral, path_z):
    height = z - (path_z - SENSOR_HEIGHT_M)
    near = np.abs(lateral) < GROUND_HALF_M
    bins = np.floor(along / GROUND_BIN_M).astype(np.int64)
    for value in np.unique(bins[near]):
        members = near & (bins == value)
        if members.sum() < 20:
            continue
        ground = np.percentile(z[members], GROUND_PERCENTILE)
        if abs(ground - (np.median(path_z[members]) - SENSOR_HEIGHT_M)) < 1.0:
            height[bins == value] = z[bins == value] - ground
    return height


def first_object(distance, lateral, height, label):
    empty = {label + "_gap_m": np.nan, label + "_points": 0, label + "_span_m": np.nan, label + "_height_m": np.nan}
    if len(distance) < MIN_POINTS:
        return empty
    order = np.argsort(distance)
    distance = distance[order]
    lateral = lateral[order]
    height = height[order]
    ends = np.searchsorted(distance, distance + WINDOW_M)
    for start in range(len(distance)):
        stop = ends[start]
        if stop - start < MIN_POINTS:
            continue
        span = np.ptp(lateral[start:stop])
        if span < MIN_SPAN_M:
            continue
        edge = np.percentile(distance[start:stop], EDGE_PERCENTILE)
        return {
            label + "_gap_m": round(float(edge), 3), label + "_points": int(stop - start),
            label + "_span_m": round(float(span), 2), label + "_height_m": round(float(np.max(height[start:stop])), 2),
        }
    return empty


if __name__ == "__main__":
    main()
