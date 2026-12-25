"""One block of measured points, cropped to street and sidewalk (nothing behind the building fronts)."""
import numpy as np
from scipy.spatial import cKDTree

import legal_pass as lp
import sidewalk_squeeze as ss
import street_network as sn
from settings import DATA_DIR as ROOT

OUT = ROOT / "out" / "streets"
NEIGHBOURS = 12
SIGMA_PER_SPACING = 0.55
MIN_RADIUS_M = 0.02
MAX_RADIUS_M = 0.08
TOUR_THIN_M = 0.08
CORRIDOR_SIDEWALK_M = 4.5
CORRIDOR_TOP_M = 9.0


def surfels(xyz):
    """Normal, radius and a planarity score per point from its k nearest neighbours."""
    tree = cKDTree(xyz)
    distance, index = tree.query(xyz, k=NEIGHBOURS, workers=-1)
    local = xyz[index] - xyz[index].mean(axis=1, keepdims=True)
    covariance = np.einsum("nki,nkj->nij", local, local) / NEIGHBOURS
    values, vectors = np.linalg.eigh(covariance)
    normal = vectors[:, :, 0]
    planar = (values[:, 1] - values[:, 0]) / np.maximum(values[:, 2], 1e-12)
    radius = np.clip(np.median(distance[:, 1:4], axis=1) * SIGMA_PER_SPACING, MIN_RADIUS_M, MAX_RADIUS_M)
    return normal.astype(np.float32), radius.astype(np.float32), np.clip(planar, 0, 1).astype(np.float32)


def tour_block(block, window, cars, stations):
    """Measured points of one block window, cropped to street + sidewalk (no interiors), with kinds and per-station classes.
    Uses the block's full path, so stations line up with the analysis."""
    path_xyz = np.asarray(block["path"])
    poses = np.tile(np.eye(4), (len(path_xyz), 1, 1))
    poses[:, :3, 3] = path_xyz
    path = ss.Trajectory(poses)
    if block["drive"] == "pacific":
        data = np.load(sn.CACHE / "passes" / f"{sn.pass_key(block)}.npz")
        xyz, bright, rgb = data["xyz"].astype(np.float64), data["bright"], None
    else:
        import open3d as o3d
        cloud = o3d.io.read_point_cloud(str(ROOT / "out" / block["drive"] / "map.ply"))
        xyz, rgb = np.asarray(cloud.points), np.asarray(cloud.colors).astype(np.float32)
        lo, hi = path_xyz[:, :2].min(axis=0) - 30, path_xyz[:, :2].max(axis=0) + 30
        box = np.all((xyz[:, :2] > lo) & (xyz[:, :2] < hi), axis=1)
        xyz, rgb = xyz[box], rgb[box]
        bright = rgb.mean(axis=1)
    s, d, h = path.local(xyz)
    saved = np.load(OUT / "blocks" / f"{block['id']}.npz")
    grid = ss.Grid(path.length)
    inside = (s >= 0) & (s <= path.length) & (np.abs(d) < ss.MAX_OFFSET) & (h > -4) & (h < 12)
    ground = grid.lowest(s[inside], d[inside], h[inside])
    road = lp.road_level(grid, ground)
    keep = inside & (s >= window[0] - 25) & (s <= window[1] + 35)
    s, d, h, bright = s[keep], d[keep], h[keep], bright[keep]
    rgb = rgb[keep] if rgb is not None else None
    row, _ = grid.index(s, d)
    above = h - road[row]
    curb = np.where(d > 0, saved["left"][row], saved["right"][row])
    corridor = (np.abs(d) < curb + CORRIDOR_SIDEWALK_M) & (above < CORRIDOR_TOP_M) & (above > -0.5)
    s, d, above, bright, curb = s[corridor], d[corridor], above[corridor], bright[corridor], curb[corridor]
    rgb = rgb[corridor] if rgb is not None else None
    kind = np.zeros(len(s), dtype=np.uint8)
    kind[(np.abs(d) > curb) & (above < 0.4)] = 1
    kind[above >= 0.25] = 2
    for _, car in cars[cars["block"] == block["id"]].iterrows():
        sign = 1 if car["side"] == "left" else -1
        lowd, highd = sorted((sign * car["inner_m"], sign * car["outer_m"]))
        kind[(s > car["s_start"]) & (s < car["s_end"]) & (d > lowd - 0.2) & (d < highd + 0.2) & (above > 0.15) & (above < 2.8)] = 3
    if rgb is not None:  # colour map is 5 cm voxels: thin to ~8 cm so a frame costs the same as the 10 cm pass clouds
        cells = np.floor(np.stack([s, d, above], axis=1) / TOUR_THIN_M).astype(np.int64)
        _, first = np.unique(cells, axis=0, return_index=True)
        s, d, above, bright, kind, rgb = s[first], d[first], above[first], bright[first], kind[first], rgb[first]
    mine = stations[stations["block"] == block["id"]]
    one_way = bool(block.get("one_way"))
    normal, radius, planar = surfels(np.stack([s, d, above], axis=1))
    out = {"s": s.astype(np.float32), "d": d.astype(np.float32), "z": above.astype(np.float32), "bright": bright.astype(np.float16),
           "kind": kind, "normal": normal, "radius": radius, "planar": planar, "window": np.array(window, np.float32),
           "st_s": mine["s"].to_numpy(), "st_right": (mine["category"] if one_way else mine["category_right_dir"]).to_numpy(),
           "st_left": (mine["category"] if one_way else mine["category_left_dir"]).to_numpy(), "st_measured": mine["measured"].to_numpy()}
    if rgb is not None:
        out["rgb"] = rgb.astype(np.float32)
    return out
