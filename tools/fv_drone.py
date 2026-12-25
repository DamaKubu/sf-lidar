"""Final video: the hilltop drone recording as points, streets in native colour and roofs in grey; yards and anything
lower than a roof off the street are dropped -> out/final_video/scene/drone_{wide,cross}_*.npy
Natural colour is kept only outside every city parcel (DataSF acdm-wktn, scene/drone_parcels.geojson)."""
import json
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, median_filter
from scipy.spatial import cKDTree
from settings import DATA_DIR

ROOT = DATA_DIR
DRONE = ROOT / "out" / "drone_traffic"
SCENE = ROOT / "out" / "final_video" / "scene"
CORRIDOR_M = 11.5
ROOF_M = 4.0
LANE_M = 3.2
CROSS = (31.0, -292.0, 48.0)
WIDE_VOXEL, CROSS_VOXEL = 0.3, 0.1
STEP = {"wide": 2, "cross": 1}
PARCEL_CELL_M, PARCEL_MARGIN_M = 0.25, 0.6
GREY_TERRACES = ("RAYCLIFF TER", "NORMANDIE TER")   # city streets, but short ones between houses: shown in grey
TERRACE_M = 11.5
SURFACE_CELL_M = 0.6
WORK = {}


def centreline():
    sys.path.insert(0, str(DRONE / "scripts"))
    import drone_refine as refine
    g = json.loads((DRONE / "georef_v2.json").read_text())
    r, t = np.array(g["R"]), np.array(g["t"])
    extent = json.loads((DRONE / "map_extent.json").read_text())["extent"]
    refine.SAMPLE_M = 1.0
    return (refine.centreline_points(r, t, extent) - t) @ r


def private(xy):
    """True inside a parcel (or within the margin of one): never natural colour."""
    sys.path.insert(0, str(DRONE / "scripts"))
    import drone_refine as refine
    g = json.loads((DRONE / "georef_v2.json").read_text())
    r, t = np.array(g["R"]), np.array(g["t"])
    low = xy.min(axis=0) - 5
    size = ((xy.max(axis=0) + 5 - low) / PARCEL_CELL_M).astype(int) + 1
    mask = np.zeros((size[1], size[0]), np.uint8)
    for feature in json.loads((SCENE / "drone_parcels.geojson").read_text())["features"]:
        for polygon in feature["geometry"]["coordinates"]:
            ring = (refine.to_metres(np.array(polygon[0])[:, :2]) - t) @ r
            cv2.fillPoly(mask, [np.round((ring - low) / PARCEL_CELL_M).astype(np.int32)], 255)
    reach = int(np.ceil(PARCEL_MARGIN_M / PARCEL_CELL_M))
    mask = cv2.dilate(mask, np.ones((2 * reach + 1, 2 * reach + 1), np.uint8))
    cell = ((xy - low) / PARCEL_CELL_M).astype(int)
    return mask[cell[:, 1], cell[:, 0]] > 0


def terraces(xy):
    sys.path.insert(0, str(DRONE / "scripts"))
    import drone_refine as refine
    g = json.loads((DRONE / "georef_v2.json").read_text())
    r, t = np.array(g["R"]), np.array(g["t"])
    near, other = [], []
    for feature in json.loads((DRONE / "ref" / "sf_streets_centrelines.geojson").read_text())["features"]:
        if feature["geometry"] is None or feature["geometry"]["type"] != "LineString":
            continue
        line = (refine.to_metres(np.array(feature["geometry"]["coordinates"])) - t) @ r
        if np.hypot(*line.mean(axis=0)) > 900:
            continue
        for a, b in zip(line[:-1], line[1:]):
            points = a + (b - a) * np.linspace(0, 1, int(np.linalg.norm(b - a)) + 2)[:, None]
            (near if feature["properties"]["streetname"] in GREY_TERRACES else other).append(points)
    far, _ = cKDTree(np.concatenate(near)).query(xy, distance_upper_bound=60)
    street, _ = cKDTree(np.concatenate(other)).query(xy, distance_upper_bound=60)
    return (far < TERRACE_M) & (street > CORRIDOR_M - 1)


def init(kind):
    from ouster.sdk import core, open_source
    source = open_source(str(DRONE / "drone_slam.osf"))
    WORK.update({"source": source, "lut": core.XYZLut(source[0][0].sensor_info), "kind": kind, "tree": cKDTree(centreline()),
                 "scale": json.loads((DRONE / "colour_scale.json").read_text())["scale"]})


def chunk(frames):
    kind = WORK["kind"]
    voxel = WIDE_VOXEL if kind == "wide" else CROSS_VOXEL
    keys, sums = [], []
    for index in frames:
        frame = WORK["source"][index][0]
        poses = np.asarray(frame.body_to_world).reshape(-1, 4, 4)
        rng = frame.field("RANGE")
        ok = (rng > 8000) & (rng < 230000)
        xyz = (np.einsum("wij,hwj->hwi", poses[:, :3, :3], WORK["lut"](rng)) + poses[None, :, :3, 3])[ok]
        rgb = frame.field("RGB")[ok].astype(np.float32) / WORK["scale"]
        if kind == "cross":
            near = np.hypot(xyz[:, 0] - CROSS[0], xyz[:, 1] - CROSS[1]) < CROSS[2]
            xyz, rgb = xyz[near], rgb[near]
        if len(xyz) == 0:
            continue
        c = np.floor(xyz / voxel).astype(np.int64) + (1 << 20)
        k, inverse = np.unique((c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2], return_inverse=True)
        s = np.stack([np.bincount(inverse, weights=w, minlength=len(k)) for w in (np.ones(len(rgb)), rgb[:, 0], rgb[:, 1], rgb[:, 2])] + [np.ones(len(k))], axis=1)
        keys.append(k); sums.append(s.astype(np.float32))
        if len(keys) > 12:
            keys, sums = [[x] for x in reduce(keys, sums)]
    return reduce(keys, sums) if keys else (np.zeros(0, np.int64), np.zeros((0, 5), np.float32))


def reduce(keys, sums):
    k, inverse = np.unique(np.concatenate(keys), return_inverse=True)
    s = np.concatenate(sums)
    return k, np.stack([np.bincount(inverse, weights=s[:, j], minlength=len(k)) for j in range(s.shape[1])], axis=1).astype(np.float32)


def junction(xyz, street, offset, above, passing):
    """Close view: a finer road surface, and only the surface itself kept on the carriageway (no half-seen cars or people)."""
    low = xyz.min(axis=0)[:2]
    cell = np.floor((xyz[:, :2] - low) / SURFACE_CELL_M).astype(int)
    shape = cell.max(axis=0) + 1
    flat = cell[:, 0] * shape[1] + cell[:, 1]
    use = street & (np.abs(above) < 0.8)
    order = np.lexsort((xyz[use, 2], flat[use]))
    f = flat[use][order]
    first = np.flatnonzero(np.r_[True, f[1:] != f[:-1]])
    count = np.diff(np.r_[first, len(f)])
    level = np.full(shape[0] * shape[1], np.nan)
    level[f[first]] = xyz[use, 2][order][first + (count * 0.3).astype(int)]
    level = level.reshape(shape)
    index = distance_transform_edt(np.isnan(level), return_distances=False, return_indices=True)
    level = gaussian_filter(median_filter(level[tuple(index)], 7), 1.0)
    fine = xyz[:, 2] - level[cell[:, 0], cell[:, 1]]
    return np.where(street, fine, above), passing | (street & (offset < 6.6) & (np.abs(fine) > 0.14))


def build(kind):
    started = time.time()
    frames = np.arange(0, 2020, STEP[kind])
    with Pool(24, initializer=init, initargs=(kind,)) as pool:
        parts = pool.map(chunk, np.array_split(frames, 96), chunksize=1)
    keys, sums = reduce([p[0] for p in parts], [p[1] for p in parts])
    voxel = WIDE_VOXEL if kind == "wide" else CROSS_VOXEL
    xyz = (((keys[:, None] >> np.array([42, 21, 0])) & ((1 << 21) - 1)) - (1 << 20) + 0.5) * voxel
    good = sums[:, 4] >= 2
    xyz, sums = xyz[good], sums[good]
    rgb = sums[:, 1:4] / sums[:, :1]
    line = centreline()
    offset, _ = cKDTree(line).query(xyz[:, :2], workers=-1)
    road = offset < 6
    low = xyz.min(axis=0)[:2]
    cell = np.floor((xyz[:, :2] - low) / 2.0).astype(int)
    shape = cell.max(axis=0) + 1
    flat = cell[:, 0] * shape[1] + cell[:, 1]
    level = np.full(shape[0] * shape[1], np.nan)
    order = np.lexsort((xyz[road, 2], flat[road]))
    f = flat[road][order]
    first = np.flatnonzero(np.r_[True, f[1:] != f[:-1]])
    count = np.diff(np.r_[first, len(f)])
    level[f[first]] = xyz[road, 2][order][first + (count * 0.1).astype(int)]
    level = level.reshape(shape)
    index = distance_transform_edt(np.isnan(level), return_distances=False, return_indices=True)
    terrain = gaussian_filter(level[tuple(index)], 1.2)
    above = xyz[:, 2] - terrain[cell[:, 0], cell[:, 1]]
    fenced = private(xyz[:, :2])
    side = terraces(xyz[:, :2])
    street = (offset < CORRIDOR_M) & ~fenced & ~side & (above > -1.5) & (above < 14)
    passing = street & (offset < LANE_M) & (above > 0.45)
    if kind == "cross":
        above, passing = junction(xyz, street, offset, above, passing)
    roof = (fenced | side | (offset >= CORRIDOR_M)) & (above > ROOF_M) & (above < 45)
    lane = side & ~fenced & (np.abs(above) < 0.4)
    roof |= lane
    print(kind, "natural-colour points inside a parcel", int((street & fenced).sum()), "masked that were in colour before", int(((offset < CORRIDOR_M) & (fenced | side)).sum()), flush=True)
    keep = (street & ~passing) | roof
    xyz, rgb, street, above = xyz[keep], rgb[keep], street[keep], above[keep]
    distance, near = cKDTree(xyz).query(xyz, k=8, workers=-1)
    fine = distance[:, 4] < voxel * 4
    local = xyz[near] - xyz[near].mean(axis=1, keepdims=True)
    values, vectors = np.linalg.eigh(np.einsum("nki,nkj->nij", local, local).astype(np.float32))
    planar = np.clip((values[:, 1] - values[:, 0]) / np.maximum(values[:, 2], 1e-9), 0, 1)
    normal = vectors[:, :, 0]
    light = 0.45 + 0.75 * np.abs(normal @ (np.array([0.35, -0.45, 0.82])))
    grey = 0.16 * light[:, None] * np.array([0.72, 0.86, 1.1])
    rgb = np.where(street[:, None], rgb, grey)
    for name, value in {"xyz": xyz, "rgb": rgb, "radius": np.clip(distance[:, 4], voxel, voxel * 3), "normal": normal, "planar": planar, "above": above, "street": street}.items():
        np.save(SCENE / f"drone_{kind}_{name}.npy", value[fine].astype(bool if name == "street" else np.float32))
    print(kind, f"{fine.sum():,}", "street", int(street.sum()), f"{time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        build(name)
