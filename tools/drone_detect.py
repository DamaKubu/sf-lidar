import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import maximum_filter, minimum_filter, median_filter
from settings import DATA_DIR

OUT = DATA_DIR / "out" / "drone_traffic"
CHUNK_DIR = OUT / "chunks"
GROUND_PERCENTILE = 10
ELEVATED_LOW_M = 0.5
ELEVATED_HIGH_M = 5.0
STATIC_RATIO = 0.25
MIN_OBSERVED_FRAMES = 25
FLAT_WINDOW = 5
FLAT_RANGE_M = 1.5
NEIGHBOUR_CELLS = 2
MIN_COMPONENT_CELLS = 2


def main():
    grid = json.loads((OUT / "grid.json").read_text())
    size = grid["size"]
    cell = grid["cell"]
    origin = np.array(grid["origin"])
    data = load_chunks()
    print("entries", len(data["cells"]), flush=True)
    ground = ground_model(data, size)
    flat = flatness(ground)
    height = data["zmax"] - ground.reshape(-1)[data["cells"]]
    elevated = (height > ELEVATED_LOW_M) & (height < ELEVATED_HIGH_M)
    observed = np.bincount(data["cells"], minlength=size * size)
    elevated_count = np.bincount(data["cells"][elevated], minlength=size * size)
    ratio = elevated_count / np.maximum(observed, 1)
    open_cell = (ratio < STATIC_RATIO) & (observed >= MIN_OBSERVED_FRAMES) & flat.reshape(-1)
    dynamic = elevated & open_cell[data["cells"]]
    dynamic_count = np.bincount(data["cells"][dynamic], minlength=size * size)
    np.savez_compressed(OUT / "ground.npz", ground=ground.astype(np.float32), observed=observed.reshape(size, size).astype(np.int32), static_ratio=ratio.reshape(size, size).astype(np.float32), open_cell=open_cell.reshape(size, size), dynamic_count=dynamic_count.reshape(size, size).astype(np.int32))
    print("open cells", int(open_cell.sum()), "dynamic entries", int(dynamic.sum()), flush=True)
    rows = detect(data, dynamic, height, size, cell, origin)
    header = "frame,t,x,y,length,width,area,hmax,hmed,ncells,range,heading"
    np.savetxt(OUT / "detections.csv", np.array(rows), delimiter=",", header=header, comments="", fmt="%.3f")
    print("detections", len(rows))


def load_chunks():
    parts = []
    for path in sorted(CHUNK_DIR.glob("cells_*.npz")):
        part = np.load(path)
        frames = np.repeat(np.arange(len(part["lengths"])) + int(part["first_frame"]), part["lengths"])
        parts.append({"cells": part["cells"], "zmin": part["zmin"], "zmax": part["zmax"], "tmax": part["tmax"], "range": part["range"].astype(np.float32), "frame": frames.astype(np.int32)})
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


def ground_model(data, size):
    order = np.lexsort((data["zmin"], data["cells"]))
    cells = data["cells"][order]
    zmin = data["zmin"][order]
    first = np.flatnonzero(np.r_[True, cells[1:] != cells[:-1]])
    counts = np.diff(np.r_[first, len(cells)])
    pick = first + (counts * GROUND_PERCENTILE // 100)
    ground = np.full(size * size, np.nan, np.float32)
    ground[cells[first]] = zmin[pick]
    ground = ground.reshape(size, size)
    filled = np.where(np.isnan(ground), np.nanmax(ground), ground)
    smoothed = median_filter(filled, size=3)
    return np.where(np.isnan(ground), np.nan, smoothed)


def flatness(ground):
    high = np.where(np.isnan(ground), -1e4, ground)
    low = np.where(np.isnan(ground), 1e4, ground)
    spread = maximum_filter(high, size=FLAT_WINDOW) - minimum_filter(low, size=FLAT_WINDOW)
    return (spread < FLAT_RANGE_M) & ~np.isnan(ground)


def detect(data, dynamic, height, size, cell, origin):
    rows = []
    index = np.flatnonzero(dynamic)
    frames = data["frame"][index]
    boundaries = np.flatnonzero(np.r_[True, frames[1:] != frames[:-1], True])
    offsets = neighbour_offsets(size)
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        members = index[start:end]
        keys = data["cells"][members]
        order = np.argsort(keys)
        members = members[order]
        keys = keys[order]
        labels = components(keys, offsets)
        frame = int(data["frame"][members[0]])
        for label in np.unique(labels):
            group = members[labels == label]
            if len(group) < MIN_COMPONENT_CELLS:
                continue
            rows.append(describe(frame, group, data, height, size, cell, origin))
        if frame % 200 == 0:
            print("frame", frame, "detections so far", len(rows), flush=True)
    return rows


def neighbour_offsets(size):
    offsets = []
    for dy in range(0, NEIGHBOUR_CELLS + 1):
        for dx in range(-NEIGHBOUR_CELLS, NEIGHBOUR_CELLS + 1):
            if dy == 0 and dx <= 0:
                continue
            offsets.append((dx, dy, dy * size + dx))
    return offsets


def components(keys, offsets):
    count = len(keys)
    left = []
    right = []
    for dx, dy, offset in offsets:
        target = keys + offset
        position = np.searchsorted(keys, target)
        position = np.minimum(position, count - 1)
        hit = keys[position] == target
        left.append(np.flatnonzero(hit))
        right.append(position[hit])
    left = np.concatenate(left)
    right = np.concatenate(right)
    graph = coo_matrix((np.ones(len(left)), (left, right)), shape=(count, count))
    return connected_components(graph, directed=False)[1]


def describe(frame, group, data, height, size, cell, origin):
    keys = data["cells"][group]
    x = origin[0] + (keys % size + 0.5) * cell
    y = origin[1] + (keys // size + 0.5) * cell
    xy = np.stack([x, y], axis=1)
    centre = xy.mean(axis=0)
    length = cell
    width = cell
    heading = 0.0
    if len(keys) >= 3:
        values, vectors = np.linalg.eigh(np.cov((xy - centre).T))
        axis = vectors[:, 1]
        heading = float(np.degrees(np.arctan2(axis[1], axis[0])))
        along = (xy - centre) @ axis
        across = (xy - centre) @ vectors[:, 0]
        length = float(along.max() - along.min() + cell)
        width = float(across.max() - across.min() + cell)
    elif len(keys) == 2:
        length = float(np.linalg.norm(xy[0] - xy[1]) + cell)
    h = height[group]
    return [frame, float(data["tmax"][group].mean()), centre[0], centre[1], length, width, len(keys) * cell * cell, float(h.max()), float(np.median(h)), len(keys), float(data["range"][group].mean()), heading]


if __name__ == "__main__":
    main()
