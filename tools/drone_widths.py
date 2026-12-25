import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from settings import DATA_DIR

OUT = DATA_DIR / "out" / "drone_traffic"
REF = OUT / "ref"
LAT0 = 37.76
LON0 = -122.44
EARTH_M = 6371000.0
STEP_M = 2.0
OFFSETS_M = np.arange(-16.0, 16.01, 0.25)
INTERSECTION_CLEAR_M = 14.0
LOW_PERCENTILE = 15
CROWN_HALF_M = 2.0
KERB_RISE_M = 0.08
MIN_PROFILES = 40
BOOT = 500


def main():
    georef = json.loads((OUT / "georef_v2.json").read_text())
    rotation = np.array(georef["R"])
    translation = np.array(georef["t"])
    grid = json.loads((OUT / "grid.json").read_text())
    ground = np.load(OUT / "ground.npz")["ground"]
    data = json.loads((REF / "sf_streets_centrelines.geojson").read_text())
    lines = {}
    nodes = []
    for feature in data["features"]:
        geometry = feature["geometry"]
        if geometry is None or geometry["type"] != "LineString":
            continue
        local = (to_metres(np.array(geometry["coordinates"])) - translation) @ rotation
        if not ((np.abs(local[:, 0] - 100) < 700) & (np.abs(local[:, 1]) < 900)).any():
            continue
        lines.setdefault(feature["properties"]["streetname"], []).append(local)
        nodes.append(local[0])
        nodes.append(local[-1])
    nodes = cKDTree(np.array(nodes))
    rows = []
    rng = np.random.default_rng(0)
    for name, parts in sorted(lines.items()):
        profiles = []
        for line in parts:
            for a, b in zip(line[:-1], line[1:]):
                length = np.linalg.norm(b - a)
                if length < STEP_M:
                    continue
                along = (b - a) / length
                normal = np.array([-along[1], along[0]])
                for s in np.arange(0, length, STEP_M):
                    centre = a + along * s
                    if nodes.query(centre)[0] < INTERSECTION_CLEAR_M:
                        continue
                    xy = centre[None, :] + OFFSETS_M[:, None] * normal[None, :]
                    z = sample(ground, grid, xy)
                    middle = np.abs(OFFSETS_M) <= CROWN_HALF_M
                    if np.isnan(z[middle]).mean() > 0.5:
                        continue
                    profiles.append(z - np.nanmedian(z[middle]))
        if len(profiles) < MIN_PROFILES:
            continue
        profiles = np.array(profiles)
        width, left, right = kerb_width(profiles)
        boot = []
        for _ in range(BOOT):
            pick = rng.integers(0, len(profiles), len(profiles))
            boot.append(kerb_width(profiles[pick])[0])
        boot = np.array([value for value in boot if np.isfinite(value)])
        rows.append({"street": name, "profiles": len(profiles), "kerb_to_kerb_m": round(width, 2), "left_m": round(left, 2), "right_m": round(right, 2), "ci_low": round(float(np.percentile(boot, 2.5)), 2) if len(boot) else "", "ci_high": round(float(np.percentile(boot, 97.5)), 2) if len(boot) else ""})
        print(rows[-1], flush=True)
        np.save(OUT / f"profile_{name.replace(' ', '_')}.npy", np.nanpercentile(profiles, LOW_PERCENTILE, axis=0))
    with open(OUT / "street_widths_lidar.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def kerb_width(profiles):
    low = np.nanpercentile(profiles, LOW_PERCENTILE, axis=0)
    centre = len(OFFSETS_M) // 2
    left = edge(low[centre::-1], -1)
    right = edge(low[centre:], 1)
    return right - left, left, right


def edge(half, sign):
    for index, value in enumerate(half):
        if np.isfinite(value) and value > KERB_RISE_M:
            return sign * index * (OFFSETS_M[1] - OFFSETS_M[0])
    return float("nan")


def sample(ground, grid, xy):
    ix = np.floor((xy[:, 0] - grid["origin"][0]) / grid["cell"]).astype(int)
    iy = np.floor((xy[:, 1] - grid["origin"][1]) / grid["cell"]).astype(int)
    inside = (ix >= 0) & (iy >= 0) & (ix < ground.shape[1]) & (iy < ground.shape[0])
    z = np.full(len(xy), np.nan)
    z[inside] = ground[iy[inside], ix[inside]]
    return z


def to_metres(lonlat):
    x = np.radians(lonlat[:, 0] - LON0) * EARTH_M * np.cos(np.radians(LAT0))
    y = np.radians(lonlat[:, 1] - LAT0) * EARTH_M
    return np.stack([x, y], axis=1)


if __name__ == "__main__":
    main()
