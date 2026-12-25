import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, rotate, zoom
from scipy.signal import fftconvolve
from settings import DATA_DIR

OUT = DATA_DIR / "out" / "drone_traffic"
REF = OUT / "ref"
COARSE_M = 4.0
LAT0 = 37.76
LON0 = -122.44
EARTH_M = 6371000.0
ROAD_HALF_WIDTH_CELLS = 2
MIN_DYNAMIC_HITS = 3
ANGLE_STEP = 1.0
TOP_PEAKS = 8


def main():
    parser = argparse.ArgumentParser(description="Find where the drone map sits in SF by matching moving-traffic cells to street centrelines over all rotations.")
    parser.add_argument("--angles", default="0:360")
    parser.add_argument("--mask", choices=["traffic", "cars", "streets"], default="cars")
    args = parser.parse_args()
    grid = json.loads((OUT / "grid.json").read_text())
    ground = np.load(OUT / "ground.npz")
    traffic = ground["dynamic_count"] >= MIN_DYNAMIC_HITS
    if args.mask == "cars":
        traffic = car_mask(grid, traffic.shape)
    cell = grid["cell"]
    origin = np.array(grid["origin"])
    if args.mask == "streets":
        street = np.load(OUT / "street_mask.npz")
        traffic = street["mask"]
        cell = float(street["cell"])
        origin = np.array([street["extent"][0], street["extent"][2]])
    factor = int(COARSE_M / cell)
    height = (traffic.shape[0] // factor) * factor
    width = (traffic.shape[1] // factor) * factor
    coarse = traffic[:height, :width].reshape(height // factor, factor, width // factor, factor).any(axis=(1, 3))
    rows = np.flatnonzero(coarse.any(axis=1))
    cols = np.flatnonzero(coarse.any(axis=0))
    patch = coarse[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1].astype(np.float32)
    patch_origin = origin + np.array([cols[0], rows[0]]) * COARSE_M
    print("patch", patch.shape, "cells on", int(patch.sum()))
    city, city_origin = city_raster()
    city = city - city.mean()
    print("city raster", city.shape)
    start, end = [float(value) for value in args.angles.split(":")]
    results = []
    for angle in np.arange(start, end, ANGLE_STEP):
        turned = rotate(patch, angle, reshape=True, order=0)
        score = fftconvolve(city, turned[::-1, ::-1], mode="valid")
        best = np.unravel_index(np.argmax(score), score.shape)
        results.append((float(score[best]), float(angle), int(best[0]), int(best[1])))
        if int(angle) % 30 == 0:
            print("angle", angle, "best", score[best], flush=True)
    results.sort(reverse=True)
    report = []
    for score, angle, row, col in results[:TOP_PEAKS]:
        report.append({"score": score, "angle_deg": angle, "row": row, "col": col, "lonlat_of_patch_corner": to_lonlat(city_origin + np.array([col, row]) * COARSE_M).tolist()})
        print(report[-1])
    (OUT / "locate.json").write_text(json.dumps({"patch_origin": patch_origin.tolist(), "patch_shape": list(patch.shape), "results": report}, indent=1))


def car_mask(grid, shape):
    detections = np.genfromtxt(OUT / "detections.csv", delimiter=",", names=True)
    car = (detections["length"] > 3.5) & (detections["length"] < 6.5) & (detections["width"] > 1.5) & (detections["width"] < 3.0) & (detections["hmax"] > 1.2) & (detections["hmax"] < 2.6)
    ix = np.floor((detections["x"][car] - grid["origin"][0]) / grid["cell"]).astype(int)
    iy = np.floor((detections["y"][car] - grid["origin"][1]) / grid["cell"]).astype(int)
    mask = np.zeros(shape, bool)
    mask[iy, ix] = True
    print("car-sized detections", int(car.sum()))
    return mask


def city_raster():
    data = json.loads((REF / "sf_streets_centrelines.geojson").read_text())
    lines = []
    for feature in data["features"]:
        geometry = feature["geometry"]
        if geometry is None or geometry["type"] != "LineString":
            continue
        lines.append(to_metres(np.array(geometry["coordinates"])))
    stacked = np.concatenate(lines)
    origin = stacked.min(axis=0)
    shape = np.ceil((stacked.max(axis=0) - origin) / COARSE_M).astype(int) + 1
    raster = np.zeros((shape[1], shape[0]), bool)
    for line in lines:
        for a, b in zip(line[:-1], line[1:]):
            steps = int(np.ceil(np.linalg.norm(b - a) / (COARSE_M / 2))) + 1
            points = a + (b - a) * np.linspace(0, 1, steps)[:, None]
            cells = np.floor((points - origin) / COARSE_M).astype(int)
            raster[cells[:, 1], cells[:, 0]] = True
    raster = binary_dilation(raster, iterations=ROAD_HALF_WIDTH_CELLS)
    return raster.astype(np.float32), origin


def to_metres(lonlat):
    x = np.radians(lonlat[:, 0] - LON0) * EARTH_M * np.cos(np.radians(LAT0))
    y = np.radians(lonlat[:, 1] - LAT0) * EARTH_M
    return np.stack([x, y], axis=1)


def to_lonlat(xy):
    lon = LON0 + np.degrees(xy[0] / (EARTH_M * np.cos(np.radians(LAT0))))
    lat = LAT0 + np.degrees(xy[1] / EARTH_M)
    return np.array([lon, lat])


if __name__ == "__main__":
    main()
