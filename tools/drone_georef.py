import json
from pathlib import Path

import numpy as np
from scipy.ndimage import rotate
from settings import DATA_DIR

OUT = DATA_DIR / "out" / "drone_traffic"
COARSE_M = 4.0
LAT0 = 37.76
LON0 = -122.44
EARTH_M = 6371000.0
PROBES = {"start": (0.0, 0.0), "park": (-230.0, -300.0), "woods_top": (300.0, 550.0), "map_bottom": (0.0, -700.0)}


def main():
    locate = json.loads((OUT / "locate.json").read_text())
    city_origin = city_origin_metres()
    patch_origin = np.array(locate["patch_origin"])
    shape = locate["patch_shape"]
    rows, cols = np.mgrid[0:shape[0], 0:shape[1]]
    candidates = []
    seen = set()
    for result in locate["results"]:
        key = round(result["angle_deg"] / 90) % 4
        if key in seen:
            continue
        seen.add(key)
        angle = result["angle_deg"]
        turned_rows = rotate(rows.astype(float) + 1, angle, reshape=True, order=0, cval=0)
        turned_cols = rotate(cols.astype(float) + 1, angle, reshape=True, order=0, cval=0)
        valid = turned_rows > 0
        out_rows, out_cols = np.nonzero(valid)
        source_xy = patch_origin + (np.stack([turned_cols[valid] - 1, turned_rows[valid] - 1], axis=1) + 0.5) * COARSE_M
        target_xy = city_origin + (np.stack([out_cols + result["col"], out_rows + result["row"]], axis=1) + 0.5) * COARSE_M
        design = np.c_[source_xy, np.ones(len(source_xy))]
        affine, *_ = np.linalg.lstsq(design, target_xy, rcond=None)
        linear = affine[:2].T
        u, s, vt = np.linalg.svd(linear)
        rotation = u @ vt
        heading = float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0])))
        translation = target_xy.mean(axis=0) - (rotation @ source_xy.mean(axis=0))
        probes = {}
        for name, xy in PROBES.items():
            metres = rotation @ np.array(xy) + translation
            probes[name] = to_lonlat(metres).round(6).tolist()
        candidates.append({"score": result["score"], "angle": angle, "rotation_deg": heading, "det": float(np.linalg.det(linear)), "singular": s.tolist(), "R": rotation.tolist(), "t": translation.tolist(), "probes": probes})
        print(json.dumps(candidates[-1]))
    (OUT / "georef_candidates.json").write_text(json.dumps(candidates, indent=1))


def city_origin_metres():
    data = json.loads((OUT / "ref" / "sf_streets_centrelines.geojson").read_text())
    points = []
    for feature in data["features"]:
        geometry = feature["geometry"]
        if geometry is None or geometry["type"] != "LineString":
            continue
        points.append(to_metres(np.array(geometry["coordinates"])))
    return np.concatenate(points).min(axis=0)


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
