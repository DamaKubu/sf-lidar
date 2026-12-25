import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from settings import DATA_DIR

OUT = DATA_DIR / "out" / "drone_traffic"
MIN_POINTS = 3
DPI = 150


def main():
    grid = json.loads((OUT / "grid.json").read_text())
    rgb_map = np.load(OUT / "rgb_map.npz")
    ground = np.load(OUT / "ground.npz")
    poses = np.load(OUT / "poses.npy")
    size = grid["size"]
    cell = grid["cell"]
    origin = np.array(grid["origin"])
    seen = rgb_map["n"] >= MIN_POINTS
    rows = np.flatnonzero(seen.any(axis=1))
    cols = np.flatnonzero(seen.any(axis=0))
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    extent = [origin[0] + c0 * cell, origin[0] + c1 * cell, origin[1] + r0 * cell, origin[1] + r1 * cell]
    (OUT / "map_extent.json").write_text(json.dumps({"extent": extent, "crop": [int(r0), int(r1), int(c0), int(c1)]}))
    rgb = rgb_map["rgb"][r0:r1, c0:c1]
    rgb = np.clip(rgb / max(np.percentile(rgb[seen[r0:r1, c0:c1]], 99), 1e-6), 0, 1)
    rgb[~seen[r0:r1, c0:c1]] = 0
    plt.imsave(OUT / "map_rgb.png", rgb[::-1])
    height = ground["ground"][r0:r1, c0:c1]
    shade = hillshade(height, cell)
    figure, axis = plt.subplots(figsize=(14, 14))
    axis.imshow(shade, cmap="gray", origin="lower", extent=extent)
    shown = axis.imshow(height, cmap="terrain", alpha=0.45, origin="lower", extent=extent)
    figure.colorbar(shown, ax=axis, shrink=0.6, label="ground z (m, SLAM frame)")
    axis.plot(poses[:, 2], poses[:, 3], "r-", linewidth=0.8)
    axis.plot(poses[0, 2], poses[0, 3], "ro")
    axis.set_title("Ground model and drone path (start = dot)")
    figure.savefig(OUT / "map_ground.png", dpi=DPI, bbox_inches="tight")
    plt.close(figure)
    dynamic = ground["dynamic_count"][r0:r1, c0:c1].astype(float)
    figure, axis = plt.subplots(figsize=(14, 14))
    axis.imshow(rgb, origin="lower", extent=extent)
    masked = np.ma.masked_less(dynamic, 3)
    shown = axis.imshow(np.log10(masked), cmap="autumn", origin="lower", extent=extent, alpha=0.8)
    figure.colorbar(shown, ax=axis, shrink=0.6, label="log10 moving-object hits")
    axis.set_title("Where moving objects were seen")
    figure.savefig(OUT / "map_dynamic.png", dpi=DPI, bbox_inches="tight")
    plt.close(figure)
    print("extent", extent)


def hillshade(height, cell):
    filled = np.where(np.isnan(height), np.nanmin(height), height)
    dy, dx = np.gradient(filled, cell)
    slope = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    azimuth = np.radians(315)
    altitude = np.radians(45)
    shade = np.sin(altitude) * np.cos(slope) + np.cos(altitude) * np.sin(slope) * np.cos(azimuth - aspect)
    shade[np.isnan(height)] = 0
    return shade


if __name__ == "__main__":
    main()
