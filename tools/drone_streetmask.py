import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_opening, grey_opening, rotate, uniform_filter
from settings import DATA_DIR

OUT = DATA_DIR / "out" / "drone_traffic"
GRID_ANGLE_DEG = 4.0
TERRAIN_WINDOW_M = 40.0
LOW_M = 1.2
CORRIDOR_M = 50.0
STEP = 2


def main():
    grid = json.loads((OUT / "grid.json").read_text())
    crop = json.loads((OUT / "map_extent.json").read_text())["crop"]
    ground = np.load(OUT / "ground.npz")["ground"][crop[0]:crop[1], crop[2]:crop[3]][::STEP, ::STEP]
    cell = grid["cell"] * STEP
    seen = ~np.isnan(ground)
    filled = np.where(seen, ground, np.nanmax(ground) + 50)
    window = int(TERRAIN_WINDOW_M / cell)
    terrain = grey_opening(filled, size=(window, window))
    terrain = uniform_filter(terrain, size=window // 2)
    low = seen & (filled - terrain < LOW_M)
    turned = rotate(low.astype(np.uint8), GRID_ANGLE_DEG, reshape=False, order=0) > 0
    length = int(CORRIDOR_M / cell)
    corridors = binary_opening(turned, np.ones((1, length))) | binary_opening(turned, np.ones((length, 1)))
    back = rotate(corridors.astype(np.uint8), -GRID_ANGLE_DEG, reshape=False, order=0) > 0
    np.savez_compressed(OUT / "street_mask.npz", mask=back, low=low, cell=cell, extent=json.loads((OUT / "map_extent.json").read_text())["extent"])
    print("low cells", int(low.sum()), "corridor cells", int(back.sum()), back.shape)


if __name__ == "__main__":
    main()
