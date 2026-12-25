"""Final video, sidewalk shot: the checked clear widths (walk_permanent_people.py) for the left sidewalk, and plain grey ground where the
scanner saw none (behind parked cars), so the pavement is one surface. -> scene/walk_clear.csv, scene/walk_floor.npz"""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from fv_kit import OUT, SCENE, street

SPAN = (57.0, 100.0)
CELL = 0.1
FILL_M = 0.04


def main():
    table = pd.read_csv(OUT / "walk_check" / "width_checked.csv")
    table = table[(table["side"] == "left") & (table["s"] > SPAN[0]) & (table["s"] < SPAN[1])]
    table[["s", "clear", "from", "to", "kerb", "wall", "observed"]].to_csv(SCENE / "walk_clear.csv", index=False)
    load = lambda n: np.load(SCENE / f"walk_{n}.npy", mmap_mode="r")
    s, d, above = np.array(load("s")), np.array(load("d")), np.array(load("above"))
    ground = (above < 0.075) & (s > SPAN[0] - 1) & (s < SPAN[1] + 1) & (d > 1.0) & (d < 7.4)
    s, d, xyz, rgb = s[ground], d[ground], np.array(load("xyz"))[ground], np.array(load("rgb"))[ground]
    place = street("chinatown")
    up = xyz[:, 2] - place.z(s)
    gs, gd = np.arange(SPAN[0], SPAN[1], FILL_M), np.arange(1.2, 7.35, FILL_M)
    ms, md = (a.ravel() for a in np.meshgrid(gs, gd, indexing="ij"))
    kerb = np.interp(ms, table["s"], table["kerb"])
    walk, own = md > kerb, d > np.interp(s, table["s"], table["kerb"])
    height, colour = np.zeros(len(ms)), np.zeros((len(ms), 3))
    for part in (True, False):
        here, tree = walk == part, cKDTree(np.c_[s[own == part] / 3, d[own == part]])
        _, near = tree.query(np.c_[ms[here] / 3, md[here]], k=60, workers=-1)
        height[here] = np.median(up[own == part][near], axis=1)
        colour[here] = np.median(rgb[own == part], axis=0)
    height = gaussian_filter(height.reshape(len(gs), len(gd)), (6, 1)).ravel()
    gap, _ = cKDTree(np.c_[s, d]).query(np.c_[ms, md], workers=-1)
    empty = gap > 0.045
    points = place.world(ms[empty], md[empty], height[empty])
    np.savez(SCENE / "walk_floor.npz", xyz=points.astype(np.float32), rgb=(colour[empty] * 0.8).astype(np.float32), s=ms[empty].astype(np.float32))
    print(table[["s", "clear", "from", "to", "kerb"]].iloc[::1].round(2).to_string(), empty.mean())


if __name__ == "__main__":
    main()
