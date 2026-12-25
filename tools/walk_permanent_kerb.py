"""Permanent clear width, kerb and building lines: the kerb is a near-straight line through the steps seen between parked cars,
the building line is the commonest wall distance. Run after walk_permanent.py, before walk_permanent_width.py. -> walk_check/lines.npz"""
import numpy as np

from walk_permanent import FOLDER

CELL = 0.05
LENGTH_M, ACROSS_M = 308, 10.5
KERB_M, WALL_M = (3.6, 6.6), (6.4, 8.6)
KERB_STEP_M = (0.07, 0.25)
BAND_M = 3.1            # usual kerb-to-building distance, to drop steps that are not the kerb
STATIONS = np.arange(0.5, 307.5, 0.5)


def plan(voxels, sign):
    """Seen from above: the lowest permanent return in each cell, and how many stand at body height."""
    share = voxels["through"] / (voxels["through"] + voxels["hits"])
    keep = (voxels["hits"] >= 3) & (share < 0.2) & (np.sign(voxels["d"]) == sign)
    keep &= (voxels["s"] >= 0) & (voxels["s"] < LENGTH_M) & (np.abs(voxels["d"]) < ACROSS_M)
    row, col = (voxels["s"][keep] / CELL).astype(int), (np.abs(voxels["d"][keep]) / CELL).astype(int)
    up = voxels["up"][keep]
    shape = int(LENGTH_M / CELL), int(ACROSS_M / CELL)
    low, body = np.full(shape, 9.0), np.zeros(shape)
    np.minimum.at(low, (row, col), up)
    tall = (up > 0.45) & (up < 2.2)
    np.add.at(body, (row[tall], col[tall]), 1)
    low = low.astype(np.float32).astype(float)
    low[low > 0.5] = np.nan
    return low, body.astype(np.uint8)


def kerb_steps(low):
    """At each station, the distance of the sharpest kerb-sized step up."""
    out = np.full(len(STATIONS), np.nan)
    for i, s in enumerate(STATIONS):
        near = low[max(int(s / CELL) - 10, 0):int(s / CELL) + 10]
        seen = np.isfinite(near).sum(0)
        profile = np.where(seen >= 3, np.nanmedian(near, axis=0), np.nan)
        best = 0
        for k in range(int(KERB_M[0] / CELL), int(KERB_M[1] / CELL)):
            road, walk = profile[k - 6:k - 1], profile[k + 1:k + 7]
            if np.isfinite(road).sum() < 3 or np.isfinite(walk).sum() < 3:
                continue
            step = np.nanmedian(walk) - np.nanmedian(road)
            if KERB_STEP_M[0] < step < KERB_STEP_M[1] and step > best:
                best, out[i] = step, k * CELL
    return out


def building_line(body):
    wall = np.zeros(len(STATIONS))
    for i, s in enumerate(STATIONS):
        a = int(s / CELL)
        near = body[max(a - 120, 0):a + 120, int(WALL_M[0] / CELL):int(WALL_M[1] / CELL)] >= 4
        wall[i] = WALL_M[0] + (np.convolve(near.sum(0), np.ones(3), "same").argmax() + 0.5) * CELL
    for i, s in enumerate(STATIONS):
        if abs(wall[i] - np.median(wall[np.abs(STATIONS - s) <= 20])) > 0.25:
            wall[i] = np.nan
    ok = np.isfinite(wall)
    wall = np.interp(STATIONS, STATIONS[ok], wall[ok])
    return np.array([np.median(wall[np.abs(STATIONS - s) <= 2]) for s in STATIONS])


def kerb_line(steps, wall):
    line = np.full(len(STATIONS), np.nan)
    for i, s in enumerate(STATIONS):
        near = np.abs(STATIONS - s) <= 9
        k = steps[near]
        k = k[np.isfinite(k) & (np.abs(wall[near] - k - BAND_M) < 0.6)]
        if len(k) >= 4:
            support = np.array([(np.abs(k - x) < 0.15).sum() for x in k])
            line[i] = np.median(k[np.abs(k - k[support.argmax()]) < 0.15])
    for i, s in enumerate(STATIONS):
        if abs(line[i] - np.nanmedian(line[np.abs(STATIONS - s) <= 25])) > 0.2:
            line[i] = np.nan
    ok = np.isfinite(line)
    return np.interp(STATIONS, STATIONS[ok], line[ok])


def main():
    stored = np.load(FOLDER / "voxels.npz")
    voxels = {name: stored[name] for name in stored.files}
    out = {"s": STATIONS}
    for sign, side in ((1, "left"), (-1, "right")):
        low, body = plan(voxels, sign)
        steps, wall = kerb_steps(low), building_line(body)
        out.update({f"{side}_kerb": kerb_line(steps, wall), f"{side}_wall": wall, f"{side}_raw": steps})
        print(side, "kerb step seen at", f"{np.isfinite(steps).mean():.0%} of stations, kerb to building", round(float(np.median(wall - out[f'{side}_kerb'])), 2), "m")
    np.savez(FOLDER / "lines.npz", **out)


if __name__ == "__main__":
    main()
