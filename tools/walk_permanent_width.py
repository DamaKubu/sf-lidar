"""Permanent clear width, stage 3: per half metre, what stands on the sidewalk for good and how wide the longest free run is.
Thresholds were fixed before any percentage was looked at. -> walk_check/width.csv, walk_check/summary.json"""
import json

import numpy as np
import pandas as pd

from walk_permanent import FOLDER

CELL = 0.05
SLICE = 0.5
HITS = 3
OPEN_M = 0.7              # air at or below this height was looked through: nothing tall enough to matter stands there
OBSERVED = 0.7
BASE = {"low": 0.15, "share": 0.2, "kerb": 0.0}
VARIANTS = {"low 0.10": {"low": 0.10}, "low 0.20": {"low": 0.20}, "share 0.1": {"share": 0.1}, "share 0.4": {"share": 0.4},
            "kerb 0.10 in": {"kerb": 0.1}, "kerb 0.10 out": {"kerb": -0.1}}
OUTSIDE = {"left": [(0, 1), (30, 54), (125, 129), (177, 196), (208, 217), (306, 308)],   # street corners, alley mouths, ends of the scan
           "right": [(0, 1), (30, 54), (114, 120), (178, 196), (220, 229), (306, 308)]}


def plane(s, d, up, seed=0):
    """Pavement as a tilted plane; the lowest one that most points agree with, so table tops do not win."""
    rng = np.random.default_rng(seed)
    best, fit = -1, None
    for _ in range(200):
        pick = rng.choice(len(s), 3, replace=False)
        a = np.c_[s[pick], d[pick], np.ones(3)]
        if abs(np.linalg.det(a)) < 0.02:
            continue
        c = np.linalg.solve(a, up[pick])
        if abs(c[0]) > 0.12 or not -0.05 < c[1] < 0.12:
            continue
        rest = up - c[0] * s - c[1] * d - c[2]
        score = (np.abs(rest) < 0.03).sum() - 2 * (rest < -0.06).sum()
        if score > best:
            best, fit = score, c
    if fit is None:
        return None
    for _ in range(3):
        near = np.abs(up - fit[0] * s - fit[1] * d - fit[2]) < 0.04
        fit = np.linalg.lstsq(np.c_[s[near], d[near], np.ones(near.sum())], up[near], rcond=None)[0]
    return fit


def poles(s, d, rest, count, inner):
    """Thin sign poles sway out of their voxel and look 'seen through'. A walker never fills every 10 cm from 0.3 to 2.4 m; a pole does."""
    found = np.zeros(count, bool)
    for spot in np.unique((s / 0.12).astype(int)):
        near = np.abs(s / 0.12 - 0.5 - spot) < 1.0
        bins, level = ((d[near] - inner) / CELL).astype(int), ((rest[near] - 0.3) / 0.1).astype(int)
        good = (rest[near] > 0.3) & (level < 21) & (d[near] >= inner) & (bins < count)
        filled = np.zeros((count + 2, 21), bool)
        filled[bins[good] + 1, level[good]] = True
        wide = filled[:-2] | filled[1:-1] | filled[2:]
        found |= wide.mean(axis=1) > 0.9
    return found


def longest(free):
    edge = np.flatnonzero(np.diff(np.r_[0, free.astype(int), 0]))
    runs = edge.reshape(-1, 2)
    if len(runs) == 0:
        return 0, 0
    return tuple(runs[np.argmax(runs[:, 1] - runs[:, 0])])


def measure(voxels, air, lines, low, share, kerb):
    rows = []
    permanent = (voxels["hits"] >= HITS) & (voxels["through"] < share * (voxels["hits"] + voxels["through"]))
    for name, sign in (("left", 1), ("right", -1)):
        every = np.flatnonzero((np.sign(voxels["d"]) == sign) & (voxels["hits"] >= 2))
        every = every[np.argsort(voxels["s"][every])]
        s_all, d_all, up_all = (np.abs(voxels[k][every]).astype(float) if k == "d" else voxels[k][every].astype(float) for k in ("s", "d", "up"))
        own = np.flatnonzero((np.sign(voxels["d"]) == sign) & permanent)
        own = own[np.argsort(voxels["s"][own])]
        s, d, up = voxels["s"][own].astype(float), np.abs(voxels["d"][own]).astype(float), voxels["up"][own].astype(float)
        for k, at in enumerate(lines["s"]):
            if any(a <= at <= b for a, b in OUTSIDE[name]):
                continue
            inner, outer = lines[name + "_kerb"][k] + kerb, lines[name + "_wall"][k] - 0.05
            a, b = np.searchsorted(s, [at - 1.5, at + 1.5])
            floor = (d[a:b] > inner + 0.1) & (d[a:b] < outer - 0.1) & (up[a:b] < 0.6) & (up[a:b] > -0.4)
            row = {"side": name, "s": at, "kerb": inner, "wall": outer, "band": outer - inner}
            fit = plane(s[a:b][floor] - at, d[a:b][floor], up[a:b][floor]) if floor.sum() > 200 else None
            if fit is None:
                rows.append(row | {"observed": 0.0})
                continue
            here = slice(*np.searchsorted(s, [at - SLICE / 2, at + SLICE / 2]))
            rest = up[here] - fit[0] * (s[here] - at) - fit[1] * d[here] - fit[2]
            count = int(round((outer - inner) / CELL))
            bins = ((d[here] - inner) / CELL).astype(int)
            inside = (d[here] >= inner) & (bins < count)
            tall = inside & (rest > low) & (rest < 2.0)
            blocked = np.bincount(bins[tall], minlength=count)[:count] >= 3
            part = slice(*np.searchsorted(s_all, [at - SLICE / 2, at + SLICE / 2]))
            blocked |= poles(s_all[part] - at + 1, d_all[part], up_all[part] - fit[0] * (s_all[part] - at) - fit[1] * d_all[part] - fit[2], count, inner)
            seen = np.bincount(bins[inside & (np.abs(rest) < 0.08)], minlength=count)[:count] >= 1
            across = inner + (np.arange(count) + 0.5) * CELL
            level = fit[1] * across + fit[2]
            j = np.abs(air["s"] - at) < SLICE / 2 + 0.01
            through = air["through"][j][:, 0 if sign > 0 else 1].sum(axis=0)
            column = np.clip(np.round((across - air["d"][0]) / 0.1).astype(int), 0, len(air["d"]) - 1)
            height = air["up"][None] - level[:, None]
            looked = ((through[column] > 0) & (height > 0.05) & (height <= OPEN_M)).any(axis=1)
            known = seen | looked | blocked
            i0, i1 = longest(~blocked)
            j0, j1 = longest(~blocked & known)
            rows.append(row | {"observed": known.mean(), "clear": (i1 - i0) * CELL, "from": inner + i0 * CELL, "to": inner + i1 * CELL,
                               "clear_seen": (j1 - j0) * CELL, "run_seen": known[i0:i1].mean() if i1 > i0 else 1.0, "slope": fit[1], "level0": fit[2],
                               "low_free": (~blocked).mean()})
    return pd.DataFrame(rows)


def shares(table):
    good = table[table["observed"] >= OBSERVED]
    out = {"slices": len(table), "measured": len(good), "coverage": round(len(good) / len(table), 3), "median": round(float(good["clear"].median()), 2)}
    for limit in (0.915, 1.2, 1.8):
        out[f"under {limit}"] = round(float((good["clear"] < limit - 1e-6).mean() * 100), 1)
        out[f"under {limit}, unseen counted as blocked"] = round(float((good["clear_seen"] < limit - 1e-6).mean() * 100), 1)
    return out


def main():
    file = np.load(FOLDER / "voxels.npz")
    voxels = {k: file[k] for k in ("s", "d", "up", "hits", "through")}
    air, lines = dict(np.load(FOLDER / "air.npz")), dict(np.load(FOLDER / "lines.npz"))
    summary = {}
    for name, change in {"base": {}, **VARIANTS}.items():
        table = measure(voxels, air, lines, **(BASE | change))
        if name == "base":
            table.to_csv(FOLDER / "width.csv", index=False)
            summary["left"], summary["right"] = shares(table[table["side"] == "left"]), shares(table[table["side"] == "right"])
        summary[name] = shares(table)
        print(name, summary[name], flush=True)
    (FOLDER / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
