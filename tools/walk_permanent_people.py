"""Permanent clear width, stage 4: the narrow runs of stage 3 were looked at one by one (picture, cross-section, colour image).
Where a person or an awning edge made the narrowing, that patch is taken out here by hand and the width measured again.
-> walk_check/width_checked.csv. Patches: side, from s, to s, from and to metres in from the kerb."""
import numpy as np

import walk_permanent_width as stage3
from walk_permanent import FOLDER

PEOPLE = [("left", 24.7, 29.8, 0.0, 1.5), ("left", 61.2, 64.2, 1.0, 2.05), ("left", 75.2, 78.7, 0.8, 1.95), ("left", 88.7, 89.6, 0.4, 1.05),
          ("left", 94.7, 95.2, 0.2, 0.6), ("left", 104.2, 105.7, 0.8, 1.25), ("left", 106.7, 107.2, 1.3, 1.95), ("left", 130.7, 133.2, 0.95, 2.8),
          ("left", 136.2, 136.7, 0.0, 0.8), ("left", 136.2, 136.7, 2.3, 2.75), ("left", 157.2, 161.2, 0.0, 1.65), ("left", 162.7, 163.7, 0.0, 1.85),
          ("left", 167.7, 168.2, 1.3, 1.75), ("left", 204.2, 204.7, 1.0, 1.45), ("right", 20.2, 20.7, 1.5, 2.25), ("right", 25.7, 28.2, 0.0, 2.1),
          ("right", 29.2, 29.7, 1.5, 1.95), ("right", 57.2, 57.7, 1.6, 2.4), ("right", 77.7, 81.7, 0.8, 1.95), ("right", 82.7, 83.7, 1.4, 2.1),
          ("right", 92.2, 94.2, 1.5, 2.0), ("right", 96.7, 97.7, 1.4, 2.15), ("right", 98.7, 99.2, 1.0, 1.4), ("right", 105.7, 107.3, 0.85, 2.05),
          ("right", 107.3, 110.2, 1.4, 2.25), ("right", 127.7, 128.2, 1.2, 2.25), ("right", 158.7, 159.7, 1.6, 2.25), ("right", 237.2, 239.2, 1.3, 2.95),
          ("right", 241.2, 242.2, 0.0, 1.1), ("right", 241.2, 242.2, 1.95, 2.95), ("right", 265.7, 266.7, 1.4, 1.95), ("right", 267.7, 268.2, 0.3, 1.0),
          ("right", 282.2, 283.2, 0.8, 1.95), ("right", 282.2, 283.2, 2.6, 2.95),
          # second look, after the first patches uncovered the next trace behind them
          ("left", 90.7, 91.2, 0.0, 1.35), ("left", 78.2, 78.7, 0.0, 0.8), ("left", 93.2, 93.7, 1.0, 1.5), ("left", 94.2, 94.7, 1.4, 1.75),
          ("left", 104.2, 104.7, 1.25, 1.9), ("left", 106.7, 107.2, 1.1, 1.95), ("left", 27.2, 29.8, 0.0, 1.95), ("right", 79.2, 79.7, 0.0, 0.95),
          ("right", 93.7, 94.2, 1.5, 2.05), ("right", 127.7, 128.2, 0.9, 2.3), ("right", 237.2, 239.2, 1.0, 2.95)]


def main():
    file = np.load(FOLDER / "voxels.npz")
    voxels = {k: file[k] for k in ("s", "d", "up", "hits", "through")}
    air, lines = dict(np.load(FOLDER / "air.npz")), dict(np.load(FOLDER / "lines.npz"))
    drop = np.zeros(len(voxels["s"]), bool)
    for side, a, b, near, far in PEOPLE:
        own = np.flatnonzero((voxels["s"] > a) & (voxels["s"] < b) & (np.sign(voxels["d"]) == (1 if side == "left" else -1)) & (voxels["up"] > 0.25))
        inward = np.abs(voxels["d"][own]) - np.interp(voxels["s"][own], lines["s"], lines[side + "_kerb"])
        drop[own[(inward > near) & (inward < far)]] = True
    for name, change in {"base": {}, "low 0.10": {"low": 0.10}, "low 0.20": {"low": 0.20}, "share 0.1": {"share": 0.1}, "share 0.4": {"share": 0.4},
                         "kerb 0.10 in": {"kerb": 0.1}, "kerb 0.10 out": {"kerb": -0.1}}.items():
        table = stage3.measure({k: v[~drop] for k, v in voxels.items()}, air, lines, **(stage3.BASE | change))
        if name == "base":
            table.to_csv(FOLDER / "width_checked.csv", index=False)
        print(name, stage3.shares(table), flush=True)
        good = table[(table["observed"] >= stage3.OBSERVED) & (table["clear"] < 1.8 - 1e-6)]
        if name == "base":
            for side in ("left", "right"):
                print(side, stage3.shares(table[table["side"] == side]))
            for _, r in good.iterrows():
                print(r["side"], r["s"], f"{r['clear']:.2f} from {r['from'] - r['kerb']:.2f} to {r['to'] - r['kerb']:.2f}")


if __name__ == "__main__":
    main()
