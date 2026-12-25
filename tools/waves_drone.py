import sys
import numpy as np
import pandas as pd

HOVER_END_S = 31.0
APPROACHES = {
    "westbound Divisadero-labelled": {"axis": "x", "sign": -1, "line": 18.0, "band": ("y", 7.0, 12.5)},
    "eastbound Divisadero-labelled": {"axis": "x", "sign": 1, "line": -5.0, "band": ("y", 1.5, 6.0)},
    "northbound Broadway-labelled": {"axis": "y", "sign": 1, "line": -2.0, "band": ("x", 11.0, 16.0)},
    "southbound Broadway-labelled": {"axis": "y", "sign": -1, "line": -4.0, "band": ("x", 5.0, 11.5)},
}
SAME_VEHICLE = {32: 70, 40: 66, 14: 66, 25: 44}


def main():
    points = pd.read_csv(sys.argv[1])
    tracks = pd.read_csv(sys.argv[2])
    out = sys.argv[3]
    keep = tracks[(tracks.t_start < HOVER_END_S) & tracks.kind.isin(["car", "bus_truck", "cyclist?"]) & (tracks.length_m > 2.4)]
    points = points[points.track.isin(keep.track) | points.track.isin(list(SAME_VEHICLE))]
    points = points.assign(vehicle=points.track.replace(SAME_VEHICLE))
    rows = []
    for vehicle, group in points.groupby("vehicle"):
        group = group.sort_values("t")
        t = group.t.values
        xy = group[["x", "y"]].values
        speed = window_speed(t, xy)
        for name, spec in APPROACHES.items():
            index = 0 if spec["axis"] == "x" else 1
            other = 0 if spec["band"][0] == "x" else 1
            pos = xy[:, index] * spec["sign"]
            line = spec["line"] * spec["sign"]
            cross = np.flatnonzero((pos[:-1] < line) & (pos[1:] >= line))
            if len(cross) == 0:
                continue
            k = cross[0]
            if not (spec["band"][1] <= xy[k, other] <= spec["band"][2]):
                continue
            before = (pos > line - 15.0) & (t <= t[k])
            min_speed = float(np.min(speed[before])) if before.any() else np.nan
            stopped = before & (speed < 3.0)
            rows.append({
                "vehicle": vehicle, "approach": name, "cross_t": round(float(t[k]), 2), "first_seen_t": round(float(t[0]), 2),
                "first_pos_m": round(float(xy[0, index]), 1), "min_speed_kmh_15m_before": round(min_speed, 1),
                "seen_stopped_s": round(float(stopped.sum() * np.median(np.diff(t))), 1),
                "speed_kmh_15m_after": round(float(np.interp(line + 15.0, pos, speed)), 1) if pos.max() > line + 15.0 else np.nan,
            })
    table = pd.DataFrame(rows).sort_values("cross_t")
    table["gap_to_previous_any_s"] = table.cross_t.diff().round(2)
    table["gap_same_approach_s"] = table.groupby("approach").cross_t.diff().round(2)
    table.to_csv(out, index=False)
    print(table.to_string())


def window_speed(t, xy):
    speed = np.zeros(len(t))
    for i in range(len(t)):
        low = np.searchsorted(t, t[i] - 0.5)
        high = min(np.searchsorted(t, t[i] + 0.5), len(t) - 1)
        if high > low:
            speed[i] = np.linalg.norm(xy[high] - xy[low]) / (t[high] - t[low]) * 3.6
    return speed


if __name__ == "__main__":
    main()
