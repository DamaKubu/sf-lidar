import sys
import numpy as np
import pandas as pd
from pathlib import Path
from settings import DATA_DIR

ROOT = DATA_DIR / "out" / "streets" / "rideability"
NAMES = ["chinatown", "brake_lights", "embarcadero", "traffic_cops"]
LABELS = {"chinatown": "Jackson St (Chinatown)", "brake_lights": "Gough St", "embarcadero": "The Embarcadero", "traffic_cops": "Traffic-cop intersection"}
CHUNK_M = 50.0
BOOT = 2000


def ci(values, stat):
    values = np.asarray(values, dtype=float)
    if len(values) < 3:
        return ""
    rng = np.random.default_rng(0)
    draws = [stat(values[rng.integers(0, len(values), len(values))]) for _ in range(BOOT)]
    return f"{np.percentile(draws, 2.5):.1f}-{np.percentile(draws, 97.5):.1f}"


def p85(values):
    return np.percentile(values, 85)


def speed_rows(name, objects):
    vehicles = objects[objects["kind"].isin(["car", "large"]) & (objects["duration_s"] >= 1.0) & (objects["path_m"] >= 3.0)]
    vehicles = vehicles.sort_values("duration_s", ascending=False).drop_duplicates("object_id")
    subsets = {
        "all tracked vehicles": vehicles,
        "along this street": vehicles[np.abs(vehicles["same_way_as_ego"]) > 0.7],
        "along, excluding moving-with-ego": vehicles[(np.abs(vehicles["same_way_as_ego"]) > 0.7) & ~vehicles["lead_vehicle_suspect"]],
        "crossing (cross street)": vehicles[np.abs(vehicles["same_way_as_ego"]) <= 0.7],
    }
    rows = []
    for label, group in subsets.items():
        speeds = group["speed_median_kmh"].to_numpy()
        row = {"recording": name, "street": LABELS[name], "subset": label, "n": len(speeds)}
        if len(speeds):
            row.update({"median_kmh": round(float(np.median(speeds)), 1), "median_ci95": ci(speeds, np.median),
                "p85_kmh": round(float(np.percentile(speeds, 85)), 1), "p85_ci95": ci(speeds, p85), "max_kmh": round(float(speeds.max()), 1)})
        rows.append(row)
    ego = pd.read_csv(ROOT / name / "ego_speed.csv")
    moving = ego.loc[ego["speed_kmh"] > 2, "speed_kmh"].to_numpy()
    step = float(np.median(np.diff(ego["t"])))
    seconds = ego["t"].to_numpy()
    per_second = pd.Series(ego["speed_kmh"].to_numpy()).groupby((seconds // 1).astype(int)).mean().to_numpy()
    moving_seconds = per_second[per_second > 2]
    rows.append({"recording": name, "street": LABELS[name], "subset": "ego (recording car), 1-s means while moving", "n": int(len(moving_seconds)),
        "median_kmh": round(float(np.median(moving_seconds)), 1) if len(moving_seconds) else None,
        "median_ci95": "", "p85_kmh": round(float(np.percentile(moving_seconds, 85)), 1) if len(moving_seconds) else None, "p85_ci95": "",
        "max_kmh": round(float(moving.max()), 1) if len(moving) else None})
    return rows


def series(name):
    stations_path = ROOT / name / "room_to_pass.csv"
    if not stations_path.exists():
        return []
    stations = pd.read_csv(stations_path)
    walk = pd.read_csv(ROOT / name / "sidewalk_width.csv")
    ego = pd.read_csv(ROOT / name / "ego_speed.csv")
    length = stations["s"].max()
    ego_s = ego["travelled_m"].to_numpy() * (length / max(ego["travelled_m"].max(), 1e-6))
    rows = []
    for low in np.arange(0, length, CHUNK_M):
        high = low + CHUNK_M
        part = stations[(stations["s"] >= low) & (stations["s"] < high) & ~stations["in_intersection"]]
        side = walk[(walk["s"] >= low) & (walk["s"] < high)]
        if len(part) < 10:
            continue
        row = {"recording": name, "street": LABELS[name], "s_from_m": low, "s_to_m": min(high, length), "midblock_m": len(part) * 0.5,
            "curb_to_curb_median_m": round(float(part["curb_to_curb_m"].median()), 2),
            "clear_between_parked_median_m": round(float(part["clear_width_m"].median()), 2),
            "pass_outside_door_zone_pct": round(100 * float((part["category"] == 0).mean()), 1),
            "pass_only_in_door_zone_pct": round(100 * float((part["category"] == 1).mean()), 1),
            "no_legal_pass_pct": round(100 * float((part["category"] == 2).mean()), 1)}
        for name_side in ("left", "right"):
            width = side[name_side + "_clear_m"].dropna()
            row[name_side + "_sidewalk_measured_m"] = len(width) * 0.5
            row[name_side + "_sidewalk_clear_median_m"] = round(float(width.median()), 2) if len(width) else None
            row[name_side + "_sidewalk_clear_min_m"] = round(float(width.min()), 2) if len(width) else None
            row[name_side + "_pct_below_1_8"] = round(100 * float((width < 1.8).mean()), 1) if len(width) else None
        inside = (ego_s >= low) & (ego_s < high)
        row["ego_median_kmh_here"] = round(float(ego.loc[inside, "speed_kmh"].median()), 1) if inside.any() else None
        row["ego_seconds_here"] = round(float(inside.sum() * np.median(np.diff(ego["t"]))), 1)
        rows.append(row)
    return rows


speed = []
chunks = []
for name in NAMES:
    objects = pd.read_csv(ROOT / name / "objects.csv")
    speed.extend(speed_rows(name, objects))
    chunks.extend(series(name))
pd.DataFrame(speed).to_csv(ROOT / "vehicle_speeds.csv", index=False)
pd.DataFrame(chunks).to_csv(ROOT / "series_50m.csv", index=False)
print(pd.DataFrame(speed).to_string())
print(pd.DataFrame(chunks).to_string())
