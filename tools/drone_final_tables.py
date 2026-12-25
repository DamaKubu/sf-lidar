import numpy as np
import pandas as pd
from settings import DATA_DIR

WORK = f"{DATA_DIR}/out/drone_traffic/"
FINAL = WORK
MOVING_KMH = 8.0
SAME_OBJECT_M = 5.0
OVERLAP_SHARE = 0.5
NEAR_RANGE_M = 80.0
MAX_RANGE_M = 160.0
MIN_DETECTIONS = 8
MAX_HEIGHT_M = 3.2
BUS_LENGTH_M = 7.0
BOOT = 4000
WIDTH_2014 = {"BAKER ST": 11.8, "BROADWAY": 13.6, "BRODERICK ST": 11.8, "CLAY ST": 11.8, "DIVISADERO ST": 13.6, "FILBERT ST": 11.8, "FILLMORE ST": 11.8, "GREEN ST": 11.8, "GREENWICH ST": 11.8, "JACKSON ST": 16.4, "LYON ST": 11.8, "PACIFIC AVE": 11.8, "PIERCE ST": 11.8, "SCOTT ST": 13.6, "STEINER ST": 11.8, "UNION ST": 11.8, "VALLEJO ST": 11.8, "WASHINGTON ST": 11.8}
ARTERIAL = {"DIVISADERO ST"}


def main():
    tracks = pd.read_csv(WORK + "tracks_streets.csv")
    points = pd.read_csv(WORK + "track_points.csv")
    view = pd.read_csv(WORK + "street_summary.csv").set_index("street")["view_km_minutes"]
    kept = tracks[(tracks.on_street == 1) & tracks.merged_into.isna()].copy()
    quality = (kept.range_m <= MAX_RANGE_M) & (kept.detections >= MIN_DETECTIONS) & ((kept.height_m <= MAX_HEIGHT_M) | (kept.length_m >= BUS_LENGTH_M))
    print("dropped by quality filter", int((~quality).sum()), "of", len(kept))
    kept = kept[quality]
    kept = drop_duplicates(kept, points)
    kept["mover"] = np.where(kept.speed_kmh >= MOVING_KMH, "moving", "slow")
    kept["possible_cyclist"] = (kept.length_m < 2.6) & (kept.range_m < NEAR_RANGE_M) & kept.speed_kmh.between(MOVING_KMH, 25)
    kept["width_2014_m"] = kept.street.map(WIDTH_2014)
    kept.to_csv(FINAL + "drone_tracks_final.csv", index=False)
    moving = kept[kept.mover == "moving"]
    rng = np.random.default_rng(1)
    rows = []
    for street, group in moving.groupby("street"):
        rows.append(describe(street, group.speed_kmh.to_numpy(), rng, view.get(street, np.nan), (kept.street == street).sum() - len(group)))
    table = pd.DataFrame(rows).sort_values("n", ascending=False)
    table.to_csv(FINAL + "drone_street_speeds.csv", index=False)
    print(table.to_string(index=False))
    wide = moving[moving.width_2014_m >= 13.0].speed_kmh.to_numpy()
    standard = moving[moving.width_2014_m < 13.0].speed_kmh.to_numpy()
    groups = [describe("wider (13.6-16.4 m: Divisadero, Broadway, Jackson, Scott)", wide, rng, np.nan, 0), describe("standard (11.8 m)", standard, rng, np.nan, 0), describe("all streets", moving.speed_kmh.to_numpy(), rng, np.nan, 0)]
    no_divisadero = moving[(moving.width_2014_m >= 13.0) & ~moving.street.isin(ARTERIAL)].speed_kmh.to_numpy()
    groups.append(describe("wider without Divisadero", no_divisadero, rng, np.nan, 0))
    difference = bootstrap_difference(wide, standard, rng)
    group_table = pd.DataFrame(groups)
    group_table["median_difference_wide_minus_standard"] = [difference, "", "", ""]
    group_table.to_csv(FINAL + "drone_width_groups.csv", index=False)
    print(group_table.to_string(index=False))
    print("possible cyclists", int(kept.possible_cyclist.sum()), "slow movers", int((kept.mover == "slow").sum()))
    print("moving by period", moving.assign(hover=moving.t_start < 30).groupby("hover").size().to_dict())


def drop_duplicates(kept, points):
    kept = kept.sort_values("detections", ascending=False)
    keep = []
    for _, row in kept.iterrows():
        mine = points[points.track == row.track]
        duplicate = False
        for other in keep:
            if other.street != row.street:
                continue
            theirs = points[points.track == other.track]
            common = np.intersect1d(mine.frame, theirs.frame)
            if len(common) < OVERLAP_SHARE * min(len(mine), len(theirs)):
                continue
            a = mine.set_index("frame").loc[common, ["x", "y"]].groupby(level=0).mean()
            b = theirs.set_index("frame").loc[common, ["x", "y"]].groupby(level=0).mean()
            if np.median(np.hypot(a.x - b.x, a.y - b.y)) < SAME_OBJECT_M:
                duplicate = True
                break
        if not duplicate:
            keep.append(row)
    print("duplicates removed", len(kept) - len(keep))
    return pd.DataFrame(keep)


def describe(name, speeds, rng, view_km_minutes, slow):
    row = {"street": name, "n": len(speeds), "slow_tracks": slow, "width_2014_m": WIDTH_2014.get(name, ""), "view_km_min": view_km_minutes, "moving_per_km_min": round(len(speeds) / view_km_minutes, 1) if view_km_minutes and np.isfinite(view_km_minutes) else ""}
    row["median_kmh"] = round(float(np.median(speeds)), 1) if len(speeds) else ""
    row["p85_kmh"] = round(float(np.percentile(speeds, 85)), 1) if len(speeds) else ""
    row["median_ci"] = ""
    row["p85_ci"] = ""
    if len(speeds) >= 4:
        boot = rng.choice(speeds, size=(BOOT, len(speeds)), replace=True)
        row["median_ci"] = f"{np.percentile(np.median(boot, axis=1), 2.5):.1f}-{np.percentile(np.median(boot, axis=1), 97.5):.1f}"
        p85 = np.percentile(boot, 85, axis=1)
        row["p85_ci"] = f"{np.percentile(p85, 2.5):.1f}-{np.percentile(p85, 97.5):.1f}"
    return row


def bootstrap_difference(a, b, rng):
    boot_a = np.median(rng.choice(a, size=(BOOT, len(a))), axis=1)
    boot_b = np.median(rng.choice(b, size=(BOOT, len(b))), axis=1)
    difference = boot_a - boot_b
    return f"{np.median(a) - np.median(b):.1f} [{np.percentile(difference, 2.5):.1f} to {np.percentile(difference, 97.5):.1f}]"


if __name__ == "__main__":
    main()
