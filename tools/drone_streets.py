import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from settings import DATA_DIR

OUT = DATA_DIR / "out" / "drone_traffic"
REF = OUT / "ref"
LAT0 = 37.76
LON0 = -122.44
EARTH_M = 6371000.0
SAMPLE_M = 2.0
ON_STREET_M = 7.0
MIN_ALIGNMENT = 0.9
MERGE_GAP_S = 3.0
MERGE_DISTANCE_M = 8.0
VIEW_RADIUS_M = 150.0
BOOT = 2000
MPS_TO_KMH = 3.6
VEHICLE_KINDS = ("car", "bus_truck")
SMALL_KINDS = ("cyclist?", "pedestrian?")


def main():
    georef = json.loads((OUT / "georef_v2.json").read_text())
    rotation = np.array(georef["R"])
    translation = np.array(georef["t"])
    samples, names, cnns, directions = street_samples()
    local = (samples - translation) @ rotation
    tree = cKDTree(local)
    tracks = read_csv(OUT / "tracks.csv")
    points = np.genfromtxt(OUT / "track_points.csv", delimiter=",", names=True)
    assigned = []
    for track in tracks:
        members = points["track"] == float(track["track"])
        xy = np.stack([points["x"][members], points["y"][members]], axis=1)
        distance, index = tree.query(xy)
        street_names = names[index]
        values, counts = np.unique(street_names, return_counts=True)
        street = values[np.argmax(counts)]
        on = street_names == street
        direction = directions[index[on]] @ rotation
        motion = xy[-1] - xy[0]
        motion = motion / max(np.linalg.norm(motion), 1e-6)
        alignment = float(np.median(np.abs(direction @ motion)))
        track["street"] = street
        track["cnn"] = str(cnns[index[on]][0])
        track["street_share"] = round(float(on.mean()), 2)
        track["offset_m"] = round(float(np.median(distance)), 1)
        track["alignment"] = round(alignment, 2)
        track["on_street"] = int(float(np.median(distance)) < ON_STREET_M and alignment > MIN_ALIGNMENT and on.mean() > 0.6)
        assigned.append(track)
    merged = merge_fragments(assigned)
    write_csv(OUT / "tracks_streets.csv", merged)
    view = view_seconds(local, names)
    widths = street_widths()
    summary = summarise(merged, view, widths)
    write_csv(OUT / "street_summary.csv", summary)
    for row in summary:
        print(row)


def street_samples():
    data = json.loads((REF / "sf_streets_centrelines.geojson").read_text())
    samples = []
    names = []
    cnns = []
    directions = []
    for feature in data["features"]:
        geometry = feature["geometry"]
        if geometry is None or geometry["type"] != "LineString":
            continue
        line = to_metres(np.array(geometry["coordinates"]))
        for a, b in zip(line[:-1], line[1:]):
            length = np.linalg.norm(b - a)
            if length < 0.1:
                continue
            steps = int(np.ceil(length / SAMPLE_M)) + 1
            chunk = a + (b - a) * np.linspace(0, 1, steps)[:, None]
            samples.append(chunk)
            names.extend([feature["properties"]["streetname"]] * steps)
            cnns.extend([feature["properties"]["cnn"]] * steps)
            directions.append(np.repeat(((b - a) / length)[None, :], steps, axis=0))
    return np.concatenate(samples), np.array(names), np.array(cnns), np.concatenate(directions)


def merge_fragments(tracks):
    tracks = sorted(tracks, key=lambda item: float(item["t_start"]))
    for track in tracks:
        track["fragments"] = 1
        track["merged_into"] = ""
    for later in tracks:
        if not later["on_street"]:
            continue
        for earlier in tracks:
            if earlier is later or earlier["merged_into"] or not earlier["on_street"] or earlier["street"] != later["street"]:
                continue
            gap = float(later["t_start"]) - float(earlier["t_end"])
            if gap < -0.5 or gap > MERGE_GAP_S:
                continue
            velocity = heading_vector(earlier) * float(earlier["speed_kmh"]) / MPS_TO_KMH
            predicted = np.array([float(earlier["x_end"]), float(earlier["y_end"])]) + velocity * max(gap, 0.0)
            start = np.array([float(later["x_start"]), float(later["y_start"])])
            same_direction = heading_vector(earlier) @ heading_vector(later) > 0.7
            if np.linalg.norm(predicted - start) < MERGE_DISTANCE_M and same_direction:
                later["merged_into"] = ""
                earlier["merged_into"] = later["track"]
                later["fragments"] = earlier["fragments"] + 1
                later["t_start"] = earlier["t_start"]
                later["x_start"] = earlier["x_start"]
                later["y_start"] = earlier["y_start"]
                later["speed_kmh"] = round((float(later["speed_kmh"]) * float(later["detections"]) + float(earlier["speed_kmh"]) * float(earlier["detections"])) / (float(later["detections"]) + float(earlier["detections"])), 1)
                later["detections"] = int(later["detections"]) + int(earlier["detections"])
                if earlier["kind"] in VEHICLE_KINDS:
                    later["kind"] = earlier["kind"] if later["kind"] not in VEHICLE_KINDS else later["kind"]
                break
    return tracks


def heading_vector(track):
    angle = np.radians(float(track["heading_deg"]))
    return np.array([np.cos(angle), np.sin(angle)])


def view_seconds(local, names):
    poses = np.load(OUT / "poses.npy")
    extent = json.loads((OUT / "map_extent.json").read_text())["extent"]
    inside = (local[:, 0] > extent[0]) & (local[:, 0] < extent[1]) & (local[:, 1] > extent[2]) & (local[:, 1] < extent[3])
    tree = cKDTree(local[inside])
    seconds = np.zeros(inside.sum())
    step = float(np.median(np.diff(poses[:, 1])))
    for pose in poses:
        near = tree.query_ball_point(pose[2:4], VIEW_RADIUS_M)
        seconds[near] += step
    result = {}
    inside_names = names[inside]
    for name in np.unique(inside_names):
        mask = inside_names == name
        result[name] = {"length_in_view_m": float((seconds[mask] > 0).sum() * SAMPLE_M), "street_m_seconds": float(seconds[mask].sum() * SAMPLE_M)}
    return result


def street_widths():
    widths = {}
    with open(REF / "work_segments.csv") as handle:
        for row in csv.DictReader(handle):
            if row["kerb_w_m"]:
                widths.setdefault(row["streetname"], []).append(float(row["kerb_w_m"]))
    return {name: float(np.median(values)) for name, values in widths.items()}


def summarise(tracks, view, widths):
    rows = []
    kept = [track for track in tracks if track["on_street"] and not track["merged_into"]]
    streets = sorted(set(track["street"] for track in kept))
    rng = np.random.default_rng(0)
    for street in streets:
        vehicles = [track for track in kept if track["street"] == street and track["kind"] in VEHICLE_KINDS]
        small = [track for track in kept if track["street"] == street and track["kind"] in SMALL_KINDS]
        speeds = np.array([float(track["speed_kmh"]) for track in vehicles])
        exposure = view.get(street, {"length_in_view_m": 0.0, "street_m_seconds": 0.0})
        row = {
            "street": street,
            "kerb_width_2014_m": round(widths.get(street, float("nan")), 1),
            "length_in_view_m": round(exposure["length_in_view_m"]),
            "view_km_minutes": round(exposure["street_m_seconds"] / 1000 / 60, 2),
            "vehicles": len(vehicles),
            "small_movers": len(small),
            "vehicles_per_km_minute": round(len(vehicles) / max(exposure["street_m_seconds"] / 1000 / 60, 1e-6), 2),
            "speed_median_kmh": "",
            "speed_median_ci": "",
            "speed_p85_kmh": "",
            "speed_p85_ci": "",
        }
        if len(speeds) >= 3:
            boot = rng.choice(speeds, size=(BOOT, len(speeds)), replace=True)
            medians = np.median(boot, axis=1)
            p85 = np.percentile(boot, 85, axis=1)
            row["speed_median_kmh"] = round(float(np.median(speeds)), 1)
            row["speed_median_ci"] = f"{np.percentile(medians, 2.5):.1f}-{np.percentile(medians, 97.5):.1f}"
            row["speed_p85_kmh"] = round(float(np.percentile(speeds, 85)), 1)
            row["speed_p85_ci"] = f"{np.percentile(p85, 2.5):.1f}-{np.percentile(p85, 97.5):.1f}"
        elif len(speeds):
            row["speed_median_kmh"] = round(float(np.median(speeds)), 1)
        rows.append(row)
    return rows


def to_metres(lonlat):
    x = np.radians(lonlat[:, 0] - LON0) * EARTH_M * np.cos(np.radians(LAT0))
    y = np.radians(lonlat[:, 1] - LAT0) * EARTH_M
    return np.stack([x, y], axis=1)


def read_csv(path):
    with open(path) as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
