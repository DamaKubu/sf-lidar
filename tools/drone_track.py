import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from settings import DATA_DIR

OUT = DATA_DIR / "out" / "drone_traffic"
GATE_M = 3.0
GATE_PER_MPS = 0.25
MAX_MISSES = 2
MIN_TRACK_DETECTIONS = 6
MIN_PATH_M = 8.0
MAX_SPEED_MPS = 30.0
SPEED_WINDOW_S = 1.0
MIN_WINDOW_POINTS = 4
MAX_LENGTH_M = 16.0
MIN_HEIGHT_M = 0.9
MPS_TO_KMH = 3.6


def main():
    detections = np.genfromtxt(OUT / "detections.csv", delimiter=",", names=True)
    detections = detections[(detections["length"] < MAX_LENGTH_M) & (detections["hmax"] > MIN_HEIGHT_M)]
    print("detections kept", len(detections))
    tracks = build_tracks(detections)
    print("raw tracks", len(tracks))
    summaries = []
    point_rows = []
    for number, members in enumerate(tracks):
        rows = detections[members]
        summary = summarise(number, rows)
        if summary is None:
            continue
        summaries.append(summary)
        for row in rows:
            point_rows.append([number, int(row["frame"]), row["t"], row["x"], row["y"], row["length"], row["width"], row["hmax"], row["ncells"], row["range"]])
    write_csv(OUT / "tracks.csv", summaries)
    np.savetxt(OUT / "track_points.csv", np.array(point_rows), delimiter=",", header="track,frame,t,x,y,length,width,hmax,ncells,range", comments="", fmt="%.3f")
    kinds = {}
    for summary in summaries:
        kinds[summary["kind"]] = kinds.get(summary["kind"], 0) + 1
    print("tracks kept", len(summaries), kinds)


def build_tracks(detections):
    frames = detections["frame"].astype(int)
    active = []
    finished = []
    for frame in range(frames.min(), frames.max() + 1):
        current = np.flatnonzero(frames == frame)
        positions = np.stack([detections["x"][current], detections["y"][current]], axis=1) if len(current) else np.zeros((0, 2))
        times = detections["t"][current]
        matched = set()
        if active and len(current):
            cost = np.full((len(active), len(current)), 1e6)
            for row, track in enumerate(active):
                predicted = predict(track, detections, times)
                gate = GATE_M + GATE_PER_MPS * track_speed(track, detections)
                distance = np.linalg.norm(positions - predicted, axis=1)
                size_jump = np.abs(detections["length"][current] - detections["length"][track["members"][-1]])
                allowed = (distance < gate) & (size_jump < 4.0)
                cost[row, allowed] = distance[allowed]
            rows, cols = linear_sum_assignment(cost)
            for row, col in zip(rows, cols):
                if cost[row, col] < 1e5:
                    active[row]["members"].append(current[col])
                    active[row]["misses"] = 0
                    matched.add(row)
        still = []
        for row, track in enumerate(active):
            if row not in matched:
                track["misses"] += 1
            if track["misses"] > MAX_MISSES:
                finished.append(track["members"])
            else:
                still.append(track)
        used = set()
        for track in still:
            used.update(track["members"])
        active = still
        for index in current:
            if index not in used:
                active.append({"members": [index], "misses": 0})
    finished.extend(track["members"] for track in active)
    return [np.array(members) for members in finished if len(members) >= MIN_TRACK_DETECTIONS]


def predict(track, detections, times):
    last = track["members"][-1]
    position = np.array([detections["x"][last], detections["y"][last]])
    if len(track["members"]) < 2:
        return position[None, :]
    velocity = track_velocity(track, detections)
    return position[None, :] + velocity[None, :] * (times - detections["t"][last])[:, None]


def track_velocity(track, detections):
    members = track["members"][-5:]
    if len(members) < 2:
        return np.zeros(2)
    t = detections["t"][members]
    if t.max() - t.min() < 0.1:
        return np.zeros(2)
    vx = np.polyfit(t, detections["x"][members], 1)[0]
    vy = np.polyfit(t, detections["y"][members], 1)[0]
    return np.array([vx, vy])


def track_speed(track, detections):
    return float(np.linalg.norm(track_velocity(track, detections)))


def summarise(number, rows):
    t = rows["t"]
    xy = np.stack([rows["x"], rows["y"]], axis=1)
    path = float(np.linalg.norm(xy[-1] - xy[0]))
    if path < MIN_PATH_M:
        return None
    speeds = window_speeds(t, xy)
    if len(speeds) == 0:
        return None
    speed = float(np.median(speeds))
    if speed > MAX_SPEED_MPS:
        return None
    length = float(np.median(rows["length"]))
    width = float(np.median(rows["width"]))
    height = float(np.percentile(rows["hmax"], 75))
    direction = xy[-1] - xy[0]
    return {
        "track": number,
        "t_start": round(float(t.min()), 2),
        "t_end": round(float(t.max()), 2),
        "detections": len(rows),
        "x_start": round(float(xy[0, 0]), 1),
        "y_start": round(float(xy[0, 1]), 1),
        "x_end": round(float(xy[-1, 0]), 1),
        "y_end": round(float(xy[-1, 1]), 1),
        "path_m": round(path, 1),
        "heading_deg": round(float(np.degrees(np.arctan2(direction[1], direction[0]))), 1),
        "speed_kmh": round(speed * MPS_TO_KMH, 1),
        "speed_max_kmh": round(float(np.max(speeds)) * MPS_TO_KMH, 1),
        "length_m": round(length, 2),
        "width_m": round(width, 2),
        "height_m": round(height, 2),
        "range_m": round(float(np.median(rows["range"])), 1),
        "kind": kind(length, width, height, speed * MPS_TO_KMH),
    }


def window_speeds(t, xy):
    speeds = []
    for start in range(len(t)):
        inside = (t >= t[start]) & (t <= t[start] + SPEED_WINDOW_S)
        if inside.sum() < MIN_WINDOW_POINTS:
            continue
        span = t[inside].max() - t[inside].min()
        if span < 0.5 * SPEED_WINDOW_S:
            continue
        vx = np.polyfit(t[inside], xy[inside, 0], 1)[0]
        vy = np.polyfit(t[inside], xy[inside, 1], 1)[0]
        speeds.append(np.hypot(vx, vy))
    return np.array(speeds)


def kind(length, width, height, speed_kmh):
    if length >= 7.5:
        return "bus_truck"
    if length >= 3.0 and width >= 1.2:
        return "car"
    if length < 2.6 and speed_kmh < 8.0:
        return "pedestrian?"
    if length < 2.6:
        return "cyclist?"
    return "unclear"


def write_csv(path, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
