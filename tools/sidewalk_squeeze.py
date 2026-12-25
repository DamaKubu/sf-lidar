import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import pandas as pd
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from settings import DATA_DIR

ROOT = DATA_DIR
OUT_DIR = ROOT / "out"
OPENDATA = ROOT / "data" / "opendata"
CELL = 0.25
STEP = 0.5
MAX_OFFSET = 14.0
TRAJ_SPACING = 0.1
STRIP_ROWS = 4
GROUND_RANK = 2
ROAD_HALF = 2.0
CURB_MIN = 0.07
CURB_MAX = 0.35
CURB_RUN_CELLS = 3
SIDEWALK_TOLERANCE = 0.12
FACADE_GAP_CELLS = 4
MAX_SIDEWALK = 4.5
CURB_SMOOTH_M = 6.0
OBSTACLE_LOW = 0.1
OBSTACLE_HIGH = 2.0
OBSTACLE_MIN_POINTS = 3
PEDESTRIAN_CLEAR_M = 0.5
INTERSECTION_MIN_GAP_M = 5.0
CROSSWALK_PAD_M = 4.0
CURB_ANOMALY_M = 2.0
SMOOTH_WIDTH_M = 1.0
CROSSING_HEADING_DEG = 35.0
SPILL_MARGIN_M = 0.4
SEGMENT_M = 5.0
ADA_M = 0.915
BETTER_STREETS_M = 1.8
EARTH_M_PER_DEG = 111320.0
SEARCH_311_M = 40.0
OSM_CROSSING_GAP_M = 40.0
OSM_MATCH_M = 8.0
REPORT_WINDOW_M = 5.0
SERVICES_311 = {"Blocked Street and Sidewalk": "blocked", "Street and Sidewalk Cleaning": "cleaning"}
BACKGROUND = "#0b0d12"
INK = "#d8dde6"
MUTED = "#6b7280"
RED = "#ef5b5b"
AMBER = "#f2b84b"
TEAL = "#3cc6b4"
SPILL = "#ffffff"
RING = "#b48cff"
PIXELS_PER_M = 10
MAP_MARGIN_M = 16.0
CROP_HALF_M = 9.0
CROP_COUNT = 3
PANORAMA_HALF_DEG = 40


def main():
    parser = argparse.ArgumentParser(description="Sidewalk clear width, obstacles and pedestrian spill-over from a SLAM map.")
    parser.add_argument("--name", default="chinatown")
    parser.add_argument("--recording", default=str(ROOT / "data" / "chinatown.osf"))
    args = parser.parse_args()

    target = OUT_DIR / args.name
    squeeze = target / "squeeze"
    squeeze.mkdir(parents=True, exist_ok=True)

    poses = np.load(target / "poses.npy")
    tracks = pd.read_csv(target / "tracks.csv")
    cloud = o3d.io.read_point_cloud(str(target / "map.ply"))
    xyz = np.asarray(cloud.points)
    rgb = np.asarray(cloud.colors)

    path = Trajectory(poses)
    s, d, h = path.local(xyz)
    keep = (np.abs(d) < MAX_OFFSET) & (s >= 0) & (s <= path.length) & (h > -4.0) & (h < 3.0)
    s, d, h, rgb_local = s[keep], d[keep], h[keep], rgb[keep]

    grid = Grid(path.length)
    ground = grid.lowest(s, d, h)
    sides = {}
    for sign, name in ((1, "left"), (-1, "right")):
        sides[name] = find_sidewalk(grid, ground, sign)

    peds = tracks[tracks["class"] == "pedestrian"]
    ped_s, ped_d, ped_h = path.local(peds[["x", "y", "z"]].to_numpy())
    obstacles = obstacle_cells(grid, s, d, h, sides, ped_s, ped_d)
    intersections = intersection_zones(sides, path.length)
    crossing = in_zones(grid.station, intersections)
    for name, side in sides.items():
        side["raw_width"] = clear_width(grid, obstacles, side)
        side["raw_width"][crossing] = np.nan
        side["width"] = rolling_median(side["raw_width"], int(SMOOTH_WIDTH_M / CELL))
    spill = spill_over(sides, intersections, ped_s, ped_d, peds)
    segments = segment_table(grid, sides, spill, intersections, path.length)
    geo = GeoAlignment(path, intersections)
    reports = geo.nearby_311()

    background, extent = top_image(xyz, rgb)
    draw_map(squeeze / "squeeze_map.png", background, extent, path, grid, sides, spill, reports)
    draw_profile(squeeze / "squeeze_profile.png", grid, sides, spill, intersections, path.length)
    worst = worst_spots(grid, sides, intersections)
    crops = draw_crops(squeeze, worst, background, extent, path, grid, sides, spill, poses, args.recording, obstacles)
    stats = summary(grid, sides, spill, segments, intersections, worst, crops, reports, path, geo)
    (squeeze / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


class Trajectory:
    def __init__(self, poses):
        xyz = poses[:, :3, 3]
        moving = [0]
        for index in range(1, len(xyz)):
            if np.linalg.norm(xyz[index, :2] - xyz[moving[-1], :2]) > 0.5:
                moving.append(index)
        anchor = xyz[moving]
        steps = np.linalg.norm(np.diff(anchor[:, :2], axis=0), axis=1)
        station = np.concatenate([[0], np.cumsum(steps)])
        self.length = float(station[-1])
        self.station = np.arange(0, self.length, TRAJ_SPACING)
        self.xy = np.stack([np.interp(self.station, station, anchor[:, 0]), np.interp(self.station, station, anchor[:, 1])], axis=1)
        self.xy = uniform_filter1d(self.xy, size=81, axis=0, mode="nearest")
        self.z = uniform_filter1d(np.interp(self.station, station, anchor[:, 2]), size=81, mode="nearest")
        tangent = np.gradient(self.xy, axis=0)
        self.tangent = tangent / np.linalg.norm(tangent, axis=1, keepdims=True)
        self.tree = cKDTree(self.xy)

    def local(self, xyz):
        _, index = self.tree.query(xyz[:, :2], workers=-1)
        offset = xyz[:, :2] - self.xy[index]
        along = np.sum(offset * self.tangent[index], axis=1)
        across = self.tangent[index, 0] * offset[:, 1] - self.tangent[index, 1] * offset[:, 0]
        return self.station[index] + along, across, xyz[:, 2] - self.z[index]

    def world(self, station, across):
        index = np.clip(np.round(np.asarray(station) / TRAJ_SPACING).astype(int), 0, len(self.station) - 1)
        normal = np.stack([-self.tangent[index, 1], self.tangent[index, 0]], axis=-1)
        return self.xy[index] + normal * np.asarray(across)[..., None]


class Grid:
    def __init__(self, length):
        self.rows = int(np.ceil(length / CELL)) + 1
        self.cols = int(2 * MAX_OFFSET / CELL)
        self.station = (np.arange(self.rows) + 0.5) * CELL
        self.offset = (np.arange(self.cols) + 0.5) * CELL - MAX_OFFSET

    def index(self, s, d):
        row = np.clip((s / CELL).astype(int), 0, self.rows - 1)
        col = np.clip(((d + MAX_OFFSET) / CELL).astype(int), 0, self.cols - 1)
        return row, col

    def lowest(self, s, d, h):
        row, col = self.index(s, d)
        cell = row * self.cols + col
        order = np.lexsort((h, cell))
        cell = cell[order]
        first = np.searchsorted(cell, np.arange(self.rows * self.cols))
        last = np.searchsorted(cell, np.arange(self.rows * self.cols), side="right")
        count = last - first
        filled = count > 0
        pick = first + np.minimum(count - 1, GROUND_RANK)
        ground = np.full(self.rows * self.cols, np.nan)
        ground[filled] = h[order][pick[filled]]
        return ground.reshape(self.rows, self.cols)


def find_sidewalk(grid, ground, sign):
    centre = grid.cols // 2
    if sign > 0:
        order = np.arange(centre, grid.cols)
    else:
        order = np.arange(centre - 1, -1, -1)
    distance = np.abs(grid.offset[order])
    curb = np.full(grid.rows, np.nan)
    facade = np.full(grid.rows, np.nan)
    level = np.full(grid.rows, np.nan)
    for start in range(0, grid.rows, STRIP_ROWS):
        strip = ground[start:start + STRIP_ROWS][:, order]
        profile = np.nanmedian(strip, axis=0) if np.isfinite(strip).any() else None
        if profile is None:
            continue
        road = np.nanmedian(profile[distance < ROAD_HALF])
        if not np.isfinite(road):
            continue
        result = scan_profile(profile, distance, road)
        if result is None:
            continue
        curb[start:start + STRIP_ROWS] = result[0]
        facade[start:start + STRIP_ROWS] = result[1]
        level[start:start + STRIP_ROWS] = result[2]
    window = int(CURB_SMOOTH_M / CELL)
    curb = nan_median_filter(curb, window)
    facade = nan_median_filter(facade, window // 2)
    level = nan_median_filter(level, window)
    valid = np.isfinite(curb) & np.isfinite(facade) & (facade - curb > 0.5)
    curb[~valid] = np.nan
    facade[~valid] = np.nan
    return {"sign": sign, "curb": curb, "facade": facade, "level": level}


def scan_profile(profile, distance, road):
    rise = profile - road
    raised = (rise > CURB_MIN) & (rise < CURB_MAX)
    for index in range(len(profile) - CURB_RUN_CELLS):
        if distance[index] < ROAD_HALF:
            continue
        if not raised[index:index + CURB_RUN_CELLS].all():
            continue
        level = np.median(profile[index:index + CURB_RUN_CELLS])
        end = index
        gap = 0
        for probe in range(index, len(profile)):
            if distance[probe] - distance[index] > MAX_SIDEWALK:
                break
            if np.isfinite(profile[probe]) and abs(profile[probe] - level) < SIDEWALK_TOLERANCE:
                end = probe
                gap = 0
            else:
                gap += 1
                if gap > FACADE_GAP_CELLS:
                    break
        return distance[index] - CELL / 2, distance[end] + CELL / 2, level + road
    return None


def nan_median_filter(values, window):
    result = np.full_like(values, np.nan)
    half = max(window // 2, 1)
    for index in range(len(values)):
        chunk = values[max(index - half, 0):index + half + 1]
        if np.isfinite(values[index]) and np.isfinite(chunk).sum() > half // 2:
            result[index] = np.nanmedian(chunk)
    return result


def obstacle_cells(grid, s, d, h, sides, ped_s, ped_d):
    row, col = grid.index(s, d)
    occupied = np.zeros((grid.rows, grid.cols), dtype=np.int32)
    for side in sides.values():
        level = side["level"][row]
        on_side = np.sign(d) == side["sign"]
        height = h - level
        mask = on_side & np.isfinite(level) & (height > OBSTACLE_LOW) & (height < OBSTACLE_HIGH)
        np.add.at(occupied, (row[mask], col[mask]), 1)
    blocked = occupied >= OBSTACLE_MIN_POINTS
    ped_row, ped_col = grid.index(ped_s, ped_d)
    reach = int(np.ceil(PEDESTRIAN_CLEAR_M / CELL))
    for r, c in zip(ped_row, ped_col):
        blocked[max(r - reach, 0):r + reach + 1, max(c - reach, 0):c + reach + 1] = False
    return blocked


def clear_width(grid, blocked, side):
    per_step = int(STEP / CELL)
    width = np.full(grid.rows, np.nan)
    for start in range(0, grid.rows, per_step):
        curb = side["curb"][start]
        facade = side["facade"][start]
        if not (np.isfinite(curb) and np.isfinite(facade)):
            continue
        distance = np.abs(grid.offset)
        cols = np.where((np.sign(grid.offset) == side["sign"]) & (distance > curb) & (distance < facade))[0]
        if len(cols) == 0:
            continue
        free = ~blocked[start:start + per_step][:, cols].any(axis=0)
        width[start:start + per_step] = longest_run(free) * CELL
    return width


def longest_run(free):
    best = 0
    run = 0
    for value in free:
        if value:
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best


def rolling_median(values, window):
    smooth = pd.Series(values).rolling(window, center=True, min_periods=1).median().to_numpy().copy()
    smooth[~np.isfinite(values)] = np.nan
    return smooth


def off_street(curb):
    typical = np.nanmedian(curb)
    return ~np.isfinite(curb) | (np.abs(curb - typical) > CURB_ANOMALY_M)


def intersection_zones(sides, length):
    missing = off_street(sides["left"]["curb"]) & off_street(sides["right"]["curb"])
    zones = []
    start = None
    for index, value in enumerate(np.append(missing, False)):
        if value and start is None:
            start = index
        if not value and start is not None:
            if (index - start) * CELL >= INTERSECTION_MIN_GAP_M:
                low = max(start * CELL - CROSSWALK_PAD_M, 0)
                high = min(index * CELL + CROSSWALK_PAD_M, length)
                if zones and low <= zones[-1][1]:
                    zones[-1] = (zones[-1][0], high)
                else:
                    zones.append((low, high))
            start = None
    return zones


def in_zones(station, zones):
    inside = np.zeros(len(station), dtype=bool)
    for low, high in zones:
        inside |= (station >= low) & (station <= high)
    return inside


def spill_over(sides, zones, ped_s, ped_d, peds):
    row = np.clip((ped_s / CELL).astype(int), 0, len(sides["left"]["curb"]) - 1)
    curb = np.where(ped_d > 0, sides["left"]["curb"][row], sides["right"]["curb"][row])
    known = np.isfinite(curb)
    on_road = known & (np.abs(ped_d) < curb - SPILL_MARGIN_M)
    excluded = in_zones(ped_s, zones)
    forced = on_road & ~excluded
    heading = track_heading(peds, ped_s, ped_d)
    crossing = forced & (heading > CROSSING_HEADING_DEG)
    along = forced & ~crossing
    return {"crossing": crossing, "along": along,
        "s": ped_s, "d": ped_d, "forced": forced, "known": known, "excluded": excluded,
        "track": peds["track_id"].to_numpy(), "x": peds["x"].to_numpy(), "y": peds["y"].to_numpy(),
    }


def track_heading(peds, ped_s, ped_d):
    heading = np.zeros(len(peds))
    tracks = peds["track_id"].to_numpy()
    for track in np.unique(tracks):
        index = np.where(tracks == track)[0]
        if len(index) < 3:
            continue
        ds = np.gradient(uniform_filter1d(ped_s[index], 5, mode="nearest"))
        dd = np.gradient(uniform_filter1d(ped_d[index], 5, mode="nearest"))
        heading[index] = np.degrees(np.arctan2(np.abs(dd), np.abs(ds)))
    return heading


def segment_table(grid, sides, spill, zones, length):
    rows = []
    for start in np.arange(0, length - SEGMENT_M, SEGMENT_M):
        for name, side in sides.items():
            mask = (grid.station >= start) & (grid.station < start + SEGMENT_M)
            width = side["width"][mask]
            if np.isfinite(width).sum() < 4 or in_zones(np.array([start + SEGMENT_M / 2]), zones)[0]:
                continue
            here = (spill["s"] >= start) & (spill["s"] < start + SEGMENT_M) & (np.sign(spill["d"]) == side["sign"])
            rows.append({
                "start": float(start), "side": name, "min_width": float(np.nanmin(width)),
                "mean_width": float(np.nanmean(width)), "peds": int(here.sum()),
                "forced": int((here & spill["forced"]).sum()),
                "along": int((here & spill["along"]).sum()),
                "forced_tracks": int(len(set(spill["track"][here & spill["forced"]]))),
            })
    return pd.DataFrame(rows)


class GeoAlignment:
    def __init__(self, path, zones):
        elements = json.loads((OPENDATA / "osm.json").read_text(encoding="utf-8"))["elements"]
        nodes = {item["id"]: (item["lat"], item["lon"]) for item in elements if item["type"] == "node"}
        points = []
        for item in elements:
            if item["type"] == "way" and "Jackson" in item.get("tags", {}).get("name", ""):
                for node in item["nodes"]:
                    if node in nodes:
                        points.append(nodes[node])
        estimate = json.loads((OPENDATA / "sensor_estimate.json").read_text(encoding="utf-8"))
        self.origin = np.array([estimate["lat"], estimate["lon"]])
        self.scale = np.array([EARTH_M_PER_DEG, EARTH_M_PER_DEG * np.cos(np.radians(self.origin[0]))])
        east_north = self.to_local(np.array(points))
        centre = east_north.mean(axis=0)
        _, _, axes = np.linalg.svd(east_north - centre)
        direction = axes[0]
        if direction[0] < 0:
            direction = -direction
        self.direction = direction
        self.azimuth = float(np.degrees(np.arctan2(direction[0], direction[1])))
        along = (east_north - centre) @ direction
        crossings = cluster_positions(np.sort(along), OSM_CROSSING_GAP_M)
        centres = np.array([0.5 * (low + high) for low, high in zones])
        shift = best_shift(centres, crossings)
        self.anchor_station = 0.0
        self.centre = centre - direction * shift
        self.crossings_station = [round(float(value + shift), 1) for value in crossings]
        self.scan_crossings = [round(float(value), 1) for value in centres]
        self.path = path

    def to_local(self, latlon):
        delta = latlon - self.origin
        return np.stack([delta[:, 1] * self.scale[1], delta[:, 0] * self.scale[0]], axis=1)

    def nearby_311(self):
        frame = pd.read_csv(OPENDATA / "sf_311_cases_2y.csv", usecols=["service_name", "service_subtype", "address", "lat", "long", "requested_datetime"])
        frame = frame[frame["service_name"].isin(SERVICES_311.keys())].dropna(subset=["lat", "long"])
        relative = self.to_local(frame[["lat", "long"]].to_numpy()) - self.centre
        along = relative @ self.direction + self.anchor_station
        across = relative[:, 1] * self.direction[0] - relative[:, 0] * self.direction[1]
        keep = (np.abs(across) < SEARCH_311_M / 2) & (along > 0) & (along < self.path.length)
        result = frame[keep].copy()
        result["s"] = along[keep]
        result["d"] = across[keep]
        result["kind"] = result["service_name"].map(SERVICES_311)
        return result


def best_shift(centres, crossings):
    best = (-1, np.inf, 0.0)
    for centre in centres:
        for crossing in crossings:
            shift = centre - crossing
            gaps = np.array([np.min(np.abs(crossings + shift - value)) for value in centres])
            matched = gaps < OSM_MATCH_M
            pairs = [value - crossings[np.argmin(np.abs(crossings + shift - value))] for value in centres[matched]]
            refined = float(np.mean(pairs))
            residual = float(np.mean(gaps[matched]))
            if (matched.sum(), -residual) > (best[0], -best[1]):
                best = (int(matched.sum()), residual, refined)
    return best[2]


def cluster_positions(values, gap):
    groups = [[values[0]]]
    for value in values[1:]:
        if value - groups[-1][-1] < gap:
            groups[-1].append(value)
        else:
            groups.append([value])
    return np.array([np.mean(group) for group in groups])


def top_image(xyz, rgb):
    low = np.percentile(xyz[:, :2], 0.5, axis=0) - 5
    high = np.percentile(xyz[:, :2], 99.5, axis=0) + 5
    size = np.ceil((high - low) * PIXELS_PER_M).astype(int)
    cols = np.clip(((xyz[:, 0] - low[0]) * PIXELS_PER_M).astype(int), 0, size[0] - 1)
    rows = np.clip(((high[1] - xyz[:, 1]) * PIXELS_PER_M).astype(int), 0, size[1] - 1)
    sums = np.zeros((size[1], size[0], 3))
    counts = np.zeros((size[1], size[0]))
    np.add.at(sums, (rows, cols), rgb)
    np.add.at(counts, (rows, cols), 1)
    image = sums / np.maximum(counts, 1)[:, :, None]
    density = np.clip(np.log1p(counts) / np.log1p(np.percentile(counts[counts > 0], 95)), 0, 1)
    return np.power(image, 0.6) * density[:, :, None], [low[0], high[0], low[1], high[1]]


def ribbon_colour(width):
    colour = np.empty(width.shape + (3,))
    colour[:] = matplotlib.colors.to_rgb(TEAL)
    colour[width < BETTER_STREETS_M] = matplotlib.colors.to_rgb(AMBER)
    colour[width < ADA_M] = matplotlib.colors.to_rgb(RED)
    return colour


def style_axis(axis):
    axis.set_facecolor(BACKGROUND)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.tick_params(colors=MUTED, labelsize=9, length=0)


def new_figure(size):
    plt.rcParams["font.family"] = "DejaVu Sans"
    figure = plt.figure(figsize=size, facecolor=BACKGROUND)
    return figure


def ribbon_polygons(path, grid, side, rows, alpha):
    from matplotlib.collections import PolyCollection
    polygons = []
    colours = []
    per_step = int(STEP / CELL)
    for start in rows[::per_step]:
        width = side["width"][start]
        if not np.isfinite(width):
            continue
        low = grid.station[start] - CELL / 2
        high = low + STEP
        inner = side["sign"] * side["curb"][start]
        outer = side["sign"] * side["facade"][start]
        corners = path.world(np.array([low, high, high, low]), np.array([inner, inner, outer, outer]))
        polygons.append(corners)
        colours.append(ribbon_colour(np.array([width]))[0])
    return PolyCollection(polygons, facecolors=colours, edgecolors="none", alpha=alpha)


def crop_extent(extent, corners, margin):
    low = corners.min(axis=0) - margin
    high = corners.max(axis=0) + margin
    return [max(low[0], extent[0]), min(high[0], extent[1]), max(low[1], extent[2]), min(high[1], extent[3])]


def draw_map(target, background, full, path, grid, sides, spill, reports):
    extent = full
    corners = path.world(np.array([0, path.length]), np.array([0, 0]))
    extent = crop_extent(extent, corners, MAP_MARGIN_M)
    span_x = extent[1] - extent[0]
    span_y = extent[3] - extent[2]
    map_height = 17.3 * span_y / span_x
    total = map_height + 1.9
    figure = new_figure((18, total))
    axis = figure.add_axes([0.02, 0.3 / total, 0.96, map_height / total])
    style_axis(axis)
    axis.imshow(np.clip(background * 0.9, 0, 1), extent=full, interpolation="bilinear")
    rows = np.arange(grid.rows)
    for side in sides.values():
        axis.add_collection(ribbon_polygons(path, grid, side, rows, 0.85))
    forced = spill["forced"]
    axis.scatter(spill["x"][~forced], spill["y"][~forced], s=1.2, color=MUTED, alpha=0.45, linewidths=0)
    axis.scatter(spill["x"][spill["crossing"]], spill["y"][spill["crossing"]], s=4, color=SPILL, alpha=0.45, linewidths=0)
    axis.scatter(spill["x"][spill["along"]], spill["y"][spill["along"]], s=9, color=SPILL, alpha=1.0, linewidths=0)
    blocked = reports[reports["kind"] == "blocked"]
    if len(blocked):
        ring_xy = path.world(blocked["s"].to_numpy(), blocked["d"].to_numpy())
        axis.scatter(ring_xy[:, 0], ring_xy[:, 1], s=90, facecolors="none", edgecolors=RING, linewidths=1.0, alpha=0.8)
    axis.set_xlim(extent[0], extent[1])
    axis.set_ylim(extent[2], extent[3])
    axis.set_xticks([])
    axis.set_yticks([])
    top = 1 - 0.55 / total
    figure.text(0.02, top, "The Sidewalk Squeeze", color=INK, fontsize=24, fontweight="bold", va="center")
    figure.text(0.02, top - 0.45 / total, "Jackson St, SF Chinatown  ·  clear walking width every 0.5 m, from a colour-lidar map", color=MUTED, fontsize=12)
    legend = [(RED, "< 0.9 m  below ADA"), (AMBER, "0.9 – 1.8 m"), (TEAL, "> 1.8 m  Better Streets"), (SPILL, "pedestrian walking in the road"), (RING, "311 blocked-sidewalk report (approx.)")]
    for index, (colour, label) in enumerate(legend):
        x = 0.5 + (index % 3) * 0.16
        y = top - (index // 3) * 0.32 / total
        figure.text(x, y, "●" if colour != RING else "○", color=colour, fontsize=14, va="center")
        figure.text(x + 0.015, y, label, color=INK, fontsize=10, va="center")
    figure.savefig(target, dpi=110, facecolor=BACKGROUND)
    plt.close(figure)


def draw_profile(target, grid, sides, spill, zones, length):
    figure = new_figure((20, 7))
    figure.text(0.04, 0.93, "Clear width along Jackson St", color=INK, fontsize=20, fontweight="bold")
    figure.text(0.04, 0.88, "widest continuous unobstructed band between curb and facade  ·  grey: raw 0.5 m slices, line: 1 m median  ·  ticks: pedestrians walking in the road (white) / crossing mid-block (grey)", color=MUTED, fontsize=11)
    for index, name in enumerate(("left", "right")):
        side = sides[name]
        axis = figure.add_axes([0.04, 0.47 - index * 0.39, 0.86, 0.3])
        style_axis(axis)
        for low, high in zones:
            axis.axvspan(low, high, color="#151922", lw=0)
        width = side["width"]
        axis.plot(grid.station, side["raw_width"], color=MUTED, lw=0.4, alpha=0.6, drawstyle="steps-mid")
        axis.fill_between(grid.station, 0, width, color=TEAL, alpha=0.12, lw=0, step="mid")
        for limit, colour in ((BETTER_STREETS_M, AMBER), (ADA_M, RED)):
            axis.fill_between(grid.station, 0, np.minimum(width, limit), where=width < limit, color=colour, alpha=0.75, lw=0, step="mid")
        axis.plot(grid.station, width, color=INK, lw=0.7, drawstyle="steps-mid")
        axis.axhline(ADA_M, color=RED, lw=0.6, ls=(0, (4, 3)))
        axis.axhline(BETTER_STREETS_M, color=AMBER, lw=0.6, ls=(0, (4, 3)))
        axis.text(length + 1, ADA_M, "ADA 0.915 m", color=RED, fontsize=8, va="center")
        axis.text(length + 1, BETTER_STREETS_M, "Better Streets 1.8 m", color=AMBER, fontsize=8, va="center")
        mine = np.sign(spill["d"]) == side["sign"]
        axis.vlines(spill["s"][mine & spill["along"]], -0.5, -0.1, color=SPILL, lw=0.8, alpha=0.9)
        axis.vlines(spill["s"][mine & spill["crossing"]], -0.5, -0.25, color=MUTED, lw=0.8, alpha=0.9)
        axis.set_xlim(0, length)
        axis.set_ylim(-0.5, 4.5)
        axis.set_yticks([0, 1, 2, 3, 4])
        axis.set_yticklabels(["0", "1", "2", "3", "4 m"])
        axis.grid(axis="y", color="#1c212b", lw=0.5)
        axis.set_axisbelow(True)
        label = "north side" if name == "left" else "south side"
        axis.set_title(label, color=INK, fontsize=12, loc="left", pad=4)
        if index == 1:
            axis.set_xlabel("distance along the drive (m)", color=MUTED, fontsize=10)
        else:
            axis.set_xticklabels([])
    figure.savefig(target, dpi=110, facecolor=BACKGROUND)
    plt.close(figure)


def worst_spots(grid, sides, zones):
    candidates = []
    for name, side in sides.items():
        width = side["width"].copy()
        width[in_zones(grid.station, zones)] = np.nan
        smooth = pd.Series(width).rolling(int(2.0 / CELL), center=True, min_periods=4).mean().to_numpy().copy()
        smooth[~np.isfinite(width)] = np.nan
        for row in np.argsort(np.where(np.isfinite(smooth), smooth, np.inf)):
            if not np.isfinite(smooth[row]):
                break
            candidates.append((smooth[row], name, row))
            if len(candidates) > 4000:
                break
    candidates.sort()
    chosen = []
    for value, name, row in candidates:
        if all(abs(grid.station[row] - grid.station[other]) > 2 * CROP_HALF_M for _, _, other in chosen):
            chosen.append((value, name, row))
        if len(chosen) == CROP_COUNT:
            break
    return [{"side": name, "row": int(row), "s": float(grid.station[row]), "mean_width_2m": float(value)} for value, name, row in chosen]


def obstacle_points(path, grid, obstacles, side, rows):
    found = []
    distance = np.abs(grid.offset)
    for row in rows:
        if not np.isfinite(side["curb"][row]):
            continue
        cols = np.where(obstacles[row] & (np.sign(grid.offset) == side["sign"]) & (distance > side["curb"][row]) & (distance < side["facade"][row]))[0]
        for col in cols:
            found.append((grid.station[row], grid.offset[col]))
    if not found:
        return np.zeros((0, 2))
    found = np.array(found)
    return path.world(found[:, 0], found[:, 1])


def draw_crops(squeeze, worst, background, extent, path, grid, sides, spill, poses, recording, obstacles):
    from recording import open_recording
    source = open_recording(recording)
    results = []
    for rank, spot in enumerate(worst, start=1):
        side = sides[spot["side"]]
        row = spot["row"]
        mid = 0.5 * (side["curb"][row] + side["facade"][row]) * side["sign"]
        centre = path.world(np.array(spot["s"]), np.array(mid))
        target = np.array([centre[0], centre[1], np.nan_to_num(side["level"][row], nan=-2.0) + path.z[int(spot["s"] / TRAJ_SPACING)]])
        crop, frame_index = camera_crop(source, poses, path, spot["s"], target)

        figure = new_figure((16, 7.2))
        top = figure.add_axes([0.03, 0.08, 0.36, 0.76])
        style_axis(top)
        top.imshow(np.clip(background * 0.9, 0, 1), extent=extent, interpolation="bilinear")
        rows = np.arange(max(row - int(CROP_HALF_M / CELL), 0), min(row + int(CROP_HALF_M / CELL), grid.rows))
        top.add_collection(ribbon_polygons(path, grid, side, rows, 0.3))
        for edge in ("curb", "facade"):
            line = path.world(grid.station[rows], side["sign"] * side[edge][rows])
            top.plot(line[:, 0], line[:, 1], color=INK, lw=0.8, alpha=0.7)
        cells = obstacle_points(path, grid, obstacles, side, rows)
        top.scatter(cells[:, 0], cells[:, 1], s=9, marker="s", color=RED, alpha=0.8, linewidths=0)
        top.scatter(spill["x"][spill["forced"]], spill["y"][spill["forced"]], s=10, color=SPILL, linewidths=0)
        sensor_xy = poses[frame_index, :3, 3]
        top.plot([sensor_xy[0], centre[0]], [sensor_xy[1], centre[1]], color=INK, lw=0.6, ls=":")
        top.scatter([sensor_xy[0]], [sensor_xy[1]], s=25, color=INK, marker="^")
        top.set_xlim(centre[0] - CROP_HALF_M, centre[0] + CROP_HALF_M)
        top.set_ylim(centre[1] - CROP_HALF_M, centre[1] + CROP_HALF_M)
        top.set_xticks([])
        top.set_yticks([])
        street = figure.add_axes([0.42, 0.08, 0.56, 0.76])
        style_axis(street)
        street.imshow(crop, aspect="auto", interpolation="bilinear")
        street.set_xticks([])
        street.set_yticks([])
        label = "north" if spot["side"] == "left" else "south"
        figure.text(0.03, 0.92, f"Squeeze #{rank}  ·  {label} side, {spot['s']:.0f} m along the drive", color=INK, fontsize=18, fontweight="bold")
        figure.text(0.03, 0.875, f"clear width {spot['mean_width_2m']:.2f} m (2 m average)  ·  left: top-down, red = obstacles 0.1–2 m tall, lines = curb / facade  ·  right: sensor camera, frame {frame_index}", color=MUTED, fontsize=11)
        path_out = squeeze / f"squeeze_crop_{rank}.png"
        figure.savefig(path_out, dpi=110, facecolor=BACKGROUND)
        plt.close(figure)
        results.append({**spot, "frame": frame_index, "image": str(path_out.relative_to(ROOT))})
    return results


def camera_crop(source, poses, path, station, target):
    from recording import colour_image, lidar_frame
    sensor = poses[:, :3, 3]
    along, _, _ = path.local(sensor)
    candidates = np.where((along > station - 10) & (along < station - 3))[0]
    if len(candidates) == 0:
        candidates = np.array([np.argmin(np.abs(along - station))])
    frame_index = int(candidates[np.argmin(np.abs(along[candidates] - (station - 6)))])
    frame = lidar_frame(source, frame_index)
    panorama = colour_image(frame)
    local = np.linalg.inv(poses[frame_index]) @ np.append(target, 1.0)
    azimuth = np.degrees(np.arctan2(local[1], local[0]))
    width = panorama.shape[1]
    column = int(((180 - azimuth) / 360 * width) % width)
    half = int(PANORAMA_HALF_DEG / 360 * width)
    columns = np.arange(column - half, column + half) % width
    altitudes = np.asarray(frame.sensor_info.beam_altitude_angles)
    degrees_per_row = (altitudes.max() - altitudes.min()) / (len(altitudes) - 1)
    stretch = degrees_per_row / (360 / width)
    crop = panorama[:, columns]
    crop = np.repeat(crop, max(int(round(stretch)), 1), axis=0)
    return np.clip(crop * 1.15, 0, 1), frame_index


def local_widths(grid, sides, reports):
    widths = []
    for station, across in zip(reports["s"], reports["d"]):
        side = sides["left"] if across > 0 else sides["right"]
        mask = np.abs(grid.station - station) < REPORT_WINDOW_M
        values = side["width"][mask]
        if np.isfinite(values).any():
            widths.append(round(float(np.nanmedian(values)), 2))
        else:
            widths.append(None)
    return widths


def summary(grid, sides, spill, segments, zones, worst, crops, reports, path, geo):
    stats = {"street_length_m": round(path.length, 1), "intersection_zones_m": [[round(a, 1), round(b, 1)] for a, b in zones], "sides": {}}
    for name, side in sides.items():
        width = side["width"].copy()
        width[in_zones(grid.station, zones)] = np.nan
        valid = np.isfinite(width)
        stats["sides"][name] = {
            "measured_length_m": round(valid.sum() * CELL, 1),
            "curb_offset_median_m": round(float(np.nanmedian(side["curb"])), 2),
            "sidewalk_width_median_m": round(float(np.nanmedian(side["facade"] - side["curb"])), 2),
            "clear_width_median_m": round(float(np.nanmedian(width)), 2),
            "pct_below_ada": round(100 * float((width[valid] < ADA_M).mean()), 1),
            "pct_below_1_8m": round(100 * float((width[valid] < BETTER_STREETS_M).mean()), 1),
        }
    every = np.concatenate([np.where(in_zones(grid.station, zones), np.nan, side["width"]) for side in sides.values()])
    every = every[np.isfinite(every)]
    stats["both_sides"] = {"pct_below_ada": round(100 * float((every < ADA_M).mean()), 1), "pct_below_1_8m": round(100 * float((every < BETTER_STREETS_M).mean()), 1)}
    forced = spill["forced"]
    stats["spill_over"] = {
        "pedestrian_points": int(len(forced)),
        "points_in_road_outside_crossings": int(forced.sum()),
        "points_in_crossing_zones": int(spill["excluded"].sum()),
        "tracks_with_road_points": int(len(set(spill["track"][forced]))),
        "points_walking_along_road": int(spill["along"].sum()),
        "tracks_walking_along_road": int(len(set(spill["track"][spill["along"]]))),
        "points_crossing_midblock": int(spill["crossing"].sum()),
        "tracks_crossing_midblock": int(len(set(spill["track"][spill["crossing"]]))),
        "pedestrian_tracks": int(len(set(spill["track"]))),
    }
    if len(segments) > 5 and segments["forced"].sum() > 0:
        rho, p = spearmanr(segments["mean_width"], segments["forced"])
        rho_min, p_min = spearmanr(segments["min_width"], segments["forced"])
        with_peds = segments[segments["peds"] > 0]
        share = with_peds["forced"] / with_peds["peds"]
        rho_share, p_share = spearmanr(with_peds["mean_width"], share) if len(with_peds) > 5 else (np.nan, np.nan)
        stats["correlation_5m_segments"] = {
            "segments": int(len(segments)), "segments_with_pedestrians": int(len(with_peds)),
            "spearman_mean_width_vs_road_points": [round(float(rho), 3), round(float(p), 3)],
            "spearman_min_width_vs_road_points": [round(float(rho_min), 3), round(float(p_min), 3)],
            "spearman_mean_width_vs_road_share": [round(float(rho_share), 3), round(float(p_share), 3)],
        }
    stats["worst_spots"] = crops
    blocked = reports[reports["kind"] == "blocked"]
    stats["geo_311"] = {
        "osm_jackson_azimuth_deg": round(geo.azimuth, 1),
        "scan_crossing_stations_m": geo.scan_crossings,
        "osm_crossing_stations_m": geo.crossings_station,
        "reports_within_20m_of_street_line": {kind: int((reports["kind"] == kind).sum()) for kind in SERVICES_311.values()},
        "blocked_addresses": blocked["address"].value_counts().head(10).to_dict(),
        "blocked_local_clear_width_m": local_widths(grid, sides, blocked),
        "cleaning_local_clear_width_median_m": round(float(np.nanmedian(np.array(local_widths(grid, sides, reports[reports["kind"] == "cleaning"]), dtype=float))), 2),
    }
    return stats


if __name__ == "__main__":
    main()
