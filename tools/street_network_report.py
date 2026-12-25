"""Figures and summary for street_network.py: per-block check sheets, a block map, a ranked bar chart, summary.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from sidewalk_squeeze import AMBER, BACKGROUND, INK, MUTED, RED, TEAL  # noqa: E402
from geo import to_enu  # noqa: E402
from settings import DATA_DIR

ROOT = DATA_DIR
OUT = ROOT / "out" / "streets"
FIG = OUT / "figures"
CLASS = [("legal pass outside door zone", TEAL), ("only with cyclist in door zone", AMBER), ("no legal pass", RED)]
CREDIT = "Ouster public sample data  ·  DataSF street network & SFMTA bike network  ·  © OpenStreetMap contributors"
PER_SHEET = 6
BOOT = 4000
SURFACE = "#13161d"
BUILDING = "#1c2029"
THEMES = {"dark": {"BACKGROUND": BACKGROUND, "INK": INK, "MUTED": MUTED, "BUILDING": "#1c2029"},
          "light": {"BACKGROUND": "#ffffff", "INK": "#111111", "MUTED": "#5b6270", "BUILDING": "#e3e6eb"}}


def themed(name):
    """Swap the colours the figure functions read, so the paper gets light and dark versions of the same figure."""
    globals().update(THEMES[name])


# Blocks whose geometry the method cannot represent; kept in the check sheets, left out of the statistics.
EXCLUDE = {"embarcadero": "divided road: the streetcar/palm median is measured as roadway (kerb-to-kerb 21.8 m)",
           "traffic_cops": "car stood at one intersection: 32 m driven, no block to measure",
           "brake_lights": "no GPS: can't place it on the street map or tell whether that stretch of Gough St is one-way"}


def report():
    FIG.mkdir(parents=True, exist_ok=True)
    blocks = {b["id"]: b for b in json.loads((OUT / "blocks.json").read_text())}
    results = pd.DataFrame(json.loads((OUT / "block_results.json").read_text()))
    stations = pd.read_csv(OUT / "stations.csv")
    cars = pd.read_csv(OUT / "parked_vehicles.csv")
    table = block_table(results, stations, blocks)
    flag_inconsistent(table)
    add_crashes(table, blocks)
    table.to_csv(OUT / "blocks_summary.csv", index=False)
    check_sheets(table, cars)
    for theme, suffix in (("light", "_light"), ("dark", "")):
        themed(theme)
        ranked_bars(table, suffix)
        block_map(table, blocks, suffix)
    stats = summary(table, stations)
    stats["crashes"] = crash_context(table)
    (OUT / "summary.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


def flag_inconsistent(table, limit=1.5):
    """Kerb-to-kerb from the merged drive map vs the single-pass rebuild; a block whose width moves > 1.5 m is unverified."""
    merged = OUT / "block_results_nodyn.json"
    if not merged.exists():
        return
    before = {(r["street"], r.get("from_st"), r.get("to_st")): r.get("kerb_to_kerb_median_m") for r in json.loads(merged.read_text())}
    for index, row in table.iterrows():
        if row["drive"] != "pacific" or row["status"] != "ok":
            continue
        old = before.get((row["street"], row["from_st"], row["to_st"]))
        if old is not None and abs(old - row["kerb_to_kerb_median_m"]) > limit:
            table.loc[index, "excluded"] = f"unverified: kerb-to-kerb {old} m (merged map) vs {row['kerb_to_kerb_median_m']} m (single pass)"


def crash_rows():
    return json.loads((ROOT / "data" / "opendata" / "sf_bike_crashes.json").read_text())


def is_dooring(row):
    return "door" in str(row.get("vz_pcf_description", "")).lower()


def add_crashes(table, blocks):
    """Bike-involved injury crashes 2016-11 to 2026-10 coded to the block's own street segment (mid-block, not intersections)."""
    by_segment = {}
    for row in crash_rows():
        key = str(row.get("cnn_sgmt_fkey", "")).split(".")[0]
        if key:
            by_segment.setdefault(key, []).append(row)
    for index, row in table.iterrows():
        cnn = blocks[row["id"]].get("cnn")
        found = by_segment.get(str(cnn), []) if cnn else []
        table.loc[index, "bike_crashes_10y"] = len(found) if cnn else np.nan
        table.loc[index, "dooring_crashes_10y"] = sum(is_dooring(r) for r in found) if cnn else np.nan


def crash_context(table):
    rows = crash_rows()
    pacific = table[(table["drive"] == "pacific") & (table["status"] == "ok")]
    return {
        "period": "2016-11-01 to 2026-10-31", "source": "DataSF Traffic Crashes Resulting in Injury (ubvf-ztfx)",
        "citywide_bike_injury_crashes": len(rows), "citywide_dooring": int(sum(is_dooring(r) for r in rows)),
        "citywide_dooring_pct": round(100 * sum(is_dooring(r) for r in rows) / len(rows), 1),
        "citywide_unsafe_passing": int(sum("overtaking and passing" in str(r.get("vz_pcf_description", "")).lower() for r in rows)),
        "measured_blocks_mid_block_bike_crashes": int(pacific["bike_crashes_10y"].sum()),
        "measured_blocks_mid_block_dooring": int(pacific["dooring_crashes_10y"].sum()),
        "note": "mid-block crashes coded to the block's segment ID; too few per block to compare blocks",
    }


def direction_samples(stations, one_way):
    """Category per 0.5 m of measured street and travel direction. One-way: the whole road; two-way: each half."""
    measured = stations[stations["measured"]]
    if one_way:
        return measured["category"].to_numpy()
    return np.concatenate([measured["category_right_dir"].to_numpy(), measured["category_left_dir"].to_numpy()])


def block_table(results, stations, blocks):
    rows = []
    for _, result in results.iterrows():
        block = blocks[result["id"]]
        row = {k: result.get(k) for k in ("id", "drive", "street", "from_st", "to_st", "length_m", "status", "bike_facility",
                                          "kerb_to_kerb_median_m", "clear_width_median_m", "parked_vehicles", "cyclists_tracked")}
        row["excluded"] = EXCLUDE.get(row["drive"])
        row["one_way"] = block.get("one_way")
        row["lanes"] = block.get("lanes")
        mine = stations[stations["block"] == result["id"]] if result["status"] == "ok" else stations.iloc[:0]
        samples = direction_samples(mine, bool(block.get("one_way"))) if len(mine) else np.array([])
        row["measured_m"] = round(float(mine["measured"].sum()) * 0.5, 1) if len(mine) else 0.0
        row["samples"] = int(len(samples))
        for value, key in enumerate(("legal", "door_zone_only", "no_pass")):
            row[f"pct_{key}"] = round(100 * float((samples == value).mean()), 1) if len(samples) else None
        if len(mine):
            measured = mine[mine["measured"]]
            row["parked_per_100m"] = round(100 * result["parked_vehicles"] / max(row["measured_m"], 1), 1)
            row["half_width_median_m"] = round(float(np.median(np.concatenate([measured["half_right_m"], measured["half_left_m"]]))), 2) if len(measured) else None
        rows.append(row)
    return pd.DataFrame(rows)


def label(row):
    if row["from_st"]:
        return f"{title_case(row['street'])}, {title_case(row['from_st'])}–{title_case(row['to_st'])}"
    return title_case(row["street"])


def title_case(text):
    return " ".join(word.capitalize() if word not in ("ST", "PL", "AVE") else word.capitalize() + "." * 0 for word in str(text).split())


# ---------------------------------------------------------------- check sheets: what the method actually found

def check_sheets(table, cars):
    ok = table[table["status"] == "ok"].reset_index(drop=True)
    for sheet, start in enumerate(range(0, len(ok), PER_SHEET)):
        part = ok.iloc[start:start + PER_SHEET]
        figure, axes = plt.subplots(len(part), 1, figsize=(16, 3.1 * len(part)), facecolor=BACKGROUND)
        axes = np.atleast_1d(axes)
        for axis, (_, row) in zip(axes, part.iterrows()):
            draw_check(axis, row, cars[cars["block"] == row["id"]])
        figure.text(0.01, 0.005, "grey = road-level surface brightness, white = above 0.3 m  ·  cyan lines: kerbs found (dashed where interpolated)  ·  "
                    "boxes: parked vehicles  ·  hatched: intersections  ·  " + CREDIT, color=MUTED, fontsize=8)
        figure.tight_layout(rect=(0, 0.02, 1, 1))
        figure.savefig(FIG / f"check_{sheet + 1:02d}.png", dpi=110, facecolor=BACKGROUND)
        plt.close(figure)


def draw_check(axis, row, cars):
    data = np.load(OUT / "blocks" / f"{row['id']}.npz")
    station, offset = data["station"], data["offset"]
    shade = data["shade"].astype(np.float32).T
    tall = data["tall"].astype(np.float32).T
    image = np.dstack([shade] * 3) * 1.6
    image[tall > 0.3] = [0.85, 0.85, 0.9]
    extent = (station[0], station[-1], offset[0], offset[-1])
    axis.imshow(np.clip(image, 0, 1), origin="lower", extent=extent, aspect="equal", interpolation="nearest")
    for name, sign in (("left", 1), ("right", -1)):
        curb = sign * data[name]
        seen = data[f"seen_{name}"]
        axis.plot(station, np.where(seen, curb, np.nan), color="#4fd1ff", lw=1.4)
        axis.plot(station, curb, color="#4fd1ff", lw=0.8, ls="--", alpha=0.6)
    for low, high in data["zones"]:
        axis.add_patch(Rectangle((low, offset[0]), high - low, offset[-1] - offset[0], facecolor="none", edgecolor=MUTED, hatch="//", lw=0))
    for _, car in cars.iterrows():
        sign = 1 if car["side"] == "left" else -1
        low, high = sorted((sign * car["inner_m"], sign * car["outer_m"]))
        axis.add_patch(Rectangle((car["s_start"], low), car["s_end"] - car["s_start"], high - low, facecolor="none", edgecolor=AMBER, lw=1.2))
    core = data["core"]
    axis.axvline(core[0], color=INK, lw=0.6, ls=":")
    axis.axvline(core[1], color=INK, lw=0.6, ls=":")
    axis.set_title(f"{row['id']}  {label(row)}  ·  {'one-way' if row['one_way'] else 'two-way'}  ·  kerb-to-kerb {row['kerb_to_kerb_median_m']} m  ·  "
                   f"{row['parked_vehicles']} parked  ·  measured {row['measured_m']} m of {row['length_m']} m", color=INK, fontsize=10, loc="left")
    axis.set_facecolor(SURFACE)
    axis.tick_params(colors=MUTED, labelsize=8)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_ylabel("across (m)", color=MUTED, fontsize=8)


# ---------------------------------------------------------------- ranked bars

def ranked_bars(table, suffix=""):
    ok = table[(table["status"] == "ok") & (table["samples"] > 40) & table["excluded"].isna()].copy()
    ok["key"] = ok["pct_legal"] + 0.01 * ok["pct_door_zone_only"]
    ok = ok.sort_values("key")
    figure, axis = plt.subplots(figsize=(13, 0.34 * len(ok) + 2.2), facecolor=BACKGROUND)
    axis.set_facecolor(BACKGROUND)
    y = np.arange(len(ok))
    left = np.zeros(len(ok))
    for (name, colour), key in zip(CLASS, ("pct_legal", "pct_door_zone_only", "pct_no_pass")):
        values = ok[key].to_numpy()
        axis.barh(y, values, left=left, color=colour, height=0.72, edgecolor=BACKGROUND, linewidth=2, label=name)
        left += values
    names = [f"{label(r)}{'  (one-way)' if r['one_way'] else ''}" for _, r in ok.iterrows()]
    axis.set_yticks(y, names, color=INK, fontsize=9)
    for index, (_, r) in enumerate(ok.iterrows()):
        axis.text(101, index, f"{r['kerb_to_kerb_median_m']:.1f} m  ·  {r['parked_per_100m']:.0f}/100 m", color=MUTED, va="center", fontsize=8)
    axis.set_xlim(0, 118)
    axis.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100 %"], color=MUTED, fontsize=8)
    axis.text(101, len(ok) - 0.2 + 0.6, "kerb-to-kerb  ·  parked", color=MUTED, fontsize=8)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.tick_params(length=0)
    axis.legend(loc="lower center", bbox_to_anchor=(0.43, 1.0), ncol=3, frameon=False, labelcolor=INK, fontsize=9)
    figure.suptitle("Can a driver pass a cyclist with 3 ft, block by block?", color=INK, fontsize=14, x=0.01, ha="left", y=0.995)
    figure.text(0.01, 0.955 if len(ok) > 15 else 0.93, "share of measured street length, per travel direction; two-way streets: driver stays on their side of the centre line",
                color=MUTED, fontsize=9)
    figure.text(0.01, 0.005, "car 1.9 m + 3 ft 0.9 m + bike 0.75 m (+1 m per door zone beside parked cars)  ·  " + CREDIT, color=MUTED, fontsize=7.5)
    figure.tight_layout(rect=(0, 0.02, 1, 0.94))
    figure.savefig(FIG / f"blocks_ranked{suffix}.png", dpi=130, facecolor=BACKGROUND)
    plt.close(figure)


# ---------------------------------------------------------------- map (georeferenced drive)

def block_map(table, blocks, suffix=""):
    ok = table[(table["status"] == "ok") & (table["drive"] == "pacific")]
    footprints = json.loads((ROOT / "out" / "trees" / "cache" / "footprints.geojson").read_text())
    figure, axis = plt.subplots(figsize=(14, 9), facecolor=BACKGROUND)
    axis.set_facecolor(BACKGROUND)
    xy = np.concatenate([np.asarray(blocks[i]["path"])[:, :2] for i in ok["id"]])
    low, high = xy.min(axis=0) - 40, xy.max(axis=0) + 40
    for feature in footprints["features"]:
        geometry = feature["geometry"]
        polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
        for polygon in polygons:
            ring = np.asarray(polygon[0])
            local = to_enu(ring[:, 1], ring[:, 0])
            if (local[:, 0].max() < low[0]) or (local[:, 0].min() > high[0]) or (local[:, 1].max() < low[1]) or (local[:, 1].min() > high[1]):
                continue
            axis.fill(local[:, 0], local[:, 1], color=BUILDING, lw=0)
    for _, row in ok.iterrows():
        path = np.asarray(blocks[row["id"]]["path"])
        core = (np.asarray(blocks[row["id"]]["core"]) / 0.5).astype(int)
        line = path[core[0]:core[1], :2]
        if row["samples"] <= 40:
            axis.plot(line[:, 0], line[:, 1], color=MUTED, lw=3, solid_capstyle="round")
            continue
        normal = np.gradient(line, axis=0)
        normal = np.stack([-normal[:, 1], normal[:, 0]], axis=1) / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        shift = 0.0
        for (name, colour), key in zip(CLASS, ("pct_legal", "pct_door_zone_only", "pct_no_pass")):
            width = row[key] / 100 * 9.0
            if width > 0:
                band = line + normal * (shift + width / 2 - 4.5)
                axis.plot(band[:, 0], band[:, 1], color=colour, lw=max(width * 1.1, 0.4), solid_capstyle="butt")
            shift += width
        middle = line[len(line) // 2]
        axis.text(middle[0], middle[1] + 7, f"{row['pct_no_pass']:.0f}%", color=INK, fontsize=7, ha="center", va="center")
    axis.set_xlim(low[0], high[0])
    axis.set_ylim(low[1], high[1])
    axis.set_aspect("equal")
    axis.axis("off")
    for name, colour in CLASS:
        axis.plot([], [], color=colour, lw=6, label=name)
    axis.legend(loc="upper left", bbox_to_anchor=(0, 1.0), frameon=False, labelcolor=INK, fontsize=9, ncol=3)
    figure.suptitle("Pacific Heights: room to pass a cyclist legally, per block", color=INK, fontsize=14, x=0.01, ha="left")
    figure.text(0.01, 0.92, "band width = share of the block (both directions); number = % with no legal pass; grey = too little measured",
                color=MUTED, fontsize=9)
    figure.text(0.01, 0.01, CREDIT, color=MUTED, fontsize=7.5)
    figure.savefig(FIG / f"pacific_map{suffix}.png", dpi=130, facecolor=BACKGROUND, bbox_inches="tight")
    plt.close(figure)


# ---------------------------------------------------------------- summary with block-bootstrap intervals

def summary(table, stations):
    ok = table[(table["status"] == "ok") & (table["samples"] > 0) & table["excluded"].isna()]
    rng = np.random.default_rng(0)
    out = {"blocks_total": int(len(table)), "blocks_measured": int(len(ok)),
           "blocks_failed": table.loc[table["status"] != "ok", ["id", "street", "status"]].to_dict("records"),
           "excluded": table.loc[table["excluded"].notna(), ["id", "street", "excluded"]].to_dict("records"),
           "measured_street_m": round(float(ok["measured_m"].sum()), 1), "groups": {}}
    groups = {"pacific two-way blocks": ok[(ok["drive"] == "pacific") & (~ok["one_way"].astype(bool))],
              "all blocks": ok}
    for name, part in groups.items():
        counts = np.array([[r["samples"] * r[f"pct_{k}"] / 100 for k in ("legal", "door_zone_only", "no_pass")] for _, r in part.iterrows()])
        if not len(counts):
            continue
        share = counts.sum(axis=0) / counts.sum()
        draws = rng.integers(0, len(counts), size=(BOOT, len(counts)))
        boot = counts[draws].sum(axis=1)
        boot = boot / boot.sum(axis=1, keepdims=True)
        out["groups"][name] = {
            "blocks": int(len(part)), "measured_m": round(float(part["measured_m"].sum()), 1),
            **{f"pct_{k}": [round(100 * share[i], 1), round(100 * np.percentile(boot[:, i], 2.5), 1), round(100 * np.percentile(boot[:, i], 97.5), 1)]
               for i, k in enumerate(("legal", "door_zone_only", "no_pass"))},
            "kerb_to_kerb_median_m": round(float(part["kerb_to_kerb_median_m"].median()), 2),
            "parked_per_100m_median": round(float(part["parked_per_100m"].median()), 1),
        }
    out["note"] = "pct values are [estimate, 2.5 %, 97.5 %] from a bootstrap over blocks (stations within a block are not independent)"
    return out


if __name__ == "__main__":
    report()
