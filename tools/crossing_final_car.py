import csv
import json
import sys

DESIGN = 1.07
SLOW = 0.9
OLDER_MEAN_WOMEN = 0.8
SF_RULE = 0.914
RAMP_TOP_EXTRA_M = 1.83

work = sys.argv[1]
lines = {(r["recording"], r["site"], r["crossing"]): r for r in json.load(open(f"{work}/lines.json"))}

CHOSEN = [
    ("chinatown", "A", "across Jackson, west leg", "kerb", None, "Jackson St & Stockton St", "narrow"),
    ("chinatown", "A", "across Jackson, east leg", "kerb", None, "Jackson St & Stockton St", "narrow"),
    ("chinatown", "A", "across Stockton, north leg", "kerb", None, "Jackson St & Stockton St", "wide"),
    ("chinatown", "A", "across Stockton, south leg", "kerb", None, "Jackson St & Stockton St", "wide"),
    ("chinatown", "B", "across Jackson, west leg", "kerb", None, "Jackson St & Grant Ave", "narrow"),
    ("chinatown", "B", "across Jackson, east leg", "kerb", None, "Jackson St & Grant Ave", "narrow"),
    ("chinatown", "B", "across Grant, north leg", "hand", 7.5, "Jackson St & Grant Ave", "narrow"),
    ("chinatown", "B", "across Grant, south leg", "hand", 8.0, "Jackson St & Grant Ave", "narrow"),
    ("brake_lights", "A", "across Gough, first leg", "paint", None, "Gough St & (unidentified)", "wide"),
    ("brake_lights", "A", "across Gough, second leg", "kerb", None, "Gough St & (unidentified)", "wide"),
    ("brake_lights", "A", "across cross street, left leg", "kerb", None, "Gough St & (unidentified)", "narrow"),
    ("brake_lights", "B", "across cross street, right leg", "paint", None, "Gough St & (unidentified), next block", "wide"),
    ("embarcadero", "A", "across one carriageway to the median", "paint", None, "The Embarcadero (one carriageway)", "wide"),
    ("embarcadero", "B", "across one carriageway to the median", "paint", None, "The Embarcadero (one carriageway)", "wide"),
    ("traffic_cops", "A", "across main street", "kerb", None, "Traffic-cop intersection (location unknown)", "wide"),
    ("traffic_cops", "A", "across cross street, right leg", "kerb", None, "Traffic-cop intersection (location unknown)", "wide"),
    ("traffic_cops", "A", "across cross street, left leg", "paint", None, "Traffic-cop intersection (location unknown)", "narrow"),
]
METHOD = {
    "kerb": ("kerb line by height (gutter to gutter) along the crosswalk", 0.5),
    "paint": ("crosswalk paint length (lower bound; kerb not found at both ends)", 1.0),
    "hand": ("read by hand from the height profile along the sidewalk line (faint two-line paint)", 0.75),
}

rows = []
for recording, site, crossing, how, value, junction, group in CHOSEN:
    line = lines[(recording, site, crossing)]
    if how == "kerb":
        length = line["kerb_to_kerb_m"]
    elif how == "paint":
        length = line["paint_length_m"]
    else:
        length = value
    text, plus_minus = METHOD[how]
    rows.append({
        "source": f"Rev8 car drive: {recording}",
        "recording": recording,
        "site": site,
        "junction": junction,
        "crossing": crossing,
        "width_group": group,
        "crossing_m": round(length, 2),
        "plus_minus_m": plus_minus,
        "method": text,
        "paint_length_m": line["paint_length_m"],
        "design_walker_1_07_s": round(length / DESIGN, 1),
        "slow_walker_0_9_s": round(length / SLOW, 1),
        "older_woman_mean_0_8_s": round(length / OLDER_MEAN_WOMEN, 1),
        "sf_flashing_dont_walk_rule_s": round(length / SF_RULE, 1),
        "mutcd_min_walk_plus_clearance_s": round(max(7.0 + length / DESIGN, (length + RAMP_TOP_EXTRA_M) / SF_RULE), 1),
        "note": line["note"],
    })
json.dump(rows, open(f"{work}/car_final.json", "w"), indent=1)
for row in rows:
    print(row["junction"][:28], row["crossing"][:30], row["crossing_m"], row["slow_walker_0_9_s"], row["sf_flashing_dont_walk_rule_s"])
