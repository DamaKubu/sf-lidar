import shutil
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import parking_room
from settings import DATA_DIR

PARK = DATA_DIR / "out" / "parking"
GOUGH = {
    "left": [(50.5, 55.5), (58, 63), (63.5, 69.5), (69.5, 74.5), (92, 97), (98.5, 103.5), (105, 110), (111.5, 116.5),
             (156.5, 161.5), (164, 168.5), (169.5, 173.5), (175, 180), (181.5, 186), (187, 192), (194, 199), (200, 205), (210.5, 215), (217, 224)],
    "right": [(47, 52), (54, 59), (66, 71), (72, 77), (81.5, 86.5), (86.5, 91.5), (92.5, 97), (97.5, 102.5), (103.5, 108), (110, 115), (116, 120.5),
              (150.5, 154), (155.5, 160), (161, 166), (166.5, 171.5), (172, 178), (180, 185.5), (186, 192.5), (193, 198.5), (200.5, 205), (207.5, 212.5), (213, 218), (219, 224.5)],
}
GOUGH_INNER = {"left": 4.75, "right": 6.2}
GOUGH_EXTRA_ZONES = [(121.0, 150.0), (225.0, 230.0)]
EMB = {"left": [], "right": [(6.7, 11.3), (12.6, 16.7), (19.3, 23.9), (24.9, 30.6)]}
EMB_INNER = {"left": 0.0, "right": 7.85}

def apply(name, spans, inner_by_side, extra_zones, tag, depth_cap=None):
    source = PARK / (name + "_full")
    target = PARK / (name + tag)
    target.mkdir(exist_ok=True)
    stations = pd.read_csv(source / "stations.csv")
    for low, high in extra_zones:
        stations.loc[(stations["s"] >= low) & (stations["s"] <= high), "in_zone"] = True
    rows = []
    for side in ("left", "right"):
        stations[side + "_car_inner_m"] = np.nan
        for low, high in spans[side]:
            inside = (stations["s"] > low) & (stations["s"] < high)
            inner = inner_by_side[side]
            if depth_cap is not None:
                inner = np.maximum(inner, stations.loc[inside, side + "_curb_m"] - depth_cap)
            stations.loc[inside, side + "_car_inner_m"] = inner
            rows.append({"side": side, "s_start": low, "s_end": high, "inner_m": inner_by_side[side], "source": "visual annotation of top-down map"})
    stations.to_csv(target / "stations.csv", index=False)
    pd.DataFrame(rows).to_csv(target / "cars.csv", index=False)

apply("brake_lights", GOUGH, GOUGH_INNER, GOUGH_EXTRA_ZONES, "_final")
apply("brake_lights", GOUGH, GOUGH_INNER, GOUGH_EXTRA_ZONES, "_final_cap25", depth_cap=2.5)
apply("embarcadero", EMB, EMB_INNER, [], "_final")
apply("embarcadero", EMB, EMB_INNER, [], "_final_cap25", depth_cap=2.5)
for tag in ("_final", "_final_cap25"):
    target = PARK / ("chinatown" + tag)
    target.mkdir(exist_ok=True)
    for file in ("stations.csv", "cars.csv"):
        shutil.copy(PARK / "chinatown_v2" / file, target / file)
parking_room.post(["chinatown", "brake_lights", "embarcadero"], "_final")
parking_room.post(["chinatown", "brake_lights", "embarcadero"], "_final_cap25")
