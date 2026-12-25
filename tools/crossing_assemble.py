import json
import numpy as np
import pandas as pd
from settings import DATA_DIR

CITY = DATA_DIR / "out" / "citywide"
WORK = DATA_DIR / "out" / "crossings"
DESIGN, SLOW, OLDER, SF_RULE, RAMP_EXTRA = 1.07, 0.9, 0.8, 0.914, 1.83
signals = pd.read_csv(f"{CITY}/raw/traffic_signals/data.csv")
ramps = pd.read_csv(f"{CITY}/raw/curb_ramps/data.csv")
segments = pd.read_csv(f"{CITY}/work_segments.csv")

def signal_info(cnn):
    s = signals[signals.cnn == cnn]
    if len(s) == 0:
        return "no signal in DataSF list", "", ""
    r = s.iloc[0]
    return str(r["type"]), str(r["ped_signal"]) if pd.notna(r["ped_signal"]) else "", "yes" if pd.notna(r["aps"]) else "no"

def ramp_info(cnn):
    r = ramps[ramps.cnn == cnn]
    if len(r) == 0:
        return "", ""
    corners = r.groupby("curbreturnloc").crexist.max()
    return f"{int(r.crexist.sum())}/{len(r)}", f"{int(corners.sum())}/{len(corners)}"

def times(length):
    return {"design_walker_1_07_s": round(length / DESIGN, 1), "slow_walker_0_9_s": round(length / SLOW, 1), "older_woman_mean_0_8_s": round(length / OLDER, 1),
            "sf_flashing_dont_walk_rule_s": round(length / SF_RULE, 1), "mutcd_min_walk_plus_clearance_s": round(max(7.0 + length / DESIGN, (length + RAMP_EXTRA) / SF_RULE), 1)}

rows = []
car_cnn = {"Jackson St & Stockton St": 25027000, "Jackson St & Grant Ave": 25030000}
for r in json.load(open(f"{WORK}/car_final.json")):
    cnn = car_cnn.get(r["junction"])
    sig = signal_info(cnn) if cnn else ("unknown (junction not identified)", "", "")
    rp = ramp_info(cnn) if cnn else ("", "")
    street = r["crossing"].split(",")[0].replace("across ", "")
    rows.append({"source": r["source"], "junction": r["junction"], "street_crossed": street, "crossing": r["crossing"], "crossing_m": r["crossing_m"], "plus_minus_m": r["plus_minus_m"], "method": r["method"],
                 **times(r["crossing_m"]), "signal_datasf": sig[0], "ped_signal_datasf": sig[1], "accessible_ped_signal": sig[2], "ramp_positions_with_ramp": rp[0], "corners_with_any_ramp": rp[1], "note": r["note"]})
d = pd.read_csv(f"{WORK}/drone/drone_kerb_checked.csv")
d = d[d.qa_pass]
for _, r in d.iterrows():
    sig = signal_info(r.cnn)
    rp = ramp_info(r.cnn)
    rows.append({"source": "Rev8 hilltop drone (Pacific Heights)", "junction": r.junction.title(), "street_crossed": r.street_crossed.title(), "crossing": f"across {r.street_crossed.title()}, leg {r.leg}", "crossing_m": r.crossing_m, "plus_minus_m": 1.0,
                 "method": "kerb line in drone reflectivity (asphalt to concrete) on the crosswalk line, 0.2 m grid", **times(r.crossing_m), "signal_datasf": sig[0], "ped_signal_datasf": sig[1], "accessible_ped_signal": sig[2],
                 "ramp_positions_with_ramp": rp[0], "corners_with_any_ramp": rp[1], "note": f"city width estimate {r.datasf_kerb_w_m:.1f} m"})
out = pd.DataFrame(rows)
out["length_group"] = pd.cut(out.crossing_m, [0, 10, 14, 99], labels=["short (<10 m)", "medium (10-14 m)", "long (14 m+)"], right=False)
out.to_csv(f"{WORK}/crossing_times.csv", index=False)
print(len(out))
print(out.groupby("source").crossing_m.describe().round(1).to_string())
print(out.groupby("length_group", observed=True).crossing_m.agg(["count", "median"]).to_string())
dr = out[out.source.str.contains("drone")]
print(dr.signal_datasf.value_counts().to_dict())
print(dr.drop_duplicates("junction").corners_with_any_ramp.value_counts().to_dict())
print(dr.drop_duplicates("junction").ramp_positions_with_ramp.tolist())
