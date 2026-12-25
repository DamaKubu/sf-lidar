import sys, json, math
import numpy as np, pandas as pd
from settings import DATA_DIR

BASE = str(DATA_DIR / "out" / "citywide")
RAW = BASE + "/raw/"
FT = 0.3048
YEARS = list(range(2017, 2026))

def seg_len_m(coords):
    a = np.asarray(coords, float)
    lat0 = math.radians(a[:, 1].mean())
    x = a[:, 0] * 111320 * math.cos(lat0)
    y = a[:, 1] * 110540
    return float(np.hypot(np.diff(x), np.diff(y)).sum()), float(a[:, 1].mean()), float(a[:, 0].mean())

g = json.load(open(RAW + "streets/data.geojson"))
rows = []
for f in g["features"]:
    p = f["properties"]
    geom = f["geometry"]
    if geom is None:
        continue
    if geom["type"] == "LineString":
        L, la, lo = seg_len_m(geom["coordinates"])
    else:
        parts = [seg_len_m(c) for c in geom["coordinates"]]
        L = sum(q[0] for q in parts); la = parts[0][1]; lo = parts[0][2]
    rows.append(dict(cnn=int(float(p["cnn"])), streetname=p["streetname"], classcode=int(float(p["classcode"] or 0)), layer=p["layer"], oneway=p["oneway"], f_node=int(float(p["f_node_cnn"])) if p.get("f_node_cnn") else -1, t_node=int(float(p["t_node_cnn"])) if p.get("t_node_cnn") else -1, nhood=p.get("nhood"), length_m=L, lat=la, lon=lo))
st = pd.DataFrame(rows)

row = pd.read_csv(RAW + "row_polygons_2014/data.csv")
A = row.shape_area.values; P = row.shape_leng.values
disc = P**2 - 16 * A
w = np.where(disc >= 0, (P - np.sqrt(np.clip(disc, 0, None))) / 4, np.nan)
row["row_w_ft"] = w
row = row[(row.row_w_ft > 10) & (row.row_w_ft < 250) & (row.distance == 0) | (row.row_w_ft > 10) & (row.row_w_ft < 250)]
rw = row.groupby("cnn").apply(lambda d: np.average(d.row_w_ft, weights=d.shape_area), include_groups=False).rename("row_w_ft")

sw = pd.read_csv(RAW + "sidewalk_widths_2014/data.csv")
sw = sw[sw.sidewalk_f > 0]
sw["sw_total_ft"] = np.where(sw.side == "Both", 2 * sw.sidewalk_f, sw.sidewalk_f)
swa = sw.groupby("cnn").agg(sw_total_ft=("sw_total_ft", "sum"), n_sw=("side", "size"), bs_class=("class", "first"))
sw_cls = pd.read_csv(RAW + "sidewalk_widths_2014/data.csv").groupby("cnn")["class"].first().rename("bs_class_all")

st = st.merge(rw, left_on="cnn", right_index=True, how="left").merge(swa, left_on="cnn", right_index=True, how="left").merge(sw_cls, left_on="cnn", right_index=True, how="left")
st["bs_class"] = st.bs_class.fillna(st.bs_class_all)
st["row_w_m"] = st.row_w_ft * FT
st["kerb_w_m"] = (st.row_w_ft - st.sw_total_ft) * FT
st.loc[(st.kerb_w_m < 3) | (st.kerb_w_m > 45), "kerb_w_m"] = np.nan

sl = pd.read_csv(RAW + "speed_limits/data.csv")
sl = sl[sl.speedlimit > 0].groupby("cnn").speedlimit.max()
st = st.merge(sl.rename("speed_limit_mph"), left_on="cnn", right_index=True, how="left")
art = set(pd.read_csv(RAW + "arterials/data.csv").cnn.astype(int))
st["arterial"] = st.cnn.isin(art).astype(int)
hin = set(pd.read_csv(RAW + "hin_2024/data.csv").cnn_sgmt_pkey.astype(int))
st["hin2024"] = st.cnn.isin(hin).astype(int)
bk = pd.read_csv(RAW + "bike_network/data.csv").dropna(subset=["cnn"])
bk["cnn"] = bk.cnn.astype(int)
rank = {"CLASS I": 4, "CLASS IV": 3, "CLASS II": 2, "CLASS III": 1}
bk["r"] = bk.facility_t.map(rank).fillna(0)
bkm = bk.groupby("cnn").r.max()
st = st.merge(bkm.rename("bike_rank"), left_on="cnn", right_index=True, how="left")
st["bike_rank"] = st.bike_rank.fillna(0).astype(int)
st["bike_lane"] = (st.bike_rank >= 2).astype(int)
st["bike_any"] = (st.bike_rank >= 1).astype(int)

cr = pd.read_csv(RAW + "crashes_injury/data.csv", low_memory=False)
cr = cr[cr.accident_year.isin(YEARS)].copy()
d = cr.dph_col_grp_description.fillna("")
cr["ped"] = d.str.contains("Pedestrian").astype(int)
cr["bike"] = d.str.contains("Bicycle").astype(int)
cr["ksi"] = cr.collision_severity.isin(["Fatal", "Injury (Severe)"]).astype(int)
cr["all"] = 1
node_segs = {}
for c, fn, tn, nm in zip(st.cnn, st.f_node, st.t_node, st.streetname):
    for n in (fn, tn):
        node_segs.setdefault(n, []).append((c, nm))
assign = []
unassigned = 0
cnnset = set(st.cnn)
for r in cr.itertuples():
    if not pd.isna(r.cnn_sgmt_fkey) and int(r.cnn_sgmt_fkey) in cnnset:
        assign.append((r.unique_id, int(r.cnn_sgmt_fkey), 1.0))
        continue
    if pd.isna(r.cnn_intrsctn_fkey):
        unassigned += 1
        continue
    segs = node_segs.get(int(r.cnn_intrsctn_fkey), [])
    if not segs:
        unassigned += 1
        continue
    prim = str(r.primary_rd).upper().strip()
    match = [c for c, nm in segs if nm and str(nm).upper().strip() == prim]
    if not match:
        match = [c for c, nm in segs]
    for c in match:
        assign.append((r.unique_id, c, 1.0 / len(match)))
asg = pd.DataFrame(assign, columns=["unique_id", "cnn", "wt"]).merge(cr[["unique_id", "ped", "bike", "ksi", "all"]], on="unique_id")
for k in ["ped", "bike", "all"]:
    asg[k + "_w"] = asg[k] * asg.wt
    asg[k + "_ksi_w"] = asg[k] * asg.ksi * asg.wt
agg = asg.groupby("cnn")[["ped_w", "bike_w", "all_w", "ped_ksi_w", "bike_ksi_w"]].sum()
st = st.merge(agg, left_on="cnn", right_index=True, how="left")
for k in ["ped_w", "bike_w", "all_w", "ped_ksi_w", "bike_ksi_w"]:
    st[k] = st[k].fillna(0)
st["vru_w"] = st.ped_w + st.bike_w
st["vru_ksi_w"] = st.ped_ksi_w + st.bike_ksi_w
print("crashes", len(cr), "unassigned", unassigned, "assigned weight", asg.wt.sum())

spd = pd.read_csv(RAW + "speed_compliance_2016/data.csv")
st = st.merge(spd[["cnn", "speed_avg", "speed_limit", "over_pct"]].drop_duplicates("cnn").rename(columns={"speed_avg": "survey_speed_avg_mph", "speed_limit": "survey_limit_mph", "over_pct": "survey_over_pct"}), on="cnn", how="left")
st.to_csv(BASE + "/work_segments.csv", index=False)
print(st.shape, st.kerb_w_m.notna().mean())
