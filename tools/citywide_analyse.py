import sys, json
import numpy as np, pandas as pd
from scipy import stats
from settings import DATA_DIR

BASE = str(DATA_DIR / "out" / "citywide")
OUT = BASE + "/"
NYEARS = 9
RNG = np.random.default_rng(42)
NBOOT = 1000
JACKSON_CT = list(range(7368000, 7385000, 1000))
GOUGH_ONEWAY = list(range(6310000, 6338000, 1000))
BS_GROUP = {"Neighborhood Residential": "Residential", "Downtown Residential": "Residential", "Residential Throughway": "Throughway", "Commercial Throughway": "Throughway", "Neighborhood Commercial": "Commercial", "Downtown Commercial": "Commercial", "Mixed-use": "Commercial"}
WBINS = [0, 10, 13, 16, 20, 100]
WLAB = ["<10 m", "10-13 m", "13-16 m", "16-20 m", ">=20 m"]

st = pd.read_csv(OUT + "work_segments.csv")
st["dual"] = (st.cnn % 1000 != 0).astype(int)
st["bs_group"] = st.bs_class.map(BS_GROUP).fillna("Other")
st["km_years"] = st.length_m / 1000 * NYEARS
st["vru_rate"] = st.vru_w / st.km_years
st["ped_rate"] = st.ped_w / st.km_years
st["bike_rate"] = st.bike_w / st.km_years
st["vru_ksi_rate"] = st.vru_ksi_w / st.km_years
st["wbin"] = pd.cut(st.kerb_w_m, WBINS, labels=WLAB, right=False)
base = st[(st.layer == "STREETS") & st.classcode.isin([2, 3, 4, 5]) & (st.dual == 0)]
an = base[base.kerb_w_m.notna() & (base.length_m >= 20)].copy()
an["street_type"] = np.where(an.arterial == 1, "Arterial", np.where(an.classcode == 4, "Collector", np.where(an.classcode == 5, "Residential/local", "Other major")))
res = {"n_segments_all_streets": int(len(base)), "n_segments_with_width": int(len(an)), "km_with_width": round(an.length_m.sum() / 1000, 1), "km_all": round(base.length_m.sum() / 1000, 1)}

def cluster_boot(df, fn, nboot=NBOOT):
    groups = df.groupby("streetname").indices
    keys = list(groups.keys())
    vals = []
    for _ in range(nboot):
        pick = RNG.choice(len(keys), len(keys), replace=True)
        idx = np.concatenate([groups[keys[i]] for i in pick])
        vals.append(fn(df.iloc[idx]))
    return np.nanpercentile(vals, [2.5, 97.5])

def spearman(df, x, y):
    return stats.spearmanr(df[x], df[y]).statistic

def rate(df, col):
    return df[col].sum() / df.km_years.sum()

rows = []
for outc in ["vru", "ped", "bike", "vru_ksi"]:
    for name, sub in [("All", an), ("Residential/local (class 5)", an[an.street_type == "Residential/local"]), ("Collector (class 4, non-arterial)", an[an.street_type == "Collector"]), ("Arterial", an[an.street_type == "Arterial"])]:
        r = spearman(sub, "kerb_w_m", outc + "_rate")
        lo, hi = cluster_boot(sub, lambda d: spearman(d, "kerb_w_m", outc + "_rate"), 500)
        rows.append(dict(outcome=outc, stratum=name, n=len(sub), spearman_rho=round(r, 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3)))
corr = pd.DataFrame(rows)
corr.to_csv(OUT + "corr_width_crash.csv", index=False)
print(corr.to_string())

trows = []
for strat in ["All", "Residential/local", "Collector", "Arterial"]:
    sub = an if strat == "All" else an[an.street_type == strat]
    for wb in WLAB:
        s = sub[sub.wbin == wb]
        if len(s) < 15:
            continue
        r = rate(s, "vru_w")
        lo, hi = cluster_boot(s, lambda d: rate(d, "vru_w"), 300)
        trows.append(dict(street_type=strat, width_bin=wb, n_segments=len(s), km=round(s.length_m.sum() / 1000, 1), ped_bike_inj_per_km_yr=round(r, 2), ci_lo=round(lo, 2), ci_hi=round(hi, 2), ped_per_km_yr=round(rate(s, "ped_w"), 2), bike_per_km_yr=round(rate(s, "bike_w"), 2), ksi_per_km_yr=round(rate(s, "vru_ksi_w"), 3), share_bike_lane=round(s.bike_lane.mean(), 2), share_limit_30plus=round((s.speed_limit_mph >= 30).mean(), 2)))
strat = pd.DataFrame(trows)
strat.to_csv(OUT + "strat_width_crash.csv", index=False)
print(strat.to_string())

def poisson_cluster(y, X, offset, clusters, iters=50):
    b = np.zeros(X.shape[1])
    b[0] = np.log(y.sum() / np.exp(offset).sum())
    for _ in range(iters):
        eta = X @ b + offset
        mu = np.exp(eta)
        z = eta - offset + (y - mu) / mu
        W = mu
        XtW = X.T * W
        bn = np.linalg.solve(XtW @ X, XtW @ z)
        if np.max(np.abs(bn - b)) < 1e-9:
            b = bn
            break
        b = bn
    mu = np.exp(X @ b + offset)
    bread = np.linalg.inv((X.T * mu) @ X)
    sc = X * (y - mu)[:, None]
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g, idx in pd.Series(range(len(y))).groupby(clusters).groups.items():
        s = sc[list(idx)].sum(0)
        meat += np.outer(s, s)
    V = bread @ meat @ bread
    return b, np.sqrt(np.diag(V))

def design(df, spec):
    cols = {"const": np.ones(len(df))}
    cols["width_per_3m"] = df.kerb_w_m.values / 3.0
    if spec >= 2:
        for c in [2, 3, 4]:
            cols[f"classcode_{c}"] = (df.classcode == c).astype(float).values
        cols["arterial"] = df.arterial.astype(float).values
        for g in ["Throughway", "Commercial", "Other"]:
            cols[f"bs_{g}"] = (df.bs_group == g).astype(float).values
        cols["oneway"] = (df.oneway != "B").astype(float).values
        cols["bike_lane_II_IV_I"] = df.bike_lane.astype(float).values
        cols["bike_route_III"] = (df.bike_rank == 1).astype(float).values
        cols["limit_30plus"] = (df.speed_limit_mph >= 30).astype(float).values
    if spec >= 3:
        for nh in sorted(df.nhood.dropna().unique())[1:]:
            cols["nh_" + nh] = (df.nhood == nh).astype(float).values
    X = np.column_stack(list(cols.values()))
    keep = X.std(0) > 0
    keep[0] = True
    names = [n for n, k in zip(cols.keys(), keep) if k]
    return X[:, keep], names

mrows = []
for outc in ["vru_w", "ped_w", "bike_w", "vru_ksi_w"]:
    for spec, label in [(1, "width only"), (2, "+ street class, arterial, Better Streets type, one-way, bike facility, 30+ mph limit"), (3, "+ neighbourhood fixed effects")]:
        X, names = design(an, spec)
        b, se = poisson_cluster(an[outc].values, X, np.log(an.km_years.values), an.streetname.values)
        i = names.index("width_per_3m")
        rr = np.exp(b[i]); lo = np.exp(b[i] - 1.96 * se[i]); hi = np.exp(b[i] + 1.96 * se[i])
        mrows.append(dict(outcome=outc.replace("_w", ""), model=label, rate_ratio_per_3m_wider=round(rr, 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3), n=len(an)))
        if outc == "vru_w" and spec == 2:
            full = pd.DataFrame(dict(term=names, rate_ratio=np.round(np.exp(b), 3), ci_lo=np.round(np.exp(b - 1.96 * se), 3), ci_hi=np.round(np.exp(b + 1.96 * se), 3)))
            full.to_csv(OUT + "model_ped_bike_full_terms.csv", index=False)
mod = pd.DataFrame(mrows)
mod.to_csv(OUT + "model_width_crash.csv", index=False)
print(mod.to_string())

sv = an[an.survey_speed_avg_mph.notna()].copy()
loc = sv.groupby(["streetname", "survey_speed_avg_mph", "survey_limit_mph"]).agg(kerb_w_m=("kerb_w_m", "median"), row_w_m=("row_w_m", "median"), arterial=("arterial", "max"), classcode=("classcode", "min"), oneway=("oneway", "first"), n_seg=("cnn", "size")).reset_index()
loc["speed_kmh"] = loc.survey_speed_avg_mph * 1.609
loc.to_csv(OUT + "speed_survey_locations.csv", index=False)
def ols(df, cols):
    X = np.column_stack([np.ones(len(df))] + [df[c].values.astype(float) for c in cols])
    return np.linalg.lstsq(X, df.speed_kmh.values, rcond=None)[0]
loc["limit30"] = (loc.survey_limit_mph >= 30).astype(float)
loc["w3"] = loc.kerb_w_m / 3
sp = []
rho = stats.spearmanr(loc.kerb_w_m, loc.speed_kmh).statistic
bs = []
bsb = []; bsb2 = []
for _ in range(2000):
    s = loc.iloc[RNG.integers(0, len(loc), len(loc))]
    bs.append(stats.spearmanr(s.kerb_w_m, s.speed_kmh).statistic)
    bsb.append(ols(s, ["w3"])[1])
    bsb2.append(ols(s, ["w3", "limit30", "arterial"])[1])
sp.append(dict(test="Spearman rho, kerb width vs mean measured speed", n_locations=len(loc), estimate=round(rho, 3), ci_lo=round(np.percentile(bs, 2.5), 3), ci_hi=round(np.percentile(bs, 97.5), 3)))
sp.append(dict(test="OLS slope, km/h per 3 m wider (no controls)", n_locations=len(loc), estimate=round(ols(loc, ["w3"])[1], 2), ci_lo=round(np.percentile(bsb, 2.5), 2), ci_hi=round(np.percentile(bsb, 97.5), 2)))
sp.append(dict(test="OLS slope, km/h per 3 m wider (+ posted limit 30+, arterial)", n_locations=len(loc), estimate=round(ols(loc, ["w3", "limit30", "arterial"])[1], 2), ci_lo=round(np.percentile(bsb2, 2.5), 2), ci_hi=round(np.percentile(bsb2, 97.5), 2)))
for lim in sorted(loc.survey_limit_mph.unique()):
    s = loc[loc.survey_limit_mph == lim]
    if len(s) >= 15:
        r = stats.spearmanr(s.kerb_w_m, s.speed_kmh).statistic
        b2 = []
        for _ in range(2000):
            q = s.iloc[RNG.integers(0, len(s), len(s))]
            b2.append(stats.spearmanr(q.kerb_w_m, q.speed_kmh).statistic)
        sp.append(dict(test=(f"Spearman rho within posted {int(lim)} mph" if lim > 0 else "Spearman rho, survey rows with no limit recorded"), n_locations=len(s), estimate=round(r, 3), ci_lo=round(np.nanpercentile(b2, 2.5), 3), ci_hi=round(np.nanpercentile(b2, 97.5), 3)))
spd = pd.DataFrame(sp)
spd.to_csv(OUT + "speed_vs_width.csv", index=False)
print(spd.to_string())
lim_tab = base[base.kerb_w_m.notna()].groupby(pd.cut(base.kerb_w_m, WBINS, labels=WLAB, right=False), observed=True).agg(n=("cnn", "size"), median_limit_mph=("speed_limit_mph", "median"), share_30plus=("speed_limit_mph", lambda v: round((v >= 30).mean(), 3)), share_arterial=("arterial", "mean"), share_bike_lane=("bike_lane", "mean")).round(3)
lim_tab.to_csv(OUT + "width_bins_limits.csv")
print(lim_tab)
print(loc.groupby(pd.cut(loc.kerb_w_m, WBINS, labels=WLAB, right=False), observed=True).speed_kmh.describe().round(1))

ramps = pd.read_csv(BASE + "/raw/curb_ramps/data.csv", low_memory=False)
ramps = ramps[ramps.positiononreturn.isin(["Left", "Right", "Center"])]
nodes = {}
for r in base.itertuples():
    for n in (r.f_node, r.t_node):
        d = nodes.setdefault(n, dict(art=0, mincls=9, maxw=np.nan, streets=set()))
        d["art"] = max(d["art"], r.arterial)
        d["mincls"] = min(d["mincls"], r.classcode)
        if not np.isnan(r.kerb_w_m):
            d["maxw"] = r.kerb_w_m if np.isnan(d["maxw"]) else max(d["maxw"], r.kerb_w_m)
        d["streets"].add(r.streetname)
nd = pd.DataFrame([dict(node=k, art=v["art"], mincls=v["mincls"], maxw=v["maxw"], streets="|".join(sorted(map(str, v["streets"])))) for k, v in nodes.items()])
rp = ramps.merge(nd, left_on="cnn", right_on="node", how="inner")
rp["int_type"] = np.where(rp.art == 1, "Touches an arterial", np.where(rp.mincls <= 4, "Collector (no arterial)", "Residential/local only"))
rp["wbin"] = pd.cut(rp.maxw, WBINS, labels=WLAB, right=False)
rrows = []
for key in ["int_type", "wbin"]:
    for k, s in rp.groupby(key, observed=True):
        share = s.crexist.mean()
        g = s.groupby("cnn").crexist.agg(["sum", "size"]).values
        bs = []
        for _ in range(1000):
            q = g[RNG.integers(0, len(g), len(g))]
            bs.append(q[:, 0].sum() / q[:, 1].sum())
        rrows.append(dict(grouping=key.replace("int_type", "intersection type").replace("wbin", "widest street at corner"), group=k, n_corner_locations=len(s), n_intersections=s.cnn.nunique(), share_with_ramp=round(share, 3), ci_lo=round(np.percentile(bs, 2.5), 3), ci_hi=round(np.percentile(bs, 97.5), 3)))
rp2 = rp[~rp.crpossible.astype(str).str.startswith("N")]
for k, s2 in rp2.groupby("int_type"):
    g = s2.groupby("cnn").crexist.agg(["sum", "size"]).values
    bs = []
    for _ in range(1000):
        q = g[RNG.integers(0, len(g), len(g))]
        bs.append(q[:, 0].sum() / q[:, 1].sum())
    rrows.append(dict(grouping="intersection type, excluding locations coded ramp not possible (crpossible N)", group=k, n_corner_locations=len(s2), n_intersections=s2.cnn.nunique(), share_with_ramp=round(s2.crexist.mean(), 3), ci_lo=round(np.percentile(bs, 2.5), 3), ci_hi=round(np.percentile(bs, 97.5), 3)))
rr = pd.DataFrame(rrows)
rr.to_csv(OUT + "curb_ramps_by_street_type.csv", index=False)
print(rr.to_string())
res["ramp_locations_matched"] = int(len(rp)); res["ramp_share_all"] = round(rp.crexist.mean(), 3)

def our(name, sel, lidar_w):
    s = st[sel]
    nodes_s = set(s.f_node) | set(s.t_node)
    rsub = rp[rp.cnn.isin(nodes_s)]
    d = dict(street=name, n_segments=len(s), km=round(s.length_m.sum() / 1000, 2), lidar_kerb_w_m=lidar_w, datasf_kerb_w_m_median=round(s.kerb_w_m.median(), 1) if s.kerb_w_m.notna().any() else np.nan, datasf_row_w_m_median=round(s.row_w_m.median(), 1), width_pctile_citywide_lidar=round(stats.percentileofscore(an.kerb_w_m, lidar_w), 0), posted_limit_mph=s.speed_limit_mph.median(), arterial_share=round(s.arterial.mean(), 2), hin2024_share=round(s.hin2024.mean(), 2), bike_facility=",".join(sorted(map(str, s.bike_rank.unique()))), ped_bike_inj_per_km_yr=round(s.vru_w.sum() / s.km_years.sum(), 2), rate_ci_lo=round(stats.chi2.ppf(0.025, 2 * s.vru_w.sum()) / 2 / s.km_years.sum(), 2), rate_ci_hi=round(stats.chi2.ppf(0.975, 2 * s.vru_w.sum() + 2) / 2 / s.km_years.sum(), 2), ped_inj=round(s.ped_w.sum(), 1), bike_inj=round(s.bike_w.sum(), 1), ksi=round(s.vru_ksi_w.sum(), 1), survey_speed_kmh=round(s.survey_speed_avg_mph.median() * 1.609, 1) if s.survey_speed_avg_mph.notna().any() else np.nan, ramp_locations=len(rsub), ramp_share=round(rsub.crexist.mean(), 2) if len(rsub) else np.nan)
    allrates = an.vru_rate.values
    d["rate_pctile_vs_blocks_lenweighted"] = round(100 * an.loc[an.vru_rate <= d["ped_bike_inj_per_km_yr"], "length_m"].sum() / an.length_m.sum(), 0)
    return d
ours = pd.DataFrame([
    our("Jackson St, Chinatown (Kearny-Powell, one-way)", st.cnn.isin(JACKSON_CT), 9.9),
    our("Gough St, one-way section (Market-Sacramento)", st.cnn.isin(GOUGH_ONEWAY), 17.0),
    our("The Embarcadero (whole, divided)", st.streetname == "THE EMBARCADERO", 14.8),
])
ours.to_csv(OUT + "our_streets_citywide.csv", index=False)
print(ours.T.to_string())
res["width_pctiles_citywide_m"] = {p: round(float(np.percentile(an.kerb_w_m, p)), 1) for p in [10, 25, 50, 75, 90]}
res["citywide_ped_bike_rate_per_km_yr"] = round(rate(an, "vru_w"), 2)
res["validation_jackson_ct_datasf_vs_lidar"] = [round(st[st.cnn.isin(JACKSON_CT)].kerb_w_m.median(), 2), 9.9]
res["validation_gough_oneway_datasf_vs_lidar"] = [round(st[st.cnn.isin(GOUGH_ONEWAY)].kerb_w_m.median(), 2), 17.0]
json.dump(res, open(OUT + "summary.json", "w"), indent=1)
print(res)
an.to_csv(OUT + "segments_analysis.csv", index=False, columns=["cnn", "streetname", "nhood", "classcode", "arterial", "street_type", "bs_class", "oneway", "length_m", "row_w_m", "kerb_w_m", "speed_limit_mph", "bike_rank", "hin2024", "ped_w", "bike_w", "vru_w", "vru_ksi_w", "vru_rate", "survey_speed_avg_mph", "lat", "lon"])
