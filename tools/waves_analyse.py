import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FRONT_OFFSET_M = 2.4
REAR_OFFSET_M = 2.4
OFFSET_UNCERTAINTY_M = 0.5
SMOOTH_S = 0.6
JUMP_M = 2.0
BRIDGE_FRAMES = 5
EDGE_TRIM = 2
MIN_POINTS = 30
LEAD_MAX_M = 45.0
FOLLOW_MIN_MPS = 3.0
FOLLOW_REL_MPS = 1.5
STOP_MPS = 0.3
MOVE_MPS = 1.0
BRAKE_MPS2 = -1.0
EVENT_WINDOW_S = 5.0
LAG_MAX_S = 3.0
FREE_GAP_M = 50.0


def main():
    in_dir = Path(sys.argv[1])
    ego_dir = Path(sys.argv[2])
    out_dir = Path(sys.argv[3])
    summary = {}
    series_rows = []
    event_rows = []
    for name in sys.argv[4:]:
        frame = build_series(in_dir / (name + "_gaps.csv"), ego_dir / name / "ego_speed.csv")
        frame.insert(0, "recording", name)
        series_rows.append(frame)
        summary[name] = summarise(frame)
        event_rows.extend(braking_events(frame, name))
        event_rows.extend(startup_events(frame, name))
    pd.concat(series_rows).round(3).to_csv(out_dir / "car_follow_series.csv", index=False)
    pd.DataFrame(event_rows).round(2).to_csv(out_dir / "car_events.csv", index=False)
    (out_dir / "car_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(pd.DataFrame(event_rows).round(2).to_string())


def build_series(gap_path, ego_path):
    gaps = pd.read_csv(gap_path)
    ego = pd.read_csv(ego_path)
    count = min(len(gaps), len(ego))
    gaps = gaps.iloc[:count].reset_index(drop=True)
    t = gaps.t.values
    step = float(np.median(np.diff(t)))
    window = max(3, int(round(SMOOTH_S / step)) | 1)
    ego_s = smooth(gaps.ego_s.values, window)
    v_ego = np.gradient(ego_s, t)
    a_ego = np.gradient(smooth(v_ego, window), t)
    lead_s = clean_track(gaps.ego_s.values + gaps.front_gap_m.values, gaps.front_points.values, gaps.front_gap_m.values)
    follow_s = clean_track(gaps.ego_s.values - gaps.rear_gap_m.values, gaps.rear_points.values, gaps.rear_gap_m.values)
    v_lead, a_lead = kinematics(lead_s, t, window)
    v_follow, a_follow = kinematics(follow_s, t, window)
    return pd.DataFrame({
        "t": t, "ego_s": ego_s, "v_ego": v_ego, "a_ego": a_ego,
        "lead_rear_s": lead_s, "v_lead": v_lead, "a_lead": a_lead,
        "follow_front_s": follow_s, "v_follow": v_follow, "a_follow": a_follow,
        "front_gap_bumper_m": gaps.front_gap_m.values - FRONT_OFFSET_M,
        "rear_gap_bumper_m": gaps.rear_gap_m.values - REAR_OFFSET_M,
        "segment_lead": segments(lead_s), "segment_follow": segments(follow_s),
    })


def clean_track(position, points, gap):
    position = position.astype(float).copy()
    bad = (points < MIN_POINTS) | ~np.isfinite(gap) | (gap > LEAD_MAX_M)
    position[bad] = np.nan
    return bridge(position)


def bridge(position):
    series = pd.Series(position)
    filled = series.interpolate(limit=BRIDGE_FRAMES, limit_area="inside")
    before = series.ffill()
    after = series.bfill()
    keep = series.notna() | ((after - before).abs() < JUMP_M)
    return filled.where(keep).values


def segments(position):
    label = np.full(len(position), -1)
    current = -1
    previous = np.nan
    for index, value in enumerate(position):
        if not np.isfinite(value):
            previous = np.nan
            continue
        if not np.isfinite(previous) or abs(value - previous) > JUMP_M:
            current += 1
        label[index] = current
        previous = value
    return label


def kinematics(position, t, window):
    velocity = np.full(len(position), np.nan)
    accel = np.full(len(position), np.nan)
    for label in np.unique(segments(position)):
        if label < 0:
            continue
        members = np.flatnonzero(segments(position) == label)
        if len(members) < window + 2:
            continue
        smoothed = smooth(position[members], window)
        speed = smooth(np.gradient(smoothed, t[members]), window)
        inner = members[EDGE_TRIM:len(members) - EDGE_TRIM]
        velocity[inner] = speed[EDGE_TRIM:len(members) - EDGE_TRIM]
        accel[inner] = np.gradient(smooth(speed, window), t[members])[EDGE_TRIM:len(members) - EDGE_TRIM]
    return velocity, accel


def smooth(values, window):
    series = pd.Series(values)
    return series.rolling(window, center=True, min_periods=1).median().rolling(window, center=True, min_periods=1).mean().values


def summarise(frame):
    result = {"duration_s": round(float(frame.t.iloc[-1] - frame.t.iloc[0]), 1)}
    step = float(np.median(np.diff(frame.t)))
    following = (frame.v_ego > FOLLOW_MIN_MPS) & (np.abs(frame.v_lead - frame.v_ego) < FOLLOW_REL_MPS) & frame.v_lead.notna()
    headway = frame.front_gap_bumper_m[following] / frame.v_ego[following]
    result["following_s"] = round(float(following.sum() * step), 1)
    result["following_lead_segments"] = int(frame.segment_lead[following].nunique())
    if following.sum() > 5:
        result["time_gap_s_median"] = round(float(headway.median()), 2)
        result["time_gap_s_p25_p75"] = [round(float(headway.quantile(0.25)), 2), round(float(headway.quantile(0.75)), 2)]
        result["time_gap_s_offset_range"] = [
            round(float(((frame.front_gap_bumper_m[following] + OFFSET_UNCERTAINTY_M) / frame.v_ego[following]).median()), 2),
            round(float(((frame.front_gap_bumper_m[following] - OFFSET_UNCERTAINTY_M) / frame.v_ego[following]).median()), 2),
        ]
        result["following_speed_kmh_median"] = round(float(frame.v_ego[following].median() * 3.6), 1)
        result["following_gap_m_median"] = round(float(frame.front_gap_bumper_m[following].median()), 1)
    follower = (frame.v_follow > FOLLOW_MIN_MPS) & (np.abs(frame.v_follow - frame.v_ego) < FOLLOW_REL_MPS)
    if follower.sum() > 5:
        follower_headway = frame.rear_gap_bumper_m[follower] / frame.v_follow[follower]
        result["follower_time_gap_s_median"] = round(float(follower_headway.median()), 2)
        result["follower_time_gap_s_p25_p75"] = [round(float(follower_headway.quantile(0.25)), 2), round(float(follower_headway.quantile(0.75)), 2)]
        result["follower_s"] = round(float(follower.sum() * step), 1)
    stopped_front = (np.abs(frame.v_ego) < STOP_MPS) & (np.abs(frame.v_lead) < STOP_MPS)
    stopped_rear = (np.abs(frame.v_ego) < STOP_MPS) & (np.abs(frame.v_follow) < STOP_MPS)
    result["standstill_front_gap_m"] = per_segment(frame, stopped_front, "front_gap_bumper_m", "segment_lead")
    result["standstill_rear_gap_m"] = per_segment(frame, stopped_rear, "rear_gap_bumper_m", "segment_follow")
    free = frame.front_gap_bumper_m.isna() | (frame.front_gap_bumper_m > FREE_GAP_M)
    moving = frame.v_ego > MOVE_MPS
    result["ego_speed_kmh_p50_p85_max"] = [round(float(np.percentile(frame.v_ego[moving], q) * 3.6), 1) for q in (50, 85, 100)] if moving.any() else None
    result["ego_free_speed_kmh_p85"] = round(float(np.percentile(frame.v_ego[moving & free], 85) * 3.6), 1) if (moving & free).sum() > 10 else None
    result["ego_accel_mps2_p95"] = round(float(np.nanpercentile(frame.a_ego[moving], 95)), 2) if moving.any() else None
    result["ego_decel_mps2_p05"] = round(float(np.nanpercentile(frame.a_ego[moving], 5)), 2) if moving.any() else None
    result["lead_decel_mps2_p05"] = round(float(np.nanpercentile(frame.a_lead.dropna(), 5)), 2) if frame.a_lead.notna().sum() > 10 else None
    return result


def per_segment(frame, mask, column, segment_column):
    values = []
    speed_column = "v_lead" if segment_column == "segment_lead" else "v_follow"
    for label, group in frame[mask].groupby(segment_column):
        if label < 0 or len(group) < 5:
            continue
        whole = frame[frame[segment_column] == label]
        if whole[speed_column].max() < MOVE_MPS:
            continue
        values.append(round(float(group[column].median()), 2))
    return values


def braking_events(frame, name):
    rows = []
    t = frame.t.values
    a_lead = frame.a_lead.values
    candidate = np.flatnonzero(np.nan_to_num(a_lead, nan=0.0) < BRAKE_MPS2)
    used_until = -np.inf
    for index in candidate:
        if t[index] < used_until:
            continue
        window = (t >= t[index] - 1.0) & (t <= t[index] + EVENT_WINDOW_S)
        lead_peak = int(np.nanargmin(np.where(window, a_lead, np.nan)))
        used_until = t[index] + EVENT_WINDOW_S
        same_lead = frame.segment_lead.values[(t >= t[index] - 1.0) & (t <= t[index] + 2.0)]
        if len(np.unique(same_lead)) > 1 or same_lead.min() < 0:
            continue
        row = {"recording": name, "kind": "lead braking", "t_lead": t[lead_peak], "lead_peak_decel": a_lead[lead_peak],
               "lead_speed_before_kmh": speed_at(frame.v_lead, t, t[index] - 1.0)}
        ego_lag, ego_peak = response(t, a_lead, frame.a_ego.values, window)
        row["ego_lag_s"] = ego_lag
        row["ego_peak_decel"] = ego_peak
        row["ego_over_lead"] = ego_peak / a_lead[lead_peak] if np.isfinite(ego_peak) else np.nan
        follow_lag, follow_peak = response(t, frame.a_ego.values, frame.a_follow.values, window)
        row["follower_lag_after_ego_s"] = follow_lag
        row["follower_peak_decel"] = follow_peak
        row["follower_over_ego"] = follow_peak / ego_peak if np.isfinite(follow_peak) and np.isfinite(ego_peak) and ego_peak != 0 else np.nan
        row["min_speed_lead_ego_follower_kmh"] = [min_speed(frame.v_lead, window), min_speed(frame.v_ego, window), min_speed(frame.v_follow, window)]
        rows.append(row)
    return rows


def response(t, driver, responder, window):
    if np.isfinite(responder[window]).sum() < 10 or np.isfinite(driver[window]).sum() < 10:
        return np.nan, np.nan
    step = float(np.median(np.diff(t)))
    lags = np.arange(0, int(LAG_MAX_S / step) + 1)
    base = np.flatnonzero(window)
    best = (np.nan, -np.inf)
    for lag in lags:
        shifted = base + lag
        shifted = shifted[shifted < len(t)]
        first = driver[base[:len(shifted)]]
        second = responder[shifted]
        ok = np.isfinite(first) & np.isfinite(second)
        if ok.sum() < 10 or np.std(first[ok]) == 0 or np.std(second[ok]) == 0:
            continue
        score = np.corrcoef(first[ok], second[ok])[0, 1]
        if score > best[1]:
            best = (lag * step, score)
    later = window.copy()
    later[: base[0]] = False
    peak = float(np.nanmin(np.where(later, responder, np.nan)))
    if best[1] < 0.5:
        return np.nan, peak
    return round(best[0], 2), peak


def startup_events(frame, name):
    rows = []
    t = frame.t.values
    ego_start = starts(frame.v_ego.values, t)
    for start in ego_start:
        lead_start = last_start_before(frame.v_lead.values, t, start, 6.0)
        follow_start = first_start_after(frame.v_follow.values, t, start, 6.0)
        rows.append({"recording": name, "kind": "start from standstill", "t_ego_start": start,
                     "lead_started_before_ego_s": start - lead_start if np.isfinite(lead_start) else np.nan,
                     "follower_started_after_ego_s": follow_start - start if np.isfinite(follow_start) else np.nan,
                     "front_gap_at_stop_m": value_at(frame.front_gap_bumper_m, t, start - 0.3),
                     "rear_gap_at_stop_m": value_at(frame.rear_gap_bumper_m, t, start - 0.3),
                     "ego_accel_first_3s_mps2": ego_accel_after(frame, start)})
    return rows


def starts(velocity, t):
    times = []
    stopped_since = None
    for index in range(len(t)):
        value = velocity[index]
        if not np.isfinite(value):
            stopped_since = None
            continue
        if abs(value) < STOP_MPS:
            if stopped_since is None:
                stopped_since = t[index]
        elif value > MOVE_MPS and stopped_since is not None:
            if t[index] - stopped_since > 1.0:
                times.append(crossing_back(velocity, t, index))
            stopped_since = None
    return times


def crossing_back(velocity, t, index):
    while index > 0 and np.isfinite(velocity[index - 1]) and velocity[index - 1] > 0.5:
        index -= 1
    return float(t[index])


def last_start_before(velocity, t, moment, reach):
    found = [value for value in starts(velocity, t) if moment - reach <= value <= moment + 1.0]
    if not found:
        return np.nan
    return found[-1]


def first_start_after(velocity, t, moment, reach):
    found = [value for value in starts(velocity, t) if moment - 1.0 <= value <= moment + reach]
    if not found:
        return np.nan
    return found[0]


def ego_accel_after(frame, start):
    window = (frame.t >= start) & (frame.t <= start + 3.0)
    if window.sum() < 3:
        return np.nan
    part = frame[window]
    return float((part.v_ego.iloc[-1] - part.v_ego.iloc[0]) / (part.t.iloc[-1] - part.t.iloc[0]))


def speed_at(series, t, moment):
    return float(np.interp(moment, t, series.ffill().bfill().values) * 3.6)


def value_at(series, t, moment):
    index = int(np.argmin(np.abs(t - moment)))
    return float(series.iloc[index])


def min_speed(series, window):
    values = series[window].dropna()
    if len(values) == 0:
        return np.nan
    return round(float(values.min() * 3.6), 1)


if __name__ == "__main__":
    main()
