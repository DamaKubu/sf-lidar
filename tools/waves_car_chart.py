import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

LINES = [("lead_rear_s", "car ahead (rear bumper)", "#f47230"), ("ego_s", "recording car (sensor)", "#257de0"), ("follow_front_s", "car behind (front bumper)", "#00b894")]


def main():
    series = pd.read_csv(sys.argv[1])
    name = sys.argv[2]
    start = float(sys.argv[3])
    end = float(sys.argv[4])
    title = sys.argv[6]
    part = series[(series.recording == name) & (series.t >= start) & (series.t <= end)]
    fig, axis = plt.subplots(figsize=(9, 5.2), dpi=130)
    for column, label, colour in LINES:
        axis.plot(part.t, part[column], color=colour, lw=2)
        last = part[["t", column]].dropna().iloc[-1]
        axis.text(last.t + 0.3, last[column], label, color="#191919", fontsize=8, va="center")
    axis.set_xlabel("time (s)")
    axis.set_ylabel("distance along our path (m)")
    axis.set_title(title, fontsize=10, loc="left")
    axis.grid(color="#efefef")
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.set_xlim(start, end + (end - start) * 0.3)
    fig.text(0.01, 0.01, "Ouster public sample data (OS1 Max RGB, Rev8). Gaps from lidar points in a 2 m corridor along our driven path; SLAM poses.", fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(sys.argv[5])


if __name__ == "__main__":
    main()
