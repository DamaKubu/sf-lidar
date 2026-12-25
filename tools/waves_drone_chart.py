import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SAME_VEHICLE = {32: 70}
WEST = [43, 68, 70, 97, 34, 82]


def main():
    points = pd.read_csv(sys.argv[1])
    points = points.assign(vehicle=points.track.replace(SAME_VEHICLE))
    fig, axis = plt.subplots(figsize=(9, 5.2), dpi=130)
    for vehicle in WEST:
        group = points[points.vehicle == vehicle].sort_values("t")
        group = group[(group.t < 31) & (group.x > -30) & (group.x < 55)]
        axis.plot(group.t, group.x, color="#257de0", lw=2)
        axis.text(group.t.iloc[-1] + 0.3, group.x.iloc[-1], f"car {vehicle}", color="#191919", fontsize=8, va="center")
    axis.axhline(21, color="#666666", lw=1, ls="--")
    axis.text(0.3, 22.8, "stop line (approx.)", color="#666666", fontsize=8)
    axis.set_xlabel("time in drone hover (s)")
    axis.set_ylabel("position along street, local x (m)\ncars drive downward = toward the intersection and through it")
    axis.set_title("Westbound approach, Broadway & Divisadero: one car leaves the stop line every 4-8 s", fontsize=10, loc="left")
    axis.grid(color="#efefef")
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.set_xlim(0, 33)
    fig.text(0.01, 0.01, "Ouster public sample data (OS1 Max RGB, drone hover). Lidar sees moving cars only: a car standing still for long vanishes until it moves.", fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(sys.argv[2])


if __name__ == "__main__":
    main()
