"""Keeps the drone crossings that roughly agree with the city's width for the same street: from 5 m narrower to 3.5 m wider.
Two windows at the edge of the map are dropped first. Writes drone_kerb_checked.csv with a qa_pass column."""
import numpy as np
import pandas as pd

from settings import DATA_DIR

FOLDER = DATA_DIR / "out" / "crossings" / "drone"
SEGMENTS = DATA_DIR / "out" / "citywide" / "work_segments.csv"
DROPPED_WINDOWS = [0, 21]
DIFFERENCE_M = (-5, 3.5)


def main():
    crossings = pd.read_csv(FOLDER / "drone_kerb_crossings.csv")
    crossings = crossings[~crossings.window.isin(DROPPED_WINDOWS)].copy()
    segments = pd.read_csv(SEGMENTS)
    crossings["datasf_kerb_w_m"] = [city_width(segments, row) for row in crossings.itertuples()]
    crossings["diff"] = crossings.crossing_m - crossings.datasf_kerb_w_m
    crossings["qa_pass"] = crossings["diff"].between(*DIFFERENCE_M)
    crossings.to_csv(FOLDER / "drone_kerb_checked.csv", index=False)
    print(len(crossings), "measured,", int(crossings.qa_pass.sum()), "kept")


def city_width(segments, row):
    here = segments[((segments.f_node == row.cnn) | (segments.t_node == row.cnn)) & (segments.streetname == row.street_crossed)]
    if len(here) == 0:
        return np.nan
    return here.kerb_w_m.median()


if __name__ == "__main__":
    main()
