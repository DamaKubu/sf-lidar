"""Final video: sorts each drive's static points along the street, bakes display colour and parked-car ids, splits the moving
points into plain arrays every render worker can share from disk."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from settings import DATA_DIR

ROOT = DATA_DIR
OUT = ROOT / "out"
SCENE = OUT / "final_video" / "scene"
CARS_FROM = {"chinatown": "chinatown_final", "brake_lights": "brake_lights_final", "embarcadero": "embarcadero_final"}


def main():
    for drive in sys.argv[1:]:
        load = lambda n: np.load(SCENE / f"{drive}_static_{n}.npy")
        s = load("s")
        order = np.argsort(s, kind="stable")
        s, d, above, rgb = s[order], load("d")[order], load("above")[order], load("rgb")[order]
        asphalt = np.median(rgb[(np.abs(d) < 2) & (above < 0.1)], axis=0)
        scale = (asphalt.mean() / asphalt) ** 0.9 * 0.10 / asphalt.mean()
        rgb = rgb * scale.astype(np.float32)
        level = rgb @ np.array([0.3, 0.59, 0.11], np.float32)
        rgb *= np.minimum(1, np.where(above > 3, 0.42, 0.9) / np.maximum(level, 1e-4))[:, None].astype(np.float32)
        planar = load("planar")[order]
        level = rgb @ np.array([0.3, 0.59, 0.11], np.float32)
        pale = (rgb.max(axis=1) - rgb.min(axis=1)) < 0.4 * rgb.max(axis=1)
        fringe = pale & (level > 0.13) & (planar < 0.62) & (above > 2.2)
        rgb[fringe] *= (0.07 / level[fringe])[:, None]
        edge = pale & (level > 0.3) & (planar < 0.45) & (above > 0.6) & (above <= 2.2)
        rgb[edge] *= 0.55
        gone = fringe & (above > 4.6)
        car = np.full(len(s), -1, np.int16)
        cars = pd.read_csv(OUT / "parking" / CARS_FROM[drive] / "cars.csv")
        for number, item in cars.iterrows():
            a, b = np.searchsorted(s, [item["s_start"] - 0.35, item["s_end"] + 0.35])
            sign = 1 if item["side"] == "left" else -1
            across = d[a:b] * sign
            inside = (across > item["inner_m"] - 0.25) & (across < item.get("curb_m", item["inner_m"] + 2.2) + 0.25) & (above[a:b] > 0.1) & (above[a:b] < 3.4)
            car[a:b][inside] = number
        arrays = {"s": s, "d": d, "above": above, "rgb": rgb, "car": car, "xyz": load("xyz")[order], "radius": load("radius")[order],
                  "normal": load("normal")[order], "planar": planar}
        arrays = {name: value[~gone] for name, value in arrays.items()}
        for name, value in arrays.items():
            np.save(SCENE / f"{drive}_p_{name}.npy", np.ascontiguousarray(value))
        np.save(SCENE / f"{drive}_p_scale.npy", scale.astype(np.float32))
        live = np.load(SCENE / f"{drive}_live.npz")
        for name in live.files:
            np.save(SCENE / f"{drive}_l_{name}.npy", live[name])
        print(drive, len(s), "car points", int((car >= 0).sum()), "cars", len(cars), flush=True)


if __name__ == "__main__":
    main()
