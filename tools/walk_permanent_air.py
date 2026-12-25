"""Permanent clear width, stage 2: was the air above each sidewalk spot ever looked through? -> walk_check/air.npz"""
from multiprocessing import Pool

import numpy as np

import walk_permanent as base
from fv_kit import street

STATION = np.arange(0.125, 307.5, 0.25)
ACROSS = np.arange(3.05, 9.0, 0.1)
HEIGHT = np.arange(0.3, 2.0, 0.2)


def main():
    place = street(base.DRIVE)
    s, side, d, up = np.meshgrid(STATION, [1.0, -1.0], ACROSS, HEIGHT, indexing="ij")
    np.save(base.FOLDER / "air_xyz.npy", place.world(s.ravel(), (side * d).ravel(), up.ravel()).astype(np.float32))
    through = np.zeros(s.size, np.int32)
    with Pool(16, initializer=base.init, initargs=(base.FOLDER / "air_xyz.npy",)) as pool:
        for index in pool.imap_unordered(base.look, range(819), chunksize=4):
            through[index] += 1
    np.savez_compressed(base.FOLDER / "air.npz", through=through.reshape(s.shape), s=STATION, d=ACROSS, up=HEIGHT)
    print("air done", flush=True)


if __name__ == "__main__":
    main()
