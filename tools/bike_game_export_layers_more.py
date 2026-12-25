"""Point layers for the extra bike game blocks (out/streets/game_more/), same format as bike_game_export_layers.py
(FORMAT.md): layers<N>.png per block of bike_game_export_more.MORE, numbered after the first six, and layers.json with
the six entries copied unchanged from out/streets/game_layers/layers.json. Works for any drive: Pacific Heights
(dual return) or a colour clip (single return + RGB planes, e.g. the Gough St brake-lights clip).
Run:  python tools/bike_game_export_layers_more.py [level ...]
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import bike_game_export_layers as bgl  # noqa: E402
import bike_game_export_more as bgm  # noqa: E402
import street_network as sn  # noqa: E402
from settings import DATA_DIR

ROOT = DATA_DIR
OUT = ROOT / "out" / "streets"
MORE_DIR = OUT / "game_more"
OSF = {"pacific": bgl.PACIFIC_OSF,
       "chinatown": bgl.CHINATOWN_OSF,
       "brake_lights": ROOT / "out" / "brake_lights" / "brake_lights_slam.osf"}
MAX_POINTS = {"pacific": 600_000, "chinatown": 480_000, "brake_lights": 480_000}
NIR_FULL = {"pacific": 700.0, "chinatown": 6000.0, "brake_lights": 24000.0}   # brake_lights: same median byte as Chinatown
MAX_BYTES = 4_100_000
POINT_STEP = 0.93        # a block over MAX_BYTES is exported again with this share of the points


def main():
    MORE_DIR.mkdir(parents=True, exist_ok=True)
    only = [int(a) for a in sys.argv[1:]]
    blocks = {b["id"]: b for b in json.loads((OUT / "blocks.json").read_text())}
    cars = pd.read_csv(OUT / "parked_vehicles.csv")
    index_file = MORE_DIR / "layers.json"
    if index_file.exists():
        meta = json.loads(index_file.read_text())
    else:
        meta = json.loads((OUT / "game_layers" / "layers.json").read_text())
    for offset, (block_id, street, from_st, to_st, crop, one_way) in enumerate(bgm.MORE):
        number = bgm.FIRST + offset
        if only and number not in only:
            continue
        started = time.time()
        block = blocks[block_id]
        drive = block["drive"]
        name = bgm.level_name(street, from_st, to_st, one_way)
        saved = np.load(OUT / "blocks" / f"{block_id}.npz")
        length = float(saved["station"][-1] + 0.125)
        s0, s1 = crop if crop else (0.0, length)
        voxels = scan_block(block)
        full = bgl.street_points(block, voxels, (s0, s1), cars, saved)
        file = f"layers{number}.png"
        cap = MAX_POINTS[drive]
        while True:
            part = thin(full, number, cap)
            payload, planes = pack(part, s0, drive)
            bgl.bge.write_png(MORE_DIR / file, payload)
            size = (MORE_DIR / file).stat().st_size
            if size <= MAX_BYTES:
                break
            print(f"    {size / 1e6:.2f} MB with {cap:,} points, trying fewer", flush=True)
            cap = int(cap * POINT_STEP)
        meta["levels"][str(number)] = {"name": name, "file": file, "points": int(len(part["s"])), "length": round(s1 - s0, 2),
                                       "planes": planes, "bytes": size}
        print(f"level {number} {name}: {len(part['s']):,} points, {size / 1e6:.2f} MB, "
              f"moving {int(part['moving'].sum()):,}, behind {int(part['behind'].sum()):,}, {time.time() - started:.0f} s", flush=True)
        bgl.describe(part)
        meta["nir_full"] = NIR_FULL
        index_file.write_text(json.dumps(meta, indent=1))


def scan_block(block):
    """bike_game_export_layers.scan_block with the recording picked by drive."""
    drive = block["drive"]
    if drive == "pacific":
        times = np.load(sn.TREES_CACHE / "pacific_path.npy")[:, 3]
        low = max(int(np.searchsorted(times, block["t"][0])) - bgl.FRAME_MARGIN, 0)
        high = min(int(np.searchsorted(times, block["t"][1])) + bgl.FRAME_MARGIN, len(times))
        frames = np.arange(low, high)
    else:
        from ouster.sdk import open_source
        frames = np.arange(len(open_source(str(OSF[drive]))))
    chunks = [c.tolist() for c in np.array_split(frames, max(1, len(frames) // bgl.CHUNK_FRAMES))]
    with Pool(bgl.WORKERS, initializer=bgl.scan_init, initargs=(str(OSF[drive]), drive)) as pool:
        results = pool.map(bgl.scan_worker, chunks)
    keys = np.concatenate([r[0] for r in results])
    sums = np.concatenate([r[1] for r in results])
    unique, inverse = np.unique(keys, return_inverse=True)
    total = np.zeros((len(unique), sums.shape[1]), np.float64)
    for column in range(sums.shape[1]):
        total[:, column] = np.bincount(inverse, weights=sums[:, column], minlength=len(unique))
    xyz = sn.occ_centres_at(unique, bgl.VOXEL_M)
    if drive == "pacific":
        georef = json.loads((sn.TREES_CACHE / "pacific_georef.json").read_text())
        xyz = xyz @ np.array(georef["level"]).T
        xyz[:, :2] = xyz[:, :2] @ np.array(georef["rotation"]).T + np.array(georef["shift"])
        xyz = sn.apply_icp(xyz)
    else:
        xyz = sn.to_enu_frame(xyz, json.loads((sn.CACHE / f"{drive}_georef.json").read_text()))
    out = {"xyz": xyz}
    for column, name in enumerate(bgl.COLUMNS):
        out[name] = total[:, column]
    print(f"  {block['id']}: {len(frames)} frames, {len(keys):,} chunk voxels, {len(unique):,} voxels", flush=True)
    return out


def thin(part, number, cap):
    """bike_game_export_layers.thin with the point cap given."""
    order = np.argsort(-part["n"], kind="stable")
    part = {k: v[order] for k, v in part.items()}
    cells = np.floor(np.stack([part["s"], part["d"], part["z"]], axis=1) / bgl.THIN_M).astype(np.int64)
    _, first = np.unique(cells, axis=0, return_index=True)
    part = {k: v[first] for k, v in part.items()}
    print(f"    {len(part['s']):,} points after {bgl.THIN_M} m thinning", flush=True)
    if len(part["s"]) > cap:
        pick = np.random.default_rng(number).choice(len(part["s"]), cap, replace=False)
        part = {k: v[pick] for k, v in part.items()}
    part["normal"] = bgl.normals(part)
    order = np.lexsort((part["z"], part["d"], np.floor(part["s"] / 2.0)))
    return {k: v[order] for k, v in part.items()}


def pack(part, s0, drive):
    """bike_game_export_layers.pack with the near-IR scale of the block's drive."""
    cm = np.stack([np.round((part["s"] - s0) * 100), np.round(part["d"] * 100), np.round(part["z"] * 100)]).astype(np.int16)
    flags = part["kind"].astype(np.uint8) | (part["moving"].astype(np.uint8) * bgl.MOVING_BIT) | (part["behind"].astype(np.uint8) * bgl.BEHIND_BIT)
    planes = [bgl.byte(part["refl"]), bgl.byte(255 * np.sqrt(np.clip(part["nir"] / NIR_FULL[drive], 0, 1))), bgl.byte(255 * part["through"]), flags,
              bgl.octahedral(part["normal"])]
    names = list(bgl.PLANES)
    if "rgb" in part:
        rgb = np.clip(part["rgb"] * 1.08, 0, 1) * 255
        planes += [bgl.byte(rgb[:, 0]), bgl.byte(rgb[:, 1]), bgl.byte(rgb[:, 2])]
        names += bgl.RGB_PLANES
    return cm.tobytes() + np.stack(planes).tobytes(), names


if __name__ == "__main__":
    main()
