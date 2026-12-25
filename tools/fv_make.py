"""Final video: renders shots with a pool of workers. fv_make.py stills <scale> name[:share,share] ... | video <scale> <workers> name ..."""
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import imageio_ffmpeg
from settings import DATA_DIR

ROOT = DATA_DIR
HERE = ROOT / "out" / "final_video"
FPS = 30
FADE_S = 0.36
W, H = 1920, 1080


def init(scale):
    cv2.setNumThreads(1)
    import fv_shots
    fv_shots.QUALITY["scale"] = scale


def draw(job):
    name, now = job
    import fv_shots
    _, start, _, f = next(s for s in fv_shots.spans() if s[0] == name)
    return name, now, f(now - start, now)


def frames(name):
    import fv_shots
    _, a, b, _ = next(s for s in fv_shots.spans() if s[0] == name)
    first, last = round((a - FADE_S / 2) * FPS), round((b + FADE_S / 2) * FPS)
    return [(name, k / FPS) for k in range(first, last)]


def main():
    mode, scale = sys.argv[1], float(sys.argv[2])
    if mode == "stills":
        (HERE / "stills").mkdir(exist_ok=True)
        jobs = []
        for item in sys.argv[3:]:
            name, _, shares = item.partition(":")
            list_ = frames(name)
            jobs += [list_[int(float(x) * (len(list_) - 1))] for x in (shares or "0.5").split(",")]
        with Pool(min(12, len(jobs)), initializer=init, initargs=(scale,)) as pool:
            for name, now, image in pool.imap(draw, jobs, chunksize=1):
                cv2.imwrite(str(HERE / "stills" / f"{name}_{now:06.2f}.jpg"), image[..., ::-1], [1, 92])
                print(name, f"{now:.2f}", flush=True)
        return
    workers, names = int(sys.argv[3]), sys.argv[4:]
    out = HERE / ("shots" if scale >= 1 else "draft")
    out.mkdir(exist_ok=True)
    size = (W, H) if scale >= 1 else (960, 540)
    with Pool(workers, initializer=init, initargs=(scale,)) as pool:
        for name in names:
            started = time.time()
            encoder = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(FPS), "-i", "-",
                                        "-c:v", "libx264", "-preset", "medium", "-crf", "13", "-pix_fmt", "yuv420p", str(out / f"{name}.mp4")], stdin=subprocess.PIPE)
            jobs = frames(name)
            for _, _, image in pool.imap(draw, jobs, chunksize=2):
                encoder.stdin.write((image if scale >= 1 else cv2.resize(image, size, interpolation=cv2.INTER_AREA)).tobytes())
            encoder.stdin.close()
            encoder.wait()
            print(name, len(jobs), "frames", f"{time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
