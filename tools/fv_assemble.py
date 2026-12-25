"""Final video: joins the shots with short dissolves, sets type on the game shots, burns captions, adds the music.
fv_assemble.py <shots folder> <out folder> ; writes final_cut_clean.mp4, final_cut_music.mp4, captions.srt, voiceover.txt, contact_sheet.jpg"""
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

import fv_script
import fv_shots
from fv_kit import INK, H, Type, W, ease
from fv_make import FADE_S, FPS
from settings import DATA_DIR

HERE = DATA_DIR / "out" / "final_video"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
CAPTION_CHARS = 78
LINK_WORDS = {"on", "and", "to", "the", "in", "but", "that", "where"}
FIRST_GOOD = 2   # the browser can hand over an empty first picture
MUSIC_LUFS = -18
DISSOLVES = {"jackson", "end"}   # shots that dissolve in; the rest cut cleanly, so two titles are never printed over each other


def pieces():
    """Captions: each spoken line cut into one-row pieces at the nearest pause."""
    out = []
    for _, a, b, line in fv_shots.LINES:
        rows = [line]
        while any(len(r) > CAPTION_CHARS for r in rows):
            k = next(i for i, r in enumerate(rows) if len(r) > CAPTION_CHARS)
            r = rows[k]
            cuts = [i + 1 for i, c in enumerate(r[:-1]) if c == " "]
            cost = [abs(i - len(r) / 2) - (22 if r[i - 2] in ".?:" else 14 if r[i - 2] in ",;" else 10 if r[i:].split()[0] in LINK_WORDS else 0) for i in cuts]
            at = cuts[int(np.argmin(cost))]
            rows[k:k + 1] = [r[:at].strip(), r[at:].strip()]
        weights = [fv_script.weight(r) for r in rows]
        t = a
        for r, w in zip(rows, weights):
            d = (b - a) * w / sum(weights)
            out.append((t, t + d, r))
            t += d
    return out


def stamp(t):
    ms = round(t * 1000)
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


class Clip:
    def __init__(self, folder, name, a, b, f):
        self.name, self.a, self.b, self.game = name, a, b, f == "game"
        self.first = round((a - FADE_S / 2) * FPS) if a > 0 else 0
        path = folder / (f"game_{name}.mp4" if self.game else f"{name}.mp4")
        self.reader = subprocess.Popen([FFMPEG, "-v", "error", "-i", str(path), "-vf", f"scale={W}:{H}:flags=lanczos", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
        self.last = None
        for _ in range(FIRST_GOOD if self.game else 0):
            self.reader.stdout.read(W * H * 3)

    def frame(self, k):
        data = self.reader.stdout.read(W * H * 3)
        if len(data) == W * H * 3:
            self.last = np.frombuffer(data, np.uint8).reshape(H, W, 3)
        else:
            print("short clip", self.name, k, flush=True)
        if self.game:
            return fv_shots.game_type(self.name, self.last, k / FPS - self.a)
        return self.last


def encoder(path):
    return subprocess.Popen([FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", str(HERE / "music.wav"),
                             "-af", f"loudnorm=I={MUSIC_LUFS}:TP=-1.5:LRA=11,aresample=48000", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-maxrate", "12M", "-bufsize", "24M", "-pix_fmt", "yuv420p",
                             "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-vf", "scale=out_color_matrix=bt709",
                             "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", str(path)], stdin=subprocess.PIPE)


def main():
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    rows = pieces()
    (out / "captions.srt").write_text("\n".join(f"{k}\n{stamp(a)} --> {stamp(b)}\n{r}\n" for k, (a, b, r) in enumerate(rows, 1)), encoding="utf-8")
    voice = ["Voice-over timing (start - end, seconds from the start of the film)", ""]
    section = None
    for name, a, b, line in fv_shots.LINES:
        if name != section:
            voice += ["", name.upper()] if section else [name.upper()]
            section = name
        voice.append(f"{int(a // 60)}:{a % 60:05.2f} - {int(b // 60)}:{b % 60:05.2f}   {line}")
    (out / "voiceover.txt").write_text("\n".join(voice) + "\n", encoding="utf-8")
    spans = fv_shots.spans()
    clean, music = encoder(out / "final_cut_clean.mp4"), encoder(out / "final_cut_music.mp4")
    open_, thumbs = [], []
    total = round(fv_script.TOTAL * FPS)
    for k in range(total):
        now = k / FPS
        while spans and k >= (round((spans[0][1] - FADE_S / 2) * FPS) if spans[0][1] > 0 else 0):
            open_.append(Clip(folder, *spans.pop(0)))
        image = open_[0].frame(k)
        if len(open_) > 1:
            x = ease(now, open_[1].a - FADE_S / 2, open_[1].a + FADE_S / 2) if open_[1].name in DISSOLVES else float(now >= open_[1].a)
            image = cv2.addWeighted(image, 1 - x, open_[1].frame(k), x, 0)
            if k + 1 >= round((open_[1].a + FADE_S / 2) * FPS):
                open_.pop(0).reader.kill()
        level = ease(now, -0.1, 0.35) * (1 - ease(now, fv_script.TOTAL - 0.9, fv_script.TOTAL - 0.1))
        if level < 1:
            image = (image * level).astype(np.uint8)
        clean.stdin.write(image.tobytes())
        row = next((r for a, b, r in rows if a - 0.05 <= now < b), None)
        if row:
            type_ = Type(image)
            half = type_.width(row, 40, 600) / 2 + 26
            type_.box((W / 2 - half, 986, W / 2 + half, 1050), (8, 11, 18), 0.66, 14)
            type_.text((W / 2, 1017), row, 40, INK, 1, "mm", 600, shadow=False)
            image = type_.done()
        music.stdin.write(image.tobytes())
        if k % (FPS * 5) == FPS * 2:
            thumbs.append(cv2.resize(image, (480, 270), interpolation=cv2.INTER_AREA))
        if k % 300 == 0:
            print(f"{now:.0f} s", flush=True)
    for e in (clean, music):
        e.stdin.close()
        e.wait()
    while len(thumbs) % 6:
        thumbs.append(np.zeros_like(thumbs[0]))
    sheet = np.vstack([np.hstack(thumbs[i:i + 6]) for i in range(0, len(thumbs), 6)])
    cv2.imwrite(str(out / "contact_sheet.jpg"), sheet[..., ::-1], [1, 90])
    print("done", total, "frames", flush=True)


if __name__ == "__main__":
    main()
