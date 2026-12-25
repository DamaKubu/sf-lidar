import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve
from settings import DATA_DIR

ROOT = DATA_DIR
VIDEO_DIR = ROOT / "out" / "chinatown" / "video"
SCHEDULE_FILE = VIDEO_DIR / "schedule_v3.json"
VIDEO_IN = VIDEO_DIR / "street_scan_v3_narrated.mp4"
VIDEO_OUT = VIDEO_DIR / "street_scan_v3_music.mp4"
MUSIC_FILE = VIDEO_DIR / "music_v3.wav"

RATE = 48000
BPM = 76
BEATS_PER_CHORD = 8
SEED = 7
FADE_IN_S = 1.5
FADE_OUT_S = 3.0
REVERB_S = 2.8
REVERB_WET = 0.35
PAD_LEVEL = 0.10
ARP_LEVEL = 0.16
BELL_LEVEL = 0.07
BASS_LEVEL = 0.10
PROGRESSION = [
    [50, 54, 57, 62],
    [47, 50, 54, 59],
    [43, 47, 50, 55],
    [45, 49, 52, 57],
    [50, 54, 57, 62],
    [42, 45, 49, 54],
    [43, 47, 50, 55],
    [45, 49, 52, 57],
]
ARP_PATTERN = [0, 1, 2, 3, 2, 1, 2, 3]
BELL_STEPS = [0, 3]
MUSIC_LUFS = "-28"
DUCK_FILTER = "sidechaincompress=threshold=0.02:ratio=3:attack=200:release=600:knee=4"
MASTER_FILTER = "loudnorm=I=-14:TP=-1.5:LRA=11"


def main():
    length = json.loads(SCHEDULE_FILE.read_text())["total"]
    music = compose(length)
    wavfile.write(MUSIC_FILE, RATE, (music * 32767).astype(np.int16))
    print(MUSIC_FILE)
    mix(length)
    print(VIDEO_OUT)
    for path in (VIDEO_OUT, MUSIC_FILE):
        print(path, loudness(path))


def compose(length):
    random = np.random.default_rng(SEED)
    total = int((length + REVERB_S) * RATE)
    left = np.zeros(total)
    right = np.zeros(total)
    beat = 60.0 / BPM
    chord_s = BEATS_PER_CHORD * beat
    chord_index = 0
    start = 0.0
    while start < length:
        chord = PROGRESSION[chord_index % len(PROGRESSION)]
        for note in chord[1:]:
            tone = pad_tone(frequency(note), chord_s + 1.5)
            add(left, right, tone * PAD_LEVEL, start, 0.5)
        add(left, right, pad_tone(frequency(chord[0] - 12), chord_s + 1.0) * BASS_LEVEL, start, 0.5)
        for step in range(BEATS_PER_CHORD * 2):
            if chord_index == 0 and step < 4:
                continue
            note = chord[ARP_PATTERN[step % len(ARP_PATTERN)]] + 12
            velocity = 0.7 + 0.3 * random.random()
            pan = 0.35 if step % 2 == 0 else 0.65
            add(left, right, piano_tone(frequency(note), 2.5) * ARP_LEVEL * velocity, start + step * beat / 2, pan)
        for step in BELL_STEPS:
            if random.random() < 0.6:
                note = chord[1 + random.integers(0, 3)] + 24
                add(left, right, bell_tone(frequency(note), 3.0) * BELL_LEVEL, start + step * beat * 2, 0.5 + 0.3 * (random.random() - 0.5))
        start += chord_s
        chord_index += 1
    impulse = reverb_impulse(random)
    wet_left = fftconvolve(left, impulse[:, 0])[:total]
    wet_right = fftconvolve(right, impulse[:, 1])[:total]
    stereo = np.stack([left + REVERB_WET * wet_left, right + REVERB_WET * wet_right], axis=1)
    stereo = stereo[:int(length * RATE)]
    envelope = np.ones(len(stereo))
    fade_in = int(FADE_IN_S * RATE)
    fade_out = int(FADE_OUT_S * RATE)
    envelope[:fade_in] = np.linspace(0, 1, fade_in)
    envelope[-fade_out:] = np.linspace(1, 0, fade_out)
    stereo = stereo * envelope[:, None]
    return stereo / np.abs(stereo).max() * 0.8


def frequency(note):
    return 440.0 * 2 ** ((note - 69) / 12)


def times(duration):
    return np.arange(int(duration * RATE)) / RATE


def piano_tone(freq, duration):
    t = times(duration)
    tone = np.zeros(len(t))
    for harmonic, weight in ((1, 1.0), (2, 0.45), (3, 0.2), (4, 0.1), (5, 0.05)):
        tone += weight * np.sin(2 * np.pi * freq * harmonic * t) * np.exp(-t * (1.6 + harmonic * 0.9))
    attack = np.minimum(t / 0.006, 1.0)
    return tone * attack


def bell_tone(freq, duration):
    t = times(duration)
    tone = np.sin(2 * np.pi * freq * t) * np.exp(-t * 1.4)
    tone += 0.3 * np.sin(2 * np.pi * freq * 2.76 * t) * np.exp(-t * 3.5)
    tone += 0.15 * np.sin(2 * np.pi * freq * 5.4 * t) * np.exp(-t * 6.0)
    return tone * np.minimum(t / 0.003, 1.0)


def pad_tone(freq, duration):
    t = times(duration)
    tone = np.sin(2 * np.pi * freq * t) + np.sin(2 * np.pi * freq * 1.003 * t) + 0.3 * np.sin(2 * np.pi * freq * 2 * t)
    attack = np.minimum(t / 1.5, 1.0)
    release = np.clip((duration - t) / 1.5, 0, 1)
    return tone * attack * release / 2.3


def add(left, right, tone, start, pan):
    begin = int(start * RATE)
    end = min(begin + len(tone), len(left))
    if end <= begin:
        return
    left[begin:end] += tone[:end - begin] * np.cos(pan * np.pi / 2)
    right[begin:end] += tone[:end - begin] * np.sin(pan * np.pi / 2)


def reverb_impulse(random):
    t = times(REVERB_S)
    decay = np.exp(-t * 6.9 / REVERB_S)
    impulse = random.standard_normal((len(t), 2)) * decay[:, None]
    return impulse / np.sqrt(np.sum(impulse ** 2, axis=0))


def mix(length):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    graph = (
        f"[1:a]loudnorm=I={MUSIC_LUFS},aresample={RATE}[music];"
        f"[0:a]aresample={RATE},asplit=2[voice][key];"
        f"[music][key]{DUCK_FILTER}[ducked];"
        f"[voice][ducked]amix=inputs=2:normalize=0:duration=first,{MASTER_FILTER}[out]"
    )
    command = [ffmpeg, "-y", "-i", str(VIDEO_IN), "-i", str(MUSIC_FILE), "-filter_complex", graph, "-map", "0:v", "-map", "[out]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", str(RATE), str(VIDEO_OUT)]
    subprocess.run(command, check=True, capture_output=True)


def loudness(path):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    result = subprocess.run([ffmpeg, "-nostats", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True)
    lines = result.stderr.splitlines()
    picked = []
    for line in lines[-14:]:
        if "I:" in line or "Peak:" in line:
            picked.append(line.strip())
    return " ".join(picked)


if __name__ == "__main__":
    main()
