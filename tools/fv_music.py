"""Final video: generated music and light sound effects, built from make_music.py's own tones -> out/final_video/music.wav"""
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

import fv_script
import make_music as mm
from settings import DATA_DIR

ROOT = DATA_DIR
HERE = ROOT / "out" / "final_video"
RATE = mm.RATE
BPM = 96
BEAT = 60 / BPM
CHORD_BEATS = 8
CHORDS = [[50, 54, 57, 62], [47, 50, 54, 59], [43, 47, 50, 55], [45, 49, 52, 57]]
ARP = [0, 2, 1, 3, 2, 1, 3, 2]
DOOR_S = 1.45
FULL, HALF, CALM = 1.0, 0.55, 0.0


def noise(random, seconds, low, high):
    return sosfilt(butter(2, [low, high], "bandpass", fs=RATE, output="sos"), random.standard_normal(int(seconds * RATE)))


def kick():
    t = mm.times(0.28)
    return np.sin(2 * np.pi * (48 * t + 7 * (1 - np.exp(-t * 32)))) * np.exp(-t * 14)


def hat(random):
    t = mm.times(0.05)
    return noise(random, 0.05, 6500, 14000)[:len(t)] * np.exp(-t * 90)


def clap(random):
    t = mm.times(0.16)
    return noise(random, 0.16, 900, 4200)[:len(t)] * np.exp(-t * 26)


def whoosh(random, seconds=0.9):
    t = mm.times(seconds)
    return noise(random, seconds, 350, 2600)[:len(t)] * np.sin(np.pi * t / seconds) ** 3


def door(random):
    t = mm.times(0.5)
    body = np.sin(2 * np.pi * 92 * t) * np.exp(-t * 20) + 0.6 * np.sin(2 * np.pi * 61 * t) * np.exp(-t * 14)
    return body + 0.35 * noise(random, 0.5, 700, 3200)[:len(t)] * np.exp(-t * 55)


def energy(t, starts):
    if t < starts["room"] - 0.6:
        return HALF
    if t < starts["walk"] - 0.6:
        return HALF if t < starts["speed"] - 0.6 else FULL * 0.8
    if t < starts["pick"] - 0.6:
        return CALM
    if t < starts["play"] - 0.6:
        return HALF
    return FULL if t < fv_script.TOTAL - 5.2 else CALM


def compose():
    random = np.random.default_rng(11)
    length = fv_script.TOTAL
    starts = {name: start for name, start, _, _ in fv_script.SECTIONS}
    total = int((length + mm.REVERB_S) * RATE)
    left, right, dry_left, dry_right = (np.zeros(total) for _ in range(4))
    step = 0
    while step * BEAT / 2 < length:
        t = step * BEAT / 2
        chord = CHORDS[int(step // (CHORD_BEATS * 2)) % len(CHORDS)]
        level = energy(t, starts)
        if step % (CHORD_BEATS * 2) == 0:
            for note in chord[1:]:
                mm.add(left, right, mm.pad_tone(mm.frequency(note), CHORD_BEATS * BEAT + 1.5) * 0.10, t, 0.5)
            mm.add(left, right, mm.pad_tone(mm.frequency(chord[0] - 12), CHORD_BEATS * BEAT + 1.0) * 0.10, t, 0.5)
        if level > 0 or step % 2 == 0:
            note = chord[ARP[step % len(ARP)]] + 12
            mm.add(left, right, mm.piano_tone(mm.frequency(note), 1.8) * (0.09 + 0.06 * level) * (0.75 + 0.25 * random.random()), t, 0.35 + 0.3 * (step % 2))
        if level >= HALF:
            tone = mm.piano_tone(mm.frequency(chord[0] - 12), 0.35)
            mm.add(dry_left, dry_right, tone * 0.16 * level, t, 0.5)
            if step % 2 == 0 and (level > HALF or step % 4 == 0):
                mm.add(dry_left, dry_right, kick() * 0.34 * level, t, 0.5)
            mm.add(dry_left, dry_right, hat(random) * (0.05 if step % 2 else 0.025) * level, t, 0.58)
            if level > HALF and step % 4 == 2:
                mm.add(dry_left, dry_right, clap(random) * 0.11 * level, t, 0.46)
        step += 1
    spans = {name: (a, b) for name, a, b in json.loads((HERE / "spans.json").read_text())}
    mm.add(dry_left, dry_right, whoosh(random, 0.5) * 0.10, DOOR_S - 0.35, 0.65)
    mm.add(dry_left, dry_right, door(random) * 0.45, DOOR_S, 0.65)
    for name in ("jackson", "jackson_above", "drone", "trio", "finale"):
        mm.add(left, right, whoosh(random, 1.0) * 0.09, spans[name][0] - 0.5, 0.5)
    rise = mm.times(1.6)
    mm.add(left, right, noise(random, 1.6, 800, 6000)[:len(rise)] * (rise / 1.6) ** 3 * 0.09, starts["play"] - 1.9, 0.5)
    impulse = mm.reverb_impulse(random)
    wet = [fftconvolve(x, impulse[:, k])[:total] for k, x in enumerate((left, right))]
    stereo = np.stack([left + dry_left + 0.35 * wet[0], right + dry_right + 0.35 * wet[1]], axis=1)[:int(length * RATE)]
    fade = np.ones(len(stereo))
    fade[:int(0.3 * RATE)] = np.linspace(0, 1, int(0.3 * RATE))
    fade[-int(3 * RATE):] = np.linspace(1, 0, int(3 * RATE)) ** 1.5
    return stereo * fade[:, None] / np.abs(stereo).max() * 0.8


if __name__ == "__main__":
    wavfile.write(HERE / "music.wav", RATE, (compose() * 32767).astype(np.int16))
    print(HERE / "music.wav")
