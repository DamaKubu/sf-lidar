"""Final video: shared kit for the shots: memory-mapped scenes, eased cameras, road paint, type."""
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

from fv_render import SCENE, Camera, Canvas, to_bytes
from sidewalk_squeeze import Trajectory
from settings import DATA_DIR

ROOT = DATA_DIR
OUT = ROOT / "out"
FONT_DIR = ROOT / "assets" / "fonts"
W, H = 1920, 1080
INK = (245, 247, 250)
SOFT = (196, 206, 218)
AMBER = (255, 176, 46)
GREEN = (64, 214, 120)
RED = (255, 88, 78)
CYAN = (74, 208, 240)
BLUE = (96, 158, 255)
VIOLET = (190, 140, 255)
NIGHT = np.array([0.0045, 0.006, 0.0105], np.float32)


def ease(t, a, b):
    x = np.clip((t - a) / max(b - a, 1e-6), 0, 1)
    return float(x * x * x * (x * (6 * x - 15) + 10))


def mix(a, b, x):
    return np.asarray(a, float) * (1 - x) + np.asarray(b, float) * x


def linear(colour):
    return (np.array(colour, np.float32) / 255) ** 2.2


@lru_cache(None)
def font(size, weight=700, mono=False):
    if mono:
        return ImageFont.truetype(str(FONT_DIR / "IBMPlexMono-Medium.ttf"), size)
    f = ImageFont.truetype(str(FONT_DIR / "Bricolage.ttf"), size)
    names = [a["name"].decode() if isinstance(a["name"], bytes) else a["name"] for a in f.get_variation_axes()]
    values = []
    for name, axis in zip(names, f.get_variation_axes()):
        low = name.lower()
        values.append(weight if "weight" in low else 100 if "width" in low else min(max(size * 0.6, 12), 96))
    f.set_variation_by_axes(values)
    return f


class Type:
    """Text and flat shapes on a finished frame, always in 1920 x 1080 coordinates."""
    def __init__(self, image):
        self.base = Image.fromarray(image).convert("RGB")
        self.layer = Image.new("RGBA", self.base.size, (0, 0, 0, 0))
        self.draw = ImageDraw.Draw(self.layer)
        self.dark = Image.new("L", self.base.size, 0)
        self.shade = ImageDraw.Draw(self.dark)
        self.shaded = False

    def text(self, xy, words, size=40, colour=INK, alpha=1.0, anchor="la", weight=700, mono=False, shadow=True):
        if mono:
            size = round(size * 1.12)
        if alpha <= 0.01:
            return
        f = font(size, weight, mono)
        a = int(255 * min(alpha, 1))
        if shadow:
            self.shade.text(xy, words, font=f, fill=int(a * 0.95), anchor=anchor, stroke_width=max(3, size // 12))
            self.shaded = True
        self.draw.text(xy, words, font=f, fill=(*colour, a), anchor=anchor)

    def width(self, words, size, weight=700, mono=False):
        return font(size, weight, mono).getlength(words)

    def box(self, xyxy, colour, alpha=1.0, radius=0, outline=None, line=2):
        if alpha <= 0.01:
            return
        fill = None if colour is None else (*colour, int(255 * alpha))
        edge = None if outline is None else (*outline, int(255 * alpha))
        self.draw.rounded_rectangle([float(v) for v in xyxy], radius=radius, fill=fill, outline=edge, width=line)

    def line(self, points, colour, alpha=1.0, width=4):
        if alpha > 0.01 and len(points) > 1:
            self.draw.line([tuple(map(float, p)) for p in points], fill=(*colour, int(255 * alpha)), width=int(width), joint="curve")

    def dot(self, xy, r, colour, alpha=1.0, outline=None, line=3):
        if alpha <= 0.01 or r <= 0.3:
            return
        x, y = map(float, xy)
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=(*colour, int(255 * alpha)), outline=None if outline is None else (*outline, int(255 * alpha)), width=line)

    def done(self):
        if self.shaded:
            small = cv2.resize(np.asarray(self.dark), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
            soft = cv2.resize(np.maximum(cv2.GaussianBlur(small, (0, 0), 2.2), cv2.GaussianBlur(small, (0, 0), 7)), self.base.size, interpolation=cv2.INTER_LINEAR)
            self.base = Image.fromarray((np.asarray(self.base) * (1 - 0.72 * soft[..., None].astype(np.float32) / 255)).astype(np.uint8))
        self.base.paste(Image.alpha_composite(self.base.convert("RGBA"), self.layer).convert("RGB"))
        return np.asarray(self.base)


class Street:
    def __init__(self, drive):
        self.drive = drive
        load = lambda n: np.load(SCENE / f"{drive}_p_{n}.npy", mmap_mode="r")
        self.s, self.d, self.above, self.car = load("s"), load("d"), load("above"), load("car")
        self.xyz, self.rgb, self.radius, self.normal, self.planar = load("xyz"), load("rgb"), load("radius"), load("normal"), load("planar")
        self.scale = np.load(SCENE / f"{drive}_p_scale.npy")
        self.live = {n: np.load(SCENE / f"{drive}_l_{n}.npy", mmap_mode="r") for n in ("start", "xyz", "rgb", "radius", "velocity", "track")}
        smooth = SCENE / f"{drive}_l_velocity2.npy"
        if smooth.exists():
            self.live["velocity"] = np.load(smooth, mmap_mode="r")
        poses = np.load(OUT / drive / "poses.npy")
        self.path = Trajectory(poses)
        times = np.load(OUT / drive / "times.npy").astype(float)
        self.times = times - times[0]
        raw = np.maximum.accumulate(self.path.local(poses[:, :3, 3])[0])
        dt = np.median(np.diff(self.times))
        self.fine_t = np.arange(0, self.times[-1], 0.05)
        self.fine_s = gaussian_filter1d(np.interp(self.fine_t, self.times, raw), 0.7 / 0.05, mode="nearest")
        self.speed = np.gradient(self.fine_s, 0.05) * 3.6
        n = int(self.path.length) + 1
        sums, count = np.zeros(n), np.zeros(n)
        step = 7
        road = (np.abs(self.d[::step]) < 2.5) & (self.above[::step] < 0.1)
        cell = np.clip(self.s[::step][road].astype(int), 0, n - 1)
        np.add.at(sums, cell, self.xyz[::step][road][:, 2])
        np.add.at(count, cell, 1)
        ok = count > 5
        z = np.interp(np.arange(n), np.flatnonzero(ok), sums[ok] / count[ok])
        self.road_z = gaussian_filter1d(z, 4, mode="nearest")
        st = pd.read_csv(OUT / "parking" / f"{drive}_final" / "stations_scenarios.csv")
        self.stations = st
        self.cars = pd.read_csv(OUT / "parking" / f"{drive}_final" / "cars.csv")

    def ego(self, t):
        return float(np.interp(t, self.fine_t, self.fine_s))

    def kmh(self, t):
        return float(np.interp(t, self.fine_t, self.speed))

    def z(self, s):
        return np.interp(s, np.arange(len(self.road_z)) + 0.5, self.road_z)

    def world(self, s, d, up=0.0):
        s, d, up = np.broadcast_arrays(np.asarray(s, float), np.asarray(d, float), np.asarray(up, float))
        p = self.path
        lo, hi = np.minimum(s, 0), np.maximum(s - p.length + 0.2, 0)
        x = np.interp(s, p.station, p.xy[:, 0]) + lo * p.tangent[0, 0] + hi * p.tangent[-1, 0]
        y = np.interp(s, p.station, p.xy[:, 1]) + lo * p.tangent[0, 1] + hi * p.tangent[-1, 1]
        tx, ty = np.interp(s, p.station, p.tangent[:, 0]), np.interp(s, p.station, p.tangent[:, 1])
        return np.stack([x - ty * d, y + tx * d, self.z(s) + up], axis=-1)

    def tangent(self, s):
        p = self.path
        t = np.array([np.interp(s, p.station, p.tangent[:, 0]), np.interp(s, p.station, p.tangent[:, 1]), 0.0])
        return t / np.linalg.norm(t)

    def layers(self, camera, low, high, t=None, cut=None, edit=None, drop_live=False):
        """Static points between two stations (optionally below a height), then the moving points at recording time t."""
        a, b = np.searchsorted(self.s, [low, high])
        parts = [self.xyz[a:b], self.normal[a:b], self.planar[a:b], self.radius[a:b], self.rgb[a:b]]
        keep = None
        if cut is not None and cut < 30:
            keep = self.above[a:b] < cut
        if edit is not None:
            parts, extra = edit(a, b, [np.array(p) for p in parts])
            keep = extra if keep is None else (keep if extra is None else keep & extra)
        if keep is not None:
            parts = [p[keep] for p in parts]
        layers = [tuple(np.ascontiguousarray(p) for p in parts)]
        if t is not None:
            xyz, rgb, radius, track = self.live_at(t)
            if len(xyz):
                facing = np.tile(camera.axes[2].astype(np.float32), (len(xyz), 1))
                layers.append((xyz, facing, np.zeros(len(xyz), np.float32), radius, rgb))
        return layers

    def live_at(self, t):
        k = int(np.clip(np.searchsorted(self.times, t), 1, len(self.times) - 1))
        if t - self.times[k - 1] < self.times[k] - t:
            k -= 1
        a, b = int(self.live["start"][k]), int(self.live["start"][k + 1])
        xyz = np.array(self.live["xyz"][a:b])
        xyz[:, :2] += self.live["velocity"][a:b] * np.float32(np.clip(t - self.times[k], -0.12, 0.12))
        s, _, _ = self.path.local(xyz.astype(float))
        low = xyz[:, 2] - self.z(s) < 4.5
        return xyz[low], np.array(self.live["rgb"][a:b])[low] * self.scale, np.array(self.live["radius"][a:b])[low], np.array(self.live["track"][a:b])[low]


@lru_cache(None)
def street(drive):
    return Street(drive)


def aim(eye, target, fov=62.0, up=(0, 0, 1)):
    return Camera(eye, target, fov, up=up)


def blend_camera(a, b, x):
    flip = np.array([[1.0], [1.0], [-1.0]])
    turn = Slerp([0, 1], Rotation.from_matrix(np.stack([a.axes * flip, b.axes * flip])).inv())(x).inv().as_matrix() * flip
    out = Camera(a.eye, a.eye + a.axes[2], a.fov, up=a.axes[1])
    out.eye = mix(a.eye, b.eye, x)
    out.axes = turn
    out.fov = float(mix(a.fov, b.fov, x))
    return out


def above_camera(place, s, d, height, fov=50.0):
    """Straight down, the street running left to right."""
    eye = place.world(s, d, height)
    t = place.tangent(s)
    out = Camera(eye, eye - np.array([0, 0, 1.0]), fov, up=np.cross([0, 0, 1.0], t))
    return out


class Paint:
    """Flat colour laid on the road, hidden by whatever stands in front of it."""
    def __init__(self, canvas, camera):
        self.canvas, self.camera = canvas, camera
        self.jobs = []

    def quads(self, corners, colour, alpha, slack=0.35):
        """corners: (n, 4, 3) world points."""
        c = self.canvas
        p = self.camera.project(corners, c.width, c.height)
        good = (p[:, :, 2] > 0.75).all(axis=1)
        good &= (p[:, :, 0].max(1) > -50) & (p[:, :, 0].min(1) < c.width + 50) & (p[:, :, 1].max(1) > -50) & (p[:, :, 1].min(1) < c.height + 50)
        mask = np.zeros((c.height, c.width), np.uint8)
        depth = np.zeros((c.height, c.width), np.float32)
        for q in p[good]:
            shape = np.round(np.clip(q[:, :2], -4000, 8000) * 16).astype(np.int32)
            cv2.fillConvexPoly(depth, shape, float(q[:, 2].mean()), shift=4)
            cv2.fillConvexPoly(mask, shape, 255, cv2.LINE_AA, shift=4)
        self.jobs.append((mask, depth, linear(colour), alpha, slack))

    def road(self, place, s0, s1, d0, d1, colour, alpha=0.6, up=0.03, step=1.0, slack=0.35):
        n = max(int(np.ceil((s1 - s0) / step)), 1)
        edge = np.linspace(s0, s1, n + 1)
        mid = 0.5 * (edge[1:] + edge[:-1])
        d0, d1 = np.broadcast_to(d0, n + 1) if np.ndim(d0) else np.full(n + 1, d0), np.broadcast_to(d1, n + 1) if np.ndim(d1) else np.full(n + 1, d1)
        a, b = place.world(edge, d0, up), place.world(edge, d1, up)
        self.quads(np.stack([a[:-1], a[1:], b[1:], b[:-1]], axis=1), colour, alpha, slack)

    def apply(self, image):
        z = np.where(self.canvas.zbuf < 1e8, self.canvas.zbuf, 1e9)
        for mask, depth, colour, alpha, slack in self.jobs:
            rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
            if len(rows) == 0:
                continue
            box = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
            m = mask[box].astype(np.float32) / 255 * alpha
            seen = np.clip((z[box] - depth[box] + slack + 0.012 * depth[box]) * 6, 0, 1)
            m = (m * seen)[..., None]
            image[box] = image[box] * (1 - m) + (0.82 * colour + 0.5 * image[box]) * m
        return image


def finish(image, size=(W, H)):
    out = to_bytes(image)
    if out.shape[1] != size[0]:
        out = cv2.resize(out, size, interpolation=cv2.INTER_CUBIC if out.shape[1] < size[0] else cv2.INTER_AREA)
    return out


def vignette(image, strength=0.16):
    h, w = image.shape[:2]
    y, x = np.ogrid[-1:1:h * 1j, -1:1:w * 1j]
    return image * (1 - strength * np.clip(x * x * 0.7 + y * y * 0.6 - 0.25, 0, 1))[..., None].astype(np.float32)
