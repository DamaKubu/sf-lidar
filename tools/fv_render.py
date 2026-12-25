"""Final video: point renderer. Each lidar point is a small disc lying on its surface (EWA splat); a first pass finds the
front surface, a second blends the discs that lie on it. Nothing is invented between points."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sidewalk_squeeze import Trajectory
from settings import DATA_DIR

ROOT = DATA_DIR
OUT = ROOT / "out"
SCENE = OUT / "final_video" / "scene"
NEAR = 0.9


@njit(cache=True, fastmath=True, nogil=True)
def splat_depth(xyz, normal, planar, radius, rgb, eye, axes, focal, width, height, scale, low_pass, max_px, zbuf, close):
    n = xyz.shape[0]
    cx, cy = width * 0.5, height * 0.5
    limx, limy = cx / focal * 1.03, cy / focal * 1.03
    keep = np.empty(n, np.int32)
    m = 0
    for i in range(n):
        dx, dy, dz = xyz[i, 0] - eye[0], xyz[i, 1] - eye[1], xyz[i, 2] - eye[2]
        z = axes[2, 0] * dx + axes[2, 1] * dy + axes[2, 2] * dz
        if z < close or z > 1600:
            continue
        x = axes[0, 0] * dx + axes[0, 1] * dy + axes[0, 2] * dz
        if abs(x) > limx * z + 0.3:
            continue
        y = axes[1, 0] * dx + axes[1, 1] * dy + axes[1, 2] * dz
        if abs(y) > limy * z + 0.3:
            continue
        keep[m] = i
        m += 1
    con = np.empty((m, 7), np.float32)
    for k in range(m):
        i = keep[k]
        dx, dy, dz = xyz[i, 0] - eye[0], xyz[i, 1] - eye[1], xyz[i, 2] - eye[2]
        x = axes[0, 0] * dx + axes[0, 1] * dy + axes[0, 2] * dz
        y = axes[1, 0] * dx + axes[1, 1] * dy + axes[1, 2] * dz
        z = axes[2, 0] * dx + axes[2, 1] * dy + axes[2, 2] * dz
        nx = axes[0, 0] * normal[i, 0] + axes[0, 1] * normal[i, 1] + axes[0, 2] * normal[i, 2]
        ny = axes[1, 0] * normal[i, 0] + axes[1, 1] * normal[i, 1] + axes[1, 2] * normal[i, 2]
        nz = axes[2, 0] * normal[i, 0] + axes[2, 1] * normal[i, 1] + axes[2, 2] * normal[i, 2]
        r = radius[i] * scale
        flat = 0.15 * r + (1.0 - planar[i]) * 0.6 * r
        rr, thin = r * r, r * r - flat * flat
        a0, a2 = focal / z, -focal * x / (z * z)
        b1, b2 = -focal / z, focal * y / (z * z)
        # rows of J: (a0, 0, a2), (0, b1, b2); S = rr I - thin n nT
        un, vn = a0 * nx + a2 * nz, b1 * ny + b2 * nz
        a = rr * (a0 * a0 + a2 * a2) - thin * un * un + low_pass
        b = rr * (a2 * b2) - thin * un * vn
        c = rr * (b1 * b1 + b2 * b2) - thin * vn * vn + low_pass
        det = a * c - b * b
        if det < 1e-6:
            con[k, 5] = -1
            continue
        con[k, 0], con[k, 1] = cx + focal * x / z, cy - focal * y / z
        con[k, 2], con[k, 3], con[k, 4] = c / det, -b / det, a / det
        half = 0.5 * (a + c)
        con[k, 5] = min(2.4 * np.sqrt(half + np.sqrt(max(half * half - det, 0.0))), max_px)
        con[k, 6] = z
    for k in range(m):
        e = con[k, 5]
        if e < 0:
            continue
        u, v, a, b, c, z = con[k, 0], con[k, 1], con[k, 2], con[k, 3], con[k, 4], con[k, 6]
        e *= 0.55
        for row in range(max(int(v - e), 0), min(int(v + e) + 1, height)):
            ddy = row + 0.5 - v
            for col in range(max(int(u - e), 0), min(int(u + e) + 1, width)):
                ddx = col + 0.5 - u
                if a * ddx * ddx + 2 * b * ddx * ddy + c * ddy * ddy <= 1.7 and z < zbuf[row, col]:
                    zbuf[row, col] = z
    return keep[:m], con


@njit(cache=True, fastmath=True, nogil=True)
def splat_colour(keep, con, radius, rgb, tol, zbuf, acc, wsum):
    height, width = zbuf.shape
    for k in range(keep.shape[0]):
        e = con[k, 5]
        if e < 0:
            continue
        u, v, a, b, c, z = con[k, 0], con[k, 1], con[k, 2], con[k, 3], con[k, 4], con[k, 6]
        i = keep[k]
        q0, q1, q2 = rgb[i, 0], rgb[i, 1], rgb[i, 2]
        reach = z - tol - 0.006 * z - 1.2 * radius[i]
        for row in range(max(int(v - e), 0), min(int(v + e) + 1, height)):
            ddy = row + 0.5 - v
            for col in range(max(int(u - e), 0), min(int(u + e) + 1, width)):
                if reach > zbuf[row, col]:
                    continue
                ddx = col + 0.5 - u
                q = a * ddx * ddx + 2 * b * ddx * ddy + c * ddy * ddy
                if q < 5.5:
                    w = np.exp(-0.5 * q)
                    acc[row, col, 0] += w * q0
                    acc[row, col, 1] += w * q1
                    acc[row, col, 2] += w * q2
                    wsum[row, col] += w


class Camera:
    def __init__(self, eye, target, fov=62.0, roll=0.0, up=(0, 0, 1)):
        self.eye = np.asarray(eye, float)
        forward = np.asarray(target, float) - self.eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, np.asarray(up, float))
        right /= np.linalg.norm(right)
        above = np.cross(right, forward)
        c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
        self.axes = np.stack([c * right + s * above, -s * right + c * above, forward])
        self.fov = fov
        self.near = NEAR

    def focal(self, width):
        return width / 2 / np.tan(np.radians(self.fov / 2))

    def project(self, xyz, width, height):
        cam = (np.asarray(xyz, float) - self.eye) @ self.axes.T
        z = np.maximum(cam[..., 2], 1e-3)
        f = self.focal(width)
        return np.stack([width / 2 + f * cam[..., 0] / z, height / 2 - f * cam[..., 1] / z, cam[..., 2]], axis=-1)


class Street:
    """One drive: static points, moving points per sweep, street frame (s along, d left)."""
    def __init__(self, drive, crop=None):
        self.drive = drive
        load = lambda n: np.load(SCENE / f"{drive}_static_{n}.npy", mmap_mode="r")
        s = np.asarray(load("s"))
        pick = slice(None) if crop is None else np.flatnonzero((s > crop[0]) & (s < crop[1]))
        self.xyz, self.rgb, self.radius = np.asarray(load("xyz")[pick]), np.asarray(load("rgb")[pick]), np.asarray(load("radius")[pick])
        self.normal, self.planar = np.asarray(load("normal")[pick]), np.asarray(load("planar")[pick])
        self.s, self.d, self.above = s[pick], np.asarray(load("d")[pick]), np.asarray(load("above")[pick])
        poses = np.load(OUT / drive / "poses.npy")
        self.path = Trajectory(poses)
        self.times = np.load(OUT / drive / "times.npy").astype(float)
        self.times -= self.times[0]
        self.ego_s = np.maximum.accumulate(self.path.local(poses[:, :3, 3])[0])
        road = (np.abs(self.d) < 2.5) & (self.above < 0.1)
        station = np.clip(self.s[road].astype(int), 0, int(self.path.length))
        height = self.xyz[road, 2]
        sums = np.bincount(station, height, int(self.path.length) + 1)
        count = np.bincount(station, minlength=int(self.path.length) + 1)
        ok = count > 20
        z = np.interp(np.arange(len(sums)), np.flatnonzero(ok), sums[ok] / count[ok])
        self.road_z = np.convolve(np.pad(z, 4, mode="edge"), np.ones(9) / 9, mode="valid")
        asphalt = np.median(self.rgb[road & (np.abs(self.d) < 2)], axis=0)
        self.balance = (asphalt.mean() / asphalt) ** 0.9
        self.gain = 0.10 / asphalt.mean()
        live = np.load(SCENE / f"{drive}_live.npz")
        self.live = {k: live[k] for k in live.files}

    def z(self, s):
        return np.interp(s, np.arange(len(self.road_z)) + 0.5, self.road_z)

    def world(self, s, d, up=0.0):
        s, d, up = np.broadcast_arrays(np.asarray(s, float), np.asarray(d, float), np.asarray(up, float))
        p = self.path
        x = np.interp(s, p.station, p.xy[:, 0]) + np.minimum(s, 0) * p.tangent[0, 0] + np.maximum(s - p.length, 0) * p.tangent[-1, 0]
        y = np.interp(s, p.station, p.xy[:, 1]) + np.minimum(s, 0) * p.tangent[0, 1] + np.maximum(s - p.length, 0) * p.tangent[-1, 1]
        tx, ty = np.interp(s, p.station, p.tangent[:, 0]), np.interp(s, p.station, p.tangent[:, 1])
        return np.stack([x - ty * d, y + tx * d, self.z(s) + up], axis=-1)

    def live_at(self, t):
        """Moving points at recording time t: the nearest sweep, tracked things carried along their own velocity."""
        k = int(np.clip(np.searchsorted(self.times, t), 1, len(self.times) - 1))
        if t - self.times[k - 1] < self.times[k] - t:
            k -= 1
        a, b = self.live["start"][k], self.live["start"][k + 1]
        xyz = self.live["xyz"][a:b].copy()
        xyz[:, :2] += self.live["velocity"][a:b] * np.float32(np.clip(t - self.times[k], -0.12, 0.12))
        return xyz, self.live["rgb"][a:b], self.live["radius"][a:b], self.live["track"][a:b]


GROUND = np.array([0.045, 0.047, 0.052], np.float32)
SKIES = {"night": ((0.0045, 0.006, 0.0105), (0.0045, 0.006, 0.0105)), "dark": ((0.012, 0.018, 0.034), (0.05, 0.075, 0.115)), "day": ((0.10, 0.23, 0.46), (0.50, 0.61, 0.72))}


def grade(rgb, exposure=1.0, saturation=1.35):
    grey = rgb @ np.array([0.3, 0.59, 0.11], np.float32)
    rgb = np.maximum(grey[..., None] + saturation * (rgb - grey[..., None]), 0) * exposure
    rgb = rgb ** 1.32 * 1.12
    return rgb * (1 + rgb / 3.0) / (1 + rgb)


class Canvas:
    def __init__(self, width=1920, height=1080, scale=1.0):
        self.width, self.height = int(width * scale), int(height * scale)
        self.k = self.height / 1080
        self.zbuf = np.empty((self.height, self.width), np.float32)
        self.acc = np.empty((self.height, self.width, 3), np.float32)
        self.wsum = np.empty((self.height, self.width), np.float32)

    def draw(self, camera, layers, size=0.52, low_pass=0.2, tol=0.05):
        self.zbuf[:] = 1e9
        self.acc[:] = 0
        self.wsum[:] = 0
        self.camera = camera
        done = []
        for xyz, normal, planar, radius, rgb in layers:
            keep, con = splat_depth(xyz, normal, planar, radius, rgb, camera.eye, camera.axes, camera.focal(self.width), self.width, self.height,
                                    size, low_pass, 150.0 * self.k, self.zbuf, camera.near)
            done.append((keep, con, radius, rgb))
        for keep, con, radius, rgb in done:
            splat_colour(keep, con, radius, rgb, tol, self.zbuf, self.acc, self.wsum)

    def rays_up(self):
        """Vertical direction of every pixel's ray (negative: looks at the ground)."""
        f = self.camera.focal(self.width)
        x = (np.arange(self.width) + 0.5 - self.width / 2) / f
        y = (self.height / 2 - np.arange(self.height) - 0.5) / f
        up = self.camera.axes[0, 2] * x[None] + self.camera.axes[1, 2] * y[:, None] + self.camera.axes[2, 2]
        return (up / np.sqrt(1 + x[None] ** 2 + y[:, None] ** 2)).astype(np.float32)

    def resolve(self, sky="day", fog=650.0, exposure=2.7, saturation=1.5, horizon=0.55):
        colour = self.acc / np.maximum(self.wsum, 1e-6)[..., None]
        alpha = 1 - np.exp(-7.0 * self.wsum)
        hole = cv2.GaussianBlur(alpha, (0, 0), 7 * self.k)
        fill = cv2.GaussianBlur(colour * alpha[..., None], (0, 0), 7 * self.k) / np.maximum(hole, 1e-3)[..., None]
        known = self.zbuf < 1e8
        near = cv2.erode(np.where(known, self.zbuf, 1e4), np.ones((9, 9), np.uint8))
        enclosed = np.clip((hole - 0.5) * 5, 0, 1) * (1 - alpha)
        colour = (colour * alpha[..., None] + 0.55 * fill * enclosed[..., None]) / np.maximum(alpha + enclosed, 1e-3)[..., None]
        depth = np.where(known, self.zbuf, np.where(near < 9999, near, 0))
        alpha = alpha + enclosed
        top, low = (np.array(c, np.float32) for c in SKIES[sky])
        up = self.rays_up()[..., None]
        ramp = np.clip(1 - up / horizon, 0, 1) ** 1.6
        back = top * (1 - ramp) + low * ramp
        far = np.exp(-np.minimum(2.2 / np.maximum(-up, 1e-3), 500) / 45)
        back = np.where(up < 0, low * (1 - far) + GROUND * far, back)
        colour = grade(colour, exposure, saturation)
        mist = np.exp(-np.minimum(depth, 5000) / fog)[..., None]
        colour = colour * mist + low * (1 - mist)
        return colour * alpha[..., None] + back * (1 - alpha[..., None])


def street_layers(street, camera, t=None, tint=None, live_gain=1.0):
    rgb = street.rgb * (street.balance * street.gain).astype(np.float32) if not hasattr(street, "ready") else street.ready
    if not hasattr(street, "ready"):
        level = rgb @ np.array([0.3, 0.59, 0.11], np.float32)
        cap = np.where(street.above > 3, 0.42, 0.9)
        rgb = rgb * np.minimum(1, cap / np.maximum(level, 1e-4))[:, None].astype(np.float32)
    street.ready = rgb
    layers = [(street.xyz, street.normal, street.planar, street.radius, rgb if tint is None else tint(rgb))]
    if t is not None:
        xyz, colour, radius, track = street.live_at(t)
        if len(xyz):
            n = np.tile(camera.axes[2].astype(np.float32), (len(xyz), 1))
            layers.append((xyz, n, np.zeros(len(xyz), np.float32), radius, colour * (street.balance * street.gain * live_gain).astype(np.float32)))
    return layers


def to_bytes(linear):
    v = np.clip(linear, 0, 1) ** (1 / 2.2)
    v = v - 0.045 * np.sin(2 * np.pi * v)
    return (np.clip(v, 0, 1) * 255 + 0.5).astype(np.uint8)


if __name__ == "__main__":
    import time
    drive, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    street = Street(drive)
    canvas = Canvas()
    for spec in sys.argv[3:]:
        s, d, up, t, sky = spec.split(",")
        s, d, up, t = map(float, (s, d, up, t))
        camera = Camera(street.world(s, d, up), street.world(s + 14, d * 0.5, up * 0.75), 68)
        a = time.time()
        canvas.draw(camera, street_layers(street, camera, t))
        b = time.time()
        image = canvas.resolve(sky)
        cv2.imwrite(str(out / f"{drive}_{spec.replace(',', '_')}.jpg"), to_bytes(image)[..., ::-1], [1, 90])
        print(spec, f"{b - a:.2f} {time.time() - b:.2f}", flush=True)
