"""Local east/north metres around Pacific Heights, and small rotation helpers."""
import numpy as np

LAT0 = 37.7910
LON0 = -122.4300


def metres_per_degree():
    phi = np.radians(LAT0)
    ky = 111132.92 - 559.82 * np.cos(2 * phi) + 1.175 * np.cos(4 * phi)
    kx = 111412.84 * np.cos(phi) - 93.5 * np.cos(3 * phi)
    return kx, ky


def to_enu(lat, lon):
    kx, ky = metres_per_degree()
    return np.stack([(np.asarray(lon) - LON0) * kx, (np.asarray(lat) - LAT0) * ky], axis=-1)


def to_latlon(east, north):
    kx, ky = metres_per_degree()
    return LAT0 + np.asarray(north) / ky, LON0 + np.asarray(east) / kx


def level_rotation(gravity):
    up = np.asarray(gravity, dtype=np.float64)
    up = up / np.linalg.norm(up)
    target = np.array([0.0, 0.0, 1.0])
    cross = np.cross(up, target)
    sine = np.linalg.norm(cross)
    cosine = float(up @ target)
    if sine < 1e-12:
        return np.eye(3)
    k = cross / sine
    skew = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + sine * skew + (1 - cosine) * skew @ skew


def rigid_2d(source, target):
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    covariance = (source - source_mean).T @ (target - target_mean)
    u, s, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[1] = -vt[1]
        rotation = vt.T @ u.T
    return rotation, target_mean - source_mean @ rotation.T
