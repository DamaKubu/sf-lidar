import numpy as np
from ouster.sdk import core, open_source

IMAGE_FIELDS = ["RANGE", "SIGNAL", "REFLECTIVITY", "NEAR_IR", "RGB"]
COLOUR_FIELD = "RGB"
NS_PER_S = 1e9


def open_recording(path):
    return open_source(path)


def lidar_frame(source, index):
    return source[index][0]


def frame_count(source):
    return len(source)


def destaggered(frame, name):
    return core.destagger(frame.sensor_info, frame.field(name))


def colour_image(frame):
    rgb = destaggered(frame, COLOUR_FIELD).astype(np.float32)
    if frame.field(COLOUR_FIELD).dtype == np.uint8:
        return rgb / 255.0
    high = np.percentile(rgb, 99)
    if high <= 0:
        return rgb
    return np.clip(rgb / high, 0.0, 1.0)


def normalised_image(frame, name):
    if name == COLOUR_FIELD:
        return colour_image(frame)
    image = destaggered(frame, name).astype(np.float32)
    high = np.percentile(image, 99)
    if high <= 0:
        return image
    return np.clip(image / high, 0.0, 1.0)


def points(frame):
    lut = core.XYZLut(frame.sensor_info)
    xyz = lut(frame.field("RANGE")).reshape(-1, 3)
    valid = frame.field("RANGE").reshape(-1) > 0
    return xyz, valid


def point_colours(frame):
    if not frame.has_field(COLOUR_FIELD):
        return None
    rgb = frame.field(COLOUR_FIELD).astype(np.float32).reshape(-1, 3)
    if frame.field(COLOUR_FIELD).dtype == np.uint8:
        return rgb / 255.0
    return np.clip(rgb / max(np.percentile(rgb, 99), 1e-6), 0.0, 1.0)


def duration_seconds(source):
    first = lidar_frame(source, 0).timestamp
    last = lidar_frame(source, frame_count(source) - 1).timestamp
    return (last[last > 0].max() - first[first > 0].min()) / NS_PER_S
