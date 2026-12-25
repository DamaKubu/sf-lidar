"""Final video: every lidar shot. Each is a function of the local time t (seconds from its cut) that returns a finished
1920 x 1080 frame. Times inside a shot follow the words being said (fv_script.py)."""
from functools import lru_cache

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, median_filter

import fv_script
from fv_kit import (AMBER, Camera, BLUE, CYAN, GREEN, H, INK, NIGHT, OUT, RED, SCENE, SOFT, VIOLET, W, Canvas, Paint, Type, above_camera, aim,
                    blend_camera, ease, finish, linear, mix, street, vignette)

CAR_M, GAP_M, RIDER_M, DOOR_M = 1.85, 0.91, 0.79, 1.0
LINES = fv_script.timed()
QUALITY = {"scale": 1.0}
NOTE = 33   # secondary mono type: 37 px on screen
FOCUS = (15.0, -95.0)   # middle of the tracked streets on the drone map
ROSE = (255, 140, 130)
LIGHT = {"chinatown": 3.3, "brake_lights": 3.4, "embarcadero": 4.6}


QUEUE = (106.0, 167.0)   # recording time and place of the queue shot


def said(line, share=0.0):
    """Global time at which a share of a line (by letters) has been said."""
    _, a, b, _ = LINES[line]
    return a + (b - a) * share


def word(line, fragment):
    text = LINES[line][3]
    return said(line, text.index(fragment) / len(text))


@lru_cache(None)
def canvas(width=W, height=H):
    return Canvas(width, height, QUALITY["scale"])


def shoot(place, camera, low, high, t=None, width=W, height=H, sky="day", fog=900.0, paint=None, **kw):
    c = canvas(width, height)
    c.draw(camera, place.layers(camera, low, high, t, **kw))
    image = c.resolve(sky, fog=fog, exposure=LIGHT.get(place.drive, 3.3))
    if paint is not None:
        p = Paint(c, camera)
        paint(p)
        image = p.apply(image)
    return finish(vignette(image), (width, height))


def tag(type_, name, note, alpha=1.0, x=84, y=78, note_size=27):
    """Street name, top left: the same everywhere."""
    type_.text((x, y), name, 54, INK, alpha)
    type_.text((x + 2, y + 70), note, note_size, INK, alpha, mono=True)


# ------------------------------------------------------------------ flights with the live scan

def ride(place, t_scan, ahead=2.0, side=-0.4, up=1.75, look=16.0, look_up=1.5, fov=66.0):
    s = place.ego(t_scan) + ahead
    return s, aim(place.world(s, side, up), place.world(s + look, side * 0.3, look_up), fov)


def flight(drive, t0, name, note, titled=False, **kw):
    def frame(t, _):
        place = street(drive)
        s, camera = ride(place, t0 + t, **kw)
        type_ = Type(shoot(place, camera, s - 2, s + 230, t0 + t))
        tag(type_, name, note, 1.0 if titled else ease(t, 0.1, 0.6), note_size=NOTE)
        return type_.done()
    return frame


JACKSON_FROM = 75.6
jackson = flight("chinatown", JACKSON_FROM, "Jackson Street", "Chinatown · Ouster Rev8, native colour", titled=True)
gough = flight("brake_lights", 4.2, "Gough Street", "Ouster Rev8, native colour", up=1.9)
embarcadero = flight("embarcadero", 3.2, "The Embarcadero", "Ouster Rev8, native colour", up=1.9)


# ------------------------------------------------------------------ the hook: riding in the door zone, inside the Rev8 scan

HOOK_START, HOOK_MPS = 243.6, 4.2   # the rider's first station and speed
DOOR_AT, DOOR_D = 256.7, -2.12      # hinge of the driver's door of the parked car at 253-258 m
HOOK_SWAP = (7.95, 8.45)            # dissolve to the plain Rev8 street on "This is Jackson Street"
LAYER_DEPTH_M = 64.0


def hook_rider(t):
    """Station and offset: in the door zone, out round the open door, back in, and held there by the passing car."""
    s = HOOK_START + HOOK_MPS * t
    out = ease(s, DOOR_AT - 9.5, DOOR_AT - 3.0) * (1 - ease(s, DOOR_AT + 1.5, DOOR_AT + 8.0))
    return s, -1.5 + 0.95 * out


def hook_car(t):
    return HOOK_START + HOOK_MPS * 5.7 + 7.0 * (t - 5.7), 0.62


def hook_view(t):
    place = street("chinatown")
    s, d = hook_rider(t)
    low = ease(t, 0.6, 4.2)
    return place.world(s - 5.6, 0.3 - 0.8 * low, 1.95), place.world(s + 9.0, -0.35, 0.95), 62.0


def hook_plan():
    """Where everything is in each frame, for fv_hook_layer.mjs (metres, map frame)."""
    place = street("chinatown")
    frames = []
    for k in range(int((HOOK_SWAP[1] + 0.1) * 30)):
        t = k / 30
        eye, target, fov = hook_view(t)

        def item(s, d, turn=0.0):
            a, b = place.world(s - 0.8, d), place.world(s + 0.8, d)
            t_ = place.tangent(s)
            return {"at": place.world(s, d).tolist(), "yaw": float(np.arctan2(-t_[0], t_[1]) + turn), "pitch": float(np.arctan((b[2] - a[2]) / 1.6))}
        s, d = hook_rider(t)
        slip = (hook_rider(t + 0.1)[1] - hook_rider(t - 0.1)[1]) / 0.2
        rider = {**item(s, d, np.arctan2(slip, HOOK_MPS)), "lean": float(slip * 0.09), "spin": s / 0.29, "crank": 2 * np.pi * 1.15 * t}
        cs, cd = hook_car(t)
        car = {**item(cs, cd), "spin": cs / 0.33}
        door = {**item(DOOR_AT, DOOR_D), "open": 1.15 * ease(t, 0.75, 1.5)}
        frames.append({"eye": eye.tolist(), "target": target.tolist(), "fov": fov, "rider": rider, "car": car, "door": door})
    return frames


def hook_street(t):
    place = street("chinatown")
    eye, target, fov = hook_view(t)
    camera = aim(eye, target, fov)
    c = canvas()
    s = hook_rider(t)[0]
    c.draw(camera, place.layers(camera, s - 7, 306), size=0.5)
    image = c.resolve("day", fog=900, exposure=3.3)
    shadow = Paint(c, camera)
    cs, cd = hook_car(t)
    for at, off, length, half in ((s, hook_rider(t)[1], 0.8, 0.22), (cs, cd, 2.2, 0.85)):
        if at + length > s - 5:
            for grow in (0.75, 0.9, 1.05, 1.2):
                shadow.road(place, at - length * grow, at + length * grow, off - half * grow, off + half * grow, (0, 0, 0), 0.24, up=0.03, slack=0.3)
    image = shadow.apply(image)
    name = f"{int(round(t * 30)):04d}.png"
    colour = cv2.imread(str(SCENE / "hook" / f"c{name}"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
    depth = cv2.imread(str(SCENE / "hook" / f"d{name}"), cv2.IMREAD_UNCHANGED).astype(np.float32)
    z = (depth[..., 2] + depth[..., 1] / 255) / 255 * LAYER_DEPTH_M
    z = np.where(depth[..., 3] > 0, z, cv2.erode(np.where(depth[..., 3] > 0, z, 1e4), np.ones((3, 3), np.uint8)))
    if z.shape != c.zbuf.shape:
        size = (c.width, c.height)
        z, colour = cv2.resize(z, size, interpolation=cv2.INTER_NEAREST), cv2.resize(colour, size, interpolation=cv2.INTER_AREA)
    front = np.clip((c.zbuf - z + 0.25) * 6, 0, 1) * colour[..., 3]
    paint = 0.82 * colour[..., 2::-1] ** 2.2
    image = image * (1 - front[..., None]) + paint * front[..., None]
    return finish(vignette(image))


def hook(t, now):
    swap = ease(now, *HOOK_SWAP)
    image = hook_street(now) if swap < 1 else None
    if swap > 0:
        place = street("chinatown")
        scan = JACKSON_FROM + now - word(2, "built from")
        s, camera = ride(place, scan)
        plain = shoot(place, camera, s - 2, s + 230, scan)
        image = plain if image is None else cv2.addWeighted(image, 1 - swap, plain, swap, 0)
    type_ = Type(image)
    a = ease(now, 0.2, 0.6) * (1 - ease(now, HOOK_SWAP[0] - 0.35, HOOK_SWAP[0]))
    tag(type_, "Ouster Rev8 scan", "bike, moving car and open door added from my game", a, note_size=NOTE)
    tag(type_, "Jackson Street", "Chinatown · Ouster Rev8, native colour", ease(now, HOOK_SWAP[1], HOOK_SWAP[1] + 0.35), note_size=NOTE)
    return type_.done()


# ------------------------------------------------------------------ the 4.55 m sum, painted on the road

@lru_cache(None)
def edges(drive):
    st = street(drive).stations
    left = st["left_car_inner_m"].fillna(st["left_curb_m"]).interpolate(limit_direction="both").rolling(9, center=True, min_periods=1).min()
    right = st["right_car_inner_m"].fillna(st["right_curb_m"]).interpolate(limit_direction="both").rolling(9, center=True, min_periods=1).min()
    return st["s"].to_numpy(), gaussian_filter1d(left.to_numpy(), 6), gaussian_filter1d(right.to_numpy(), 6)


PARTS = [("door", DOOR_M, AMBER), ("car", CAR_M, BLUE), ("3 ft gap", GAP_M, (232, 238, 246)), ("me", RIDER_M, GREEN), ("door", DOOR_M, AMBER)]


def sum_on_road(place, camera, s_bar, shown, right_parked=True, left_parked=True, start=None):
    """Lays door | car | gap | rider | door across the street from the right parked line (or from start); returns painter and labels."""
    s, left, right = edges(place.drive)
    r = float(np.interp(s_bar, s, right))
    l = float(np.interp(s_bar, s, left))
    spots, d = [], -r if start is None else start
    order = [4, 3, 2, 1, 0]
    for k in order:
        name, width, colour = PARTS[k]
        if k == 4 and not right_parked:
            d += 0.3 if start is None else 0.0
            continue
        if k == 0 and not left_parked:
            continue
        over = d + width > l + 0.05
        spots.append((k, d, d + width, RED if over and k == 0 else colour, name, width, over))
        d += width

    def paint(p):
        for k, d0, d1, colour, _, _, over in spots:
            x = shown[k]
            if x > 0.01:
                grow = 3.6 * x
                p.road(place, s_bar - grow / 2, s_bar + grow / 2, d0 + 0.03, d1 - 0.03, colour, 0.82 * x, up=0.05, step=0.6)

    def label(type_):
        for k, d0, d1, colour, name, width, over in spots:
            x = shown[k]
            if x > 0.05:
                q = camera.project(place.world(s_bar - 2.0, (d0 + d1) / 2, 0.05), W, H)
                y = q[1] + 14
                type_.text((q[0], y), f"{width:.2f}", 50, INK, x, "ma")
                type_.text((q[0], y + 54), name, 40, (255, 150, 140) if colour == RED else colour, x, "ma", weight=600)
    return paint, label, l + r, d > l + 0.05


SUM_AT = 91.6   # parked cars measured here: 3.17 m right and 2.42 m left of the recording car's path, so all five strips fit


def jackson_sum(t, now):
    place = street("chinatown")
    s = SUM_AT - 10.4 + 0.2 * t
    camera = aim(place.world(s, -0.4, 4.9), place.world(s + 10.2, -0.4, 0.0), 62)
    doors = word(4, "a metre for each")
    at = {3: word(4, "me legally") - 0.1, 1: word(4, "the car's width"), 2: word(4, "three feet"), 4: doors - 0.1, 0: doors + 0.15}
    shown = {k: ease(now, v, v + 0.45) for k, v in at.items()}
    paint, label, _, _ = sum_on_road(place, camera, SUM_AT, shown, start=-3.17)
    type_ = Type(shoot(place, camera, s - 2, s + 200, None, paint=paint))
    tag(type_, "Room to pass a cyclist", "California 3-foot law + 1 m for car doors", note_size=33)
    label(type_)
    return type_.done()


def gough_fit(t, now):
    place = street("brake_lights")
    at = 68.6
    s = at - 10.6 + 0.6 * t
    camera = aim(place.world(s, -3.4, 4.6), place.world(s + 10.0, -3.6, 0.0), 62)
    shown = {k: ease(t, 0.05, 0.5) for k in range(5)}
    paint, label, _, _ = sum_on_road(place, camera, at, shown, True, False, start=-6.11)
    type_ = Type(shoot(place, camera, s - 2, s + 200, None, paint=paint))
    tag(type_, "Gough Street", "17.0 m kerb to kerb", note_size=33)
    label(type_)
    type_.text((W - 84, 78), "fits: 100 %", 54, GREEN, ease(t, 0.25, 0.7), "ra")
    return type_.done()


def embarcadero_fit(t, now):
    """The sunny stretch: the rider in the green bike lane, the passing car in the lane next to it."""
    place = street("embarcadero")
    s = 47.6 + 3.8 * t
    camera = aim(place.world(s, -5.2, 4.2), place.world(s + 9.6, -4.4, 0.0), 62)
    shown = {k: ease(t, 0.05, 0.5) for k in range(5)}
    paint, label, _, _ = sum_on_road(place, camera, s + 9.6, shown, False, False, start=-6.4)
    type_ = Type(shoot(place, camera, s - 2, s + 200, 2.7 + t, paint=paint))
    tag(type_, "The Embarcadero", "14.8 m on the scanned side", note_size=33)
    label(type_)
    type_.text((W - 84, 78), "fits: 100 %", 54, GREEN, ease(t, 0.25, 0.7), "ra")
    return type_.done()


# ------------------------------------------------------------------ Jackson from above: parked cars, free lane, one side cleared

def car_colour(place, a, b, rgb, amount, side=None, colour=AMBER):
    car = place.car[a:b]
    hit = (car >= 0) & (place.above[a:b] < 2.4)
    if side is not None:
        hit &= (place.d[a:b] > 0) == (side == "left")
    level = rgb[hit] @ np.array([0.3, 0.59, 0.11], np.float32)
    rgb[hit] = rgb[hit] * (1 - amount) + amount * (0.22 + 1.3 * level[:, None]) * linear(colour)
    return hit


def rising(place, s, x):
    """From rider height to straight down: the same spot on the road stays in the middle while the view tips over and turns."""
    tip, turn = np.radians(6 + 84 * x), np.radians(90 * ease(x, 0.25, 1.0))
    t = mix(place.tangent(s), place.tangent(118.0), x)
    heading = np.array([t[0] * np.cos(turn) - t[1] * np.sin(turn), t[0] * np.sin(turn) + t[1] * np.cos(turn), 0.0])
    heading /= np.linalg.norm(heading)
    forward = np.cos(tip) * heading - np.sin(tip) * np.array([0, 0, 1.0])
    above = np.sin(tip) * heading + np.cos(tip) * np.array([0, 0, 1.0])
    distance = 14 + 81 * x ** 1.5
    centre = mix(place.world(s + 14, 0, 0.9), place.world(118.0, 0, 0), x)
    return Camera(centre - forward * distance, centre, 66 - 8 * x, up=above)


def jackson_above(t, now):
    place = street("chinatown")
    t_fill, t_line, t_quarter, t_lift, t_whole = said(6, 0.1), said(7, 0.0), word(7, "on only about"), said(8, 0.1), word(8, "there's room")
    start = LINES[6][1] - 0.35
    scan = 90.6 + 0.8 * t
    s0 = 129.0 + 5.0 * t * (1 - 0.5 * ease(t, 0, 4))
    x = ease(now, start + 0.1, t_line - 0.02)
    low = rising(place, s0, x)
    near = above_camera(place, 118.0, 0.0, 95.0, 58.0)
    glide = ease(now, t_line - 0.02, t_lift + 0.6)
    wide = above_camera(place, 72.0 + 160.0 * glide, 0.0, 122.0, 58.0)
    close = above_camera(place, 232.0, 0.0, 66.0, 58.0)
    if now < t_line:
        camera = low
    elif now < t_lift - 0.5:
        camera = blend_camera(near, wide, ease(now, t_line - 0.02, t_line + 1.8))
    else:
        camera = blend_camera(wide, close, ease(now, t_lift - 0.5, t_lift + 2.4))
        drift = -26.0 * ease(now, t_lift + 1.6, t_lift + 7.5)
        camera.eye = camera.eye + place.tangent(232) * drift
    amber = ease(now, t_fill, t_fill + 0.4)
    sweep = 60 + 260 * ease(now, t_fill, t_fill + 2.4)
    lift = np.clip((now - t_lift - 0.35) / 2.0, 0, 1.3)
    cut = 40 - 36.2 * ease(now, start + 0.6, start + 2.8) if now < t_line else 3.8

    def edit(a, b, parts):
        xyz, normal, planar, radius, rgb = parts
        s = place.s[a:b]
        quiet = 1 - 0.42 * ease(now, t_fill, t_fill + 1.2)
        rgb *= quiet
        near_cars = car_colour(place, a, b, rgb, 0.0)
        level = np.clip((sweep - np.abs(s - 118) * 2) / 12, 0, 1) * amber
        w = (level * near_cars)[:, None].astype(np.float32) * 0.9
        grey = rgb @ np.array([0.3, 0.59, 0.11], np.float32)
        rgb[:] = rgb * (1 - w) + w * (0.26 + 1.6 * grey[:, None]) * linear(AMBER)
        keep = None
        if lift > 0:
            car = np.array(place.car[a:b])
            gone = (car >= 0) & (place.d[a:b] < 0)
            order = (car * 37 % 100) / 100 * 0.45
            y = np.clip((lift - order) / 0.75, 0, 1) ** 2
            xyz[gone, 2] += (26 * y[gone]).astype(np.float32)
            dust = (np.arange(len(car)) * 7919 % 1000) / 1000
            keep = ~(gone & (dust < y * 1.15))
            shadow = gone | ((place.d[a:b] < -1.9) & (place.d[a:b] > -5.2) & (place.above[a:b] < 0.1))
            rgb[shadow & ~gone] = np.maximum(rgb[shadow & ~gone], 0.05)
        return [xyz, normal, planar, radius, rgb], keep

    st = place.stations
    e_s, left, right = edges("chinatown")
    lit = ease(now, t_line - 0.1, t_line + 0.8)
    camera_s = 72 + 160 * glide - 150 * (1 - lit) if now < t_lift else 400
    whole = ease(now, t_whole - 0.5, LINES[8][2] - 0.6)

    def paint(p):
        reach = camera_s + 85
        ok = st["pass_as_is"].astype(str).eq("True").to_numpy() & ~st["in_zone"].to_numpy()
        measured = ~st["in_zone"].to_numpy()
        for mask, colour, alpha in ((ok, GREEN, 0.9 * (1 - whole)), (measured & ~ok, RED, 0.42)):
            if whole > 0 and colour == RED:
                alpha *= 1 - whole
            for a, b in runs(mask):
                s0, s1 = st["s"].iloc[a] - 0.25, min(st["s"].iloc[b - 1] + 0.25, reach)
                if s1 > s0 and lit > 0:
                    n = int(np.ceil(s1 - s0)) + 1
                    grid = np.linspace(s0, s1, n)
                    p.road(place, s0, s1, -np.interp(grid, e_s, right) + 0.15, np.interp(grid, e_s, left) - 0.15, colour, alpha, step=(s1 - s0) / (n - 1), slack=0.8)
        if whole > 0:
            for a, b in runs(measured):
                s0, s1 = st["s"].iloc[a] - 0.25, st["s"].iloc[b - 1] + 0.25
                s1 = min(s1, 150 + 170 * whole)
                if s1 > s0:
                    n = int(np.ceil(s1 - s0)) + 1
                    grid = np.linspace(s0, s1, n)
                    curb = np.interp(grid, st["s"], st["right_curb_m"].interpolate(limit_direction="both"))
                    p.road(place, s0, s1, -curb + 0.2, np.interp(grid, e_s, left) - 0.15, GREEN, 0.9 * min(1, whole * 3), step=(s1 - s0) / (n - 1), slack=0.8)

    c = canvas()
    # looking down there is no sky: fade the backdrop to near black as the camera tips over
    c.draw(camera, place.layers(camera, -5, 330, scan if x < 0.55 else None, cut=cut, edit=edit), size=0.6 if x > 0.5 else 0.52)
    image = c.resolve("day", fog=520 + 4000 * x)
    if x > 0:
        covered = np.clip(c.wsum * 4, 0, 1)[..., None]
        dark = image * covered + NIGHT * 1.6 * (1 - covered)
        image = image * (1 - x) + dark * x
    p = Paint(c, camera)
    paint(p)
    image = p.apply(image)
    type_ = Type(finish(image))
    tag(type_, "Jackson Street", "308 m of Chinatown, from above" if x > 0.5 else "Chinatown · Ouster Rev8, native colour", note_size=NOTE)
    a1 = ease(now, t_fill + 0.7, t_fill + 1.2) * (1 - ease(now, t_line - 0.1, t_line + 0.3))
    type_.text((W - 84, 78), "36 % of the road", 66, AMBER, a1, "ra")
    type_.text((W - 84, 160), "is parked cars", 40, INK, a1, "ra", weight=500)
    a2 = ease(now, t_quarter - 0.2, t_quarter + 0.3) * (1 - ease(now, t_lift - 0.2, t_lift + 0.2))
    type_.text((W - 84, 78), "17 % of the length", 66, GREEN, a2, "ra")
    type_.text((W - 84, 160), "has room to pass clear of the doors", 40, INK, a2, "ra", weight=500)
    a3 = ease(now, t_lift + 0.4, t_lift + 0.9)
    a4 = ease(whole, 0.75, 1.0)
    type_.text((W - 84, 78), "100 % of the length", 66, GREEN, a4, "ra")
    type_.text((W - 84, 160), "has room to pass", 40, INK, a4, "ra", weight=500)
    type_.text((86, 206), "what if: parking removed on one side (graphic)", NOTE, AMBER, a3, mono=True)
    return type_.done()


def runs(mask):
    m = np.r_[False, np.asarray(mask, bool), False]
    change = np.flatnonzero(m[1:] != m[:-1])
    return list(zip(change[::2], change[1::2]))


# ------------------------------------------------------------------ the drives at the speed they were driven

def drive_shot(drive, t0, name, median, colour, up=1.9, ahead=2.0):
    def frame(t, now):
        place = street(drive)
        scan = t0 + t
        s, camera = ride(place, scan, ahead=ahead, up=up)
        type_ = Type(shoot(place, camera, s - 2, s + 230, scan))
        tag(type_, name, "recording car, real speed", note_size=NOTE)
        speed_dial(type_, place.kmh(scan), median, colour)
        return type_.done()
    return frame


def speed_dial(type_, kmh, median, colour, x=W - 84, y=74, small=False):
    big = 92 if small else 132
    type_.text((x, y), f"{kmh:.0f}", big, colour, 1, "ra")
    type_.text((x, y + big * 1.12), "km/h now", NOTE, INK, 1, "ra", mono=True)
    type_.text((x, y + big * 1.12 + 46), f"median {median}", NOTE, INK, 1, "ra", mono=True)


gough_drive = drive_shot("brake_lights", 14.8, "Gough Street", "25", CYAN)
embarcadero_drive = drive_shot("embarcadero", 11.6, "The Embarcadero", "24", CYAN)
jackson_drive = drive_shot("chinatown", 132.4, "Jackson Street", "13.5", AMBER, ahead=2.0)


# ------------------------------------------------------------------ chart: city speed survey

CHART_BACK = (13, 17, 25)
BAND_EDGES = [5, 10, 13, 16, 20, 28.5]
BAND_WORDS = ["under 10 m", "10-13", "13-16", "16-20", "20 m and over"]
DRIVES = [("Jackson", 9.9, 13.5, "13.5", "lm"), ("Embarcadero", 14.8, 24, "24", "ma"), ("Gough", 17.0, 25, "25", "lm")]


@lru_cache(None)
def survey():
    """Survey points in the order they land, and the median speed per width band (tools/citywide_speed.py)."""
    table = pd.read_csv(OUT / "citywide" / "speed_vs_width.csv").sort_values("width_m")
    width, speed = table.width_m.to_numpy(), table.speed_kmh.to_numpy()
    band = np.digitize(width, BAND_EDGES[1:-1])
    return width, speed, band, [float(np.median(speed[band == k])) for k in range(5)]


class Plot:
    """Smooth, sub-pixel marks on a flat frame."""
    def __init__(self):
        self.image = np.empty((H, W, 3), np.float32)
        self.image[:] = CHART_BACK

    def shape(self, box, colour, alpha, draw):
        x0, y0, x1, y1 = max(int(box[0]) - 3, 0), max(int(box[1]) - 3, 0), min(int(box[2]) + 4, W), min(int(box[3]) + 4, H)
        if alpha <= 0.004 or x1 <= x0 or y1 <= y0:
            return
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        draw(mask, lambda x, y: (int(round((x - x0) * 16)), int(round((y - y0) * 16))))
        m = mask[..., None].astype(np.float32) / 255 * alpha
        self.image[y0:y1, x0:x1] = self.image[y0:y1, x0:x1] * (1 - m) + np.array(colour, np.float32) * m

    def poly(self, points, colour, alpha=1.0):
        p = np.array(points, float)
        self.shape((*p.min(0), *p.max(0)), colour, alpha, lambda m, at: cv2.fillPoly(m, [np.array([at(*q) for q in p], np.int32)], 255, cv2.LINE_AA, 4))

    def bar(self, x0, y0, x1, y1, colour, alpha=1.0):
        self.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], colour, alpha)

    def dot(self, x, y, r, colour, alpha=1.0, thick=-1):
        self.shape((x - r - 2, y - r - 2, x + r + 2, y + r + 2), colour, alpha, lambda m, at: cv2.circle(m, at(x, y), int(r * 16), 255, thick, cv2.LINE_AA, 4))

    def done(self):
        return (self.image + 0.5).astype(np.uint8)


def chart(t, now):
    """Our three drives first, then the axes pull back and the city's 200 surveys land around them; the band medians rise on the words."""
    width, speed, band, medians = survey()
    plot = Plot()
    left, right, floor, top = 190, 1470, 850, 236
    w0, w1, v1 = 8 - 3 * ease(t, 0.8, 1.7), 19 + 9.5 * ease(t, 0.9, 3.2), 32 + 31 * ease(t, 0.8, 2.3)
    px = lambda w: left + (w - w0) / (w1 - w0) * (right - left)
    py = lambda v: floor - v / v1 * (floor - top)
    t_limit, t_34, t_44 = word(11, "The posted limit"), word(12, "about 34"), word(12, "about 44")
    rise = [t_34 - 0.25] + [t_34 + (t_44 - t_34) * k / 4 for k in (1.15, 2.0, 2.85)] + [t_44 - 0.25]
    up = [ease(now, r, r + 0.9) for r in rise]
    named = ease(now, t_34 - 0.5, t_34 + 0.1)
    tints = [AMBER, BLUE, BLUE, BLUE, RED]
    open_ = ease(t, -0.35, 0.12)
    for v in range(0, 70, 10):
        shown = open_ * np.clip((v1 + 0.5 - v) / 3, 0, 1)
        plot.bar(left, py(v) - 1, left + (right - left) * open_, py(v) + 1, (46, 54, 68) if v else (92, 104, 122), shown)
    for k in range(5):
        a, b, y = px(BAND_EDGES[k]) + 3, px(BAND_EDGES[k + 1]) - 3, py(medians[k] * up[k])
        plot.bar(a, y, b, floor - 1, tints[k], 0.17 * min(up[k] * 4, 1))
    x_limit = ease(now, t_limit, t_limit + 0.9)
    plot.bar(left, py(40.23) - 1.5, left + (right - left) * x_limit, py(40.23) + 1.5, INK, 0.85 * min(x_limit * 20, 1))
    first, span = 1.7, 3.1
    for rank in range(len(width)):
        age = t - first - span * rank / len(width)
        if age <= 0:
            continue
        fall = np.clip(age / 0.42, 0, 1)
        x, y = px(width[rank]), py(speed[rank]) - 70 * (1 - fall ** 2)
        k = band[rank]
        on = up[k]
        colour = mix(mix(BLUE, tints[k], on), INK, 0.75 * (1 - ease(age, 0.35, 0.9)))
        quiet = 1 - 0.35 * named * (k in (1, 2, 3))
        ring = np.clip((age - 0.42) / 0.45, 0, 1)
        if 0 < ring < 1:
            plot.dot(x, y, 8 + 18 * ring, BLUE, 0.6 * (1 - ring), 2)
        plot.dot(x, y, 9.5, CHART_BACK, 0.9 * fall)
        plot.dot(x, y, 7.5 + 1.0 * on * (k in (0, 4)), colour, 0.95 * fall * quiet)
    for k in range(5):
        a, b, y = px(BAND_EDGES[k]) + 3, px(BAND_EDGES[k + 1]) - 3, py(medians[k] * up[k])
        strong = k in (0, 4)
        plot.bar(a, y - 6, b, y + 6, CHART_BACK, 0.7 * min(up[k] * 4, 1))
        plot.bar(a, y - (4 if strong else 3), b, y + (4 if strong else 3), tints[k], min(up[k] * 4, 1))
    for n, (name, w, v, _, _) in enumerate(DRIVES):
        a = ease(t, -0.5 + 0.12 * n, -0.1 + 0.12 * n)
        x, y, r = px(w), py(v) - 60 * (1 - a), 17
        for size, colour in ((r + 4, CHART_BACK), (r, INK)):
            plot.poly([(x, y - size), (x + size, y), (x, y + size), (x - size, y)], colour, a)

    type_ = Type(plot.done())
    tag(type_, "Wider streets, faster cars", "200 city speed surveys, San Francisco 2016 (DataSF)", ease(t, -0.35, 0.12), note_size=NOTE)
    for v in range(10, 70, 10):
        type_.text((left - 22, py(v)), f"{v}", NOTE, INK, open_ * np.clip((v1 + 0.5 - v) / 3, 0, 1), "rm", mono=True, shadow=False)
    type_.text((left - 22, floor), "km/h", NOTE, INK, open_, "rm", mono=True, shadow=False)
    for w in (5, 10, 15, 20, 25):
        inside = np.clip((px(w) - left + 30) / 30, 0, 1) * np.clip((right + 30 - px(w)) / 30, 0, 1)
        type_.text((px(w), floor + 24), f"{w} m", NOTE, INK, open_ * inside * (1 - named), "ma", mono=True, shadow=False)
    for k in range(5):
        middle = (px(BAND_EDGES[k]) + px(BAND_EDGES[k + 1])) / 2
        strong = k in (0, 4)
        type_.text((middle, floor + 24), BAND_WORDS[k], NOTE, INK, named, "ma", mono=True, shadow=False)
        size = 104 if strong else 58
        type_.text((middle, floor - 14), f"{medians[k]:.0f}", size, tints[k] if strong else INK, ease(now, rise[k] + 0.2, rise[k] + 0.7), "ms", shadow=False)
    type_.text((right, floor + 72), "kerb-to-kerb width (city estimate)", NOTE, INK, open_, "ra", mono=True, shadow=False)
    type_.text((left, floor + 72), "median per band", NOTE, INK, named, "la", mono=True, shadow=False)
    for n, (name, w, v, words, side) in enumerate(DRIVES):
        a = ease(t, -0.45 + 0.12 * n, -0.05 + 0.12 * n)
        type_.text((px(w) + 30, py(v)) if side == "lm" else (px(w), py(v) + 26), f"{name} {words}", 38, INK, a, side)
    x = right + 26
    type_.text((x, py(40.23) - 26), "posted limit", NOTE, INK, x_limit, "lm", mono=True, shadow=False)
    type_.text((x, py(40.23) + 18), "usually 25 mph", NOTE, INK, x_limit, "lm", mono=True, shadow=False)
    type_.text((x, py(40.23) + 62), "(40 km/h)", NOTE, INK, x_limit, "lm", mono=True, shadow=False)
    for size, y, words in ((0, py(20) - 18, "Rev8 drives:"), (0, py(20) + 26, "lidar width,"), (0, py(20) + 70, "median speed,"), (0, py(20) + 114, "with queues")):
        type_.text((x + 34, y), words, NOTE, INK, open_, "lm", mono=True, shadow=False)
    y = py(20) - 18
    type_.draw.polygon([(x + 10, y - 12), (x + 22, y), (x + 10, y + 12), (x - 2, y)], fill=(*INK, int(255 * open_)))
    return type_.done()


# ------------------------------------------------------------------ the drone

class Drone:
    def __init__(self, kind):
        load = lambda n: np.load(SCENE / f"drone_{kind}_{n}.npy", mmap_mode="r")
        self.xyz, self.radius, self.normal, self.planar = load("xyz"), load("radius"), load("normal"), load("planar")
        rgb, self.street = np.array(load("rgb")), np.array(load("street"))
        self.rgb = rgb
        ground = self.street & (np.asarray(load("above")) < 0.4)
        level = np.median(rgb[ground], axis=0)
        self.rgb[self.street] *= (level.mean() / level) ** 0.9 * 0.12 / level.mean()
        self.rgb[~self.street] *= 0.42
        if kind == "wide":
            self.rgb[self.street] *= 0.5
        self.rgb = np.clip(self.rgb, 0, 1.2).astype(np.float32)
        self.level = float(np.median(np.asarray(self.xyz)[ground][:, 2]))
        self.ground_xyz = np.asarray(self.xyz)[ground][::7]
        if kind == "cross":
            self.lowest()

    def lowest(self):
        """The road seen twice at slightly different heights: only the lower surface stays."""
        xyz = np.asarray(self.xyz)
        cell = np.floor((xyz[:, :2] - xyz[:, :2].min(axis=0)) / 0.5).astype(int)
        shape = cell.max(axis=0) + 1
        near = self.street & (np.asarray(np.load(SCENE / "drone_cross_above.npy", mmap_mode="r")) < 0.5)
        level = np.full(shape, np.inf)
        np.minimum.at(level, (cell[near, 0], cell[near, 1]), xyz[near, 2])
        index = distance_transform_edt(np.isinf(level), return_distances=False, return_indices=True)
        floor = median_filter(level[tuple(index)], 5)
        keep = ~near | (xyz[:, 2] < floor[cell[:, 0], cell[:, 1]] + 0.12)
        self.xyz, self.radius, self.normal, self.planar, self.rgb, self.street = (np.ascontiguousarray(np.asarray(v)[keep]) for v in (self.xyz, self.radius, self.normal, self.planar, self.rgb, self.street))

    def layers(self):
        return [(self.xyz, self.normal, self.planar, self.radius, self.rgb)]


@lru_cache(None)
def drone(kind):
    return Drone(kind)


@lru_cache(None)
def tracks():
    from scipy.spatial import cKDTree
    table = pd.read_csv(OUT / "drone_traffic" / "drone_tracks_final.csv")
    table = table[table["mover"] == "moving"]   # the study's 80 cars
    points = pd.read_csv(OUT / "drone_traffic" / "track_points.csv")
    place = drone("wide")
    tree = cKDTree(place.ground_xyz[:, :2])
    out = []
    for number, item in table.sort_values("t_start").reset_index(drop=True).iterrows():
        p = points[points["track"] == item["track"]].sort_values("t")
        if len(p) < 5:
            continue
        t = p["t"].to_numpy() - p["t"].iloc[0]
        w = 2.0
        x, y = gaussian_filter1d(p["x"].to_numpy(), w), gaussian_filter1d(p["y"].to_numpy(), w)
        _, near = tree.query(np.stack([x, y], 1), k=5)
        z = gaussian_filter1d(np.median(place.ground_xyz[near][:, :, 2], axis=1), 3) + 1.0
        out.append((t, np.stack([x, y, z], 1), item["width_2014_m"] >= WIDER_M))
    return out


WIDER_M = 13.0   # the study's split: 13.6-16.4 m against 11.8 m
WIDE_TINT, STANDARD_TINT = CYAN, (255, 208, 64)


@lru_cache(None)
def width_medians():
    """The study's own medians: (cars, km/h) on wider and on standard streets (drone_width_groups.csv)."""
    g = pd.read_csv(OUT / "drone_traffic" / "drone_width_groups.csv").set_index("street")
    row = lambda start: g[g.index.str.startswith(start)].iloc[0]
    return [(int(row(k)["n"]), float(row(k)["median_kmh"])) for k in ("wider (", "standard")]


def drone_shot(t, now):
    place = drone("wide")
    length = LINES[14][2] - LINES[13][1] + 0.6
    u = t / length
    turn = np.radians(-172 + 14 * u)
    focus = np.array([FOCUS[0], FOCUS[1], place.level])
    reach, height = 420 - 30 * ease(u, 0, 1), 820 - 60 * ease(u, 0, 1)
    camera = aim(focus + [reach * np.cos(turn), reach * np.sin(turn), height], focus, 50)
    c = canvas()
    c.draw(camera, place.layers(), size=0.6, tol=0.3)
    image = c.resolve("night", fog=9000, exposure=4.2)
    covered = np.clip(c.wsum * 4, 0, 1)[..., None]
    image = image * covered + NIGHT * 1.6 * (1 - covered)
    type_ = Type(finish(image))
    all_ = tracks()
    count = 0
    glow = np.zeros((H, W, 3), np.uint8)
    for k, (time_, xyz, wider) in enumerate(all_):
        age = (now - LINES[13][1] - 0.2 - 3.0 * k / len(all_)) * 1.8
        if age <= 0:
            continue
        count += 1
        colour = WIDE_TINT if wider else STANDARD_TINT
        done = min(age, time_[-1])
        n = np.searchsorted(time_, done)
        head = np.array([np.interp(done, time_, xyz[:, j]) for j in range(3)])
        line = np.vstack([xyz[:n], head])
        q = camera.project(line, W, H)[:, :2]
        cv2.polylines(glow, [np.round(q * 16).astype(np.int32)], False, colour, 15, cv2.LINE_AA, 4)
        type_.line(q, colour, 1.0, 9)
        spot = head
        if age > time_[-1]:
            again = (age - time_[-1]) % (time_[-1] + 0.8)
            spot = np.array([np.interp(again, time_, xyz[:, j]) for j in range(3)])
        q = camera.project(spot[None], W, H)
        type_.dot(q[-1][:2], 11, colour, 1, (255, 255, 255), 2)
    out = type_.done().astype(np.float32)
    out = np.clip(out + cv2.GaussianBlur(glow, (0, 0), 9) * 0.5, 0, 255).astype(np.uint8)
    type_ = Type(out)
    tag(type_, "Pacific Heights from a drone", "Ouster Rev8 · private lots masked", note_size=NOTE)
    type_.text((W - 84, 72), f"{min(count, 80)}", 120, INK, 1, "ra")
    type_.text((W - 84, 206), "cars tracked, shown together", NOTE, INK, 1, "ra", mono=True)
    start = word(14, "12 to 16")
    end = word(14, "the median")
    type_.box((56, 276, 624, 736), (8, 11, 18), 0.72 * ease(now, start - 0.2, start + 0.2), 18)
    for (cars, kmh), words, widths, tint, y in zip(width_medians(), ("wider streets", "standard streets"), ("13.6 to 16.4 m", "11.8 m"), (WIDE_TINT, STANDARD_TINT), (296, 512)):
        a = ease(now, start, start + 0.5)
        type_.text((84, y), words, 48, tint, a)
        type_.text((86, y + 58), f"{widths}, {cars} cars", NOTE, INK, a, mono=True)
        type_.text((84, y + 112), f"median {kmh:.1f} km/h", 48, INK, ease(now, end, end + 0.5))
    return type_.done()


# ------------------------------------------------------------------ friction: the Stockton crossing, live

def friction(t, now):
    """Stockton, people crossing in front of the stopped recording car, one kind of friction lit at a time."""
    u = ease(t, -1.0, 6.5)
    place = street("chinatown")
    camera = aim(place.world(25.0 + 5.0 * u, -0.6 + 0.8 * u, 2.1 + 2.6 * u), place.world(45.0, 0.2, 1.3 - 0.4 * u), 66)
    return friction_frame(place, camera, 50.0 + t, now, 24, "Jackson and Stockton")


def queue(t, now):
    place = street("chinatown")
    u = ease(t, -1.0, 4.5)
    camera = aim(place.world(QUEUE[1] + 6.0 * u, 0.2, 4.6 - 0.8 * u), place.world(QUEUE[1] + 27.0, 0.0, 0.6), 60)
    return friction_frame(place, camera, QUEUE[0] + t, now, QUEUE[1], "Jackson Street")


def friction_frame(place, camera, scan, now, low, name):
    marks = {"parked": word(15, "parked cars"), "people": word(15, "people"), "queues": word(15, "queues")}
    on = {k: ease(now, v - 0.1, v + 0.35) for k, v in marks.items()}
    c = canvas()

    def edit(a, b, parts):
        if on["parked"] > 0:
            car_colour(place, a, b, parts[4], 0.72 * on["parked"])
        return parts, None
    layers = place.layers(camera, low, 306, scan, edit=edit)
    if len(layers) > 1:
        xyz, normal, planar, radius, rgb = layers[1]
        people = live_people(place, scan)
        grey = rgb @ np.array([0.3, 0.59, 0.11], np.float32)
        level = on["people"]
        rgb[people] = rgb[people] * (1 - 0.75 * level) + 0.75 * level * (0.2 + 1.4 * grey[people, None]) * linear(CYAN)
    c.draw(camera, layers)
    type_ = Type(finish(vignette(c.resolve("day", fog=900, exposure=3.3))))
    tag(type_, name, "live scan, real time", note_size=NOTE)
    x = 84
    for key, words, colour in (("parked", "parked cars", AMBER), ("people", "people", CYAN), ("queues", "queues", VIOLET)):
        type_.text((x, 206), words, 48, colour, on[key])
        x += type_.width(words, 48) + 48
    if scan > 100:
        a = on["queues"]
        type_.text((W - 84, 74), f"{place.kmh(scan):.0f} km/h", 104, VIOLET, a, "ra")
        type_.text((W - 84, 200), "the recording car waited here 22 s", NOTE, INK, a, "ra", mono=True)
    return type_.done()


@lru_cache(None)
def kinds():
    e = pd.read_csv(OUT / "streets" / "rideability" / "chinatown" / "tracks_extent.csv")
    return dict(e.groupby("track_id")["class"].first())


def live_people(place, scan):
    """People among the moving points: by track, and at the crossings by height where a track is missing."""
    xyz, _, _, track = place.live_at(scan)
    kind = kinds()
    names = np.array([kind.get(int(k), "") for k in track])
    s, d, h = place.path.local(xyz.astype(float))
    people = (names == "pedestrian") | (names == "cyclist")
    loose = names == ""
    h = xyz[:, 2] - place.z(s)
    crossing_ = ((s > 32) & (s < 58)) | ((s > 178) & (s < 200))
    people |= loose & crossing_ & (h < 2.1)
    return people & (h < 2.3)


# ------------------------------------------------------------------ crossing 9 m and 14 m, side by side

WALK_MPS, FAST = 0.9, 2.0


def crossing(t, now):
    out = np.zeros((H, W, 3), np.uint8)
    half = W // 2
    clock = max(0.0, (t - 0.9)) * FAST
    # Jackson at Stockton, west crosswalk: kerb to kerb -4.38 .. 4.62 at s = 34.6
    place = street("chinatown")
    u = ease(t, -1, 9)
    c = canvas(half, H)
    left = aim(place.world(20.5 + 2 * u, -7.0 + 2 * u, 10.5 + 2.5 * u), place.world(36.0, 0.4, 0), 47)
    c.draw(left, place.layers(left, 12, 120, None))
    img = c.resolve("day", fog=900, exposure=3.3)
    a, b = place.world(34.6, -4.38, 0.06), place.world(34.6, 4.62, 0.06)
    out[:, :half] = cross_panel(c, left, img, a, b, 9.0, clock, t, half)
    # Broadway at Pierce, Pacific Heights: 14.0 m in the drone scan
    d = drone("cross")
    c.draw(left, [])
    a, b = drone_ends()
    centre = (a + b) / 2
    along = (b - a) / np.linalg.norm(b - a)
    away = np.array([along[1], -along[0], 0.0])
    if away @ (np.array([31.0, -292.0, 0]) - centre * [1, 1, 0]) > 0:
        away = -away
    right = aim(centre + away * (15.5 - 2 * u) - along * (7 - 2 * u) + [0, 0, 14.5 + 2.5 * u], centre - away * 1.5, 47)
    c.draw(right, d.layers(), size=0.45, tol=0.12)
    img = c.resolve("night", fog=5000, exposure=2.8)
    covered = np.clip(c.wsum * 4, 0, 1)[..., None]
    img = img * covered + NIGHT * 1.6 * (1 - covered)
    out[:, half:] = cross_panel(c, right, img, a, b, 14.0, clock, t - 1.2, half)
    type_ = Type(out)
    type_.box((half - 3, 0, half + 3, H), (13, 17, 25), 1)
    tag(type_, "Chinatown", "Jackson St at Stockton St", note_size=NOTE)
    tag(type_, "Pacific Heights", "Broadway at Pierce St, from a drone", x=half + 60, note_size=NOTE)
    return type_.done()


@lru_cache(None)
def drone_ends():
    from scipy.spatial import cKDTree
    d = drone("cross")
    g = d.ground_xyz
    a, b = np.array([24.4 + 0.367, 34.45 - 319.556]), np.array([38.4 + 0.367, 35.45 - 319.556])
    tree = cKDTree(g[:, :2])
    z = [np.median(g[tree.query(p, k=20)[1], 2]) + 0.12 for p in (a, b)]
    return np.r_[a, z[0]], np.r_[b, z[1]]


def cross_panel(c, camera, image, a, b, metres, clock, t, width):
    p = Paint(c, camera)
    grow = ease(t, 0.2, 1.1)
    across = np.cross(b - a, [0, 0, 1.0])
    across = across / np.linalg.norm(across) * 0.11
    tip = a + (b - a) * grow
    steps = np.linspace(0, 1, 13)
    line = np.stack([a + (tip - a) * x for x in steps])
    p.quads(np.stack([line[:-1] - across, line[1:] - across, line[1:] + across, line[:-1] + across], axis=1), AMBER, 1.0, 3.0)
    image = p.apply(image)
    type_ = Type(finish(vignette(image), (width, H)))
    walked = min(clock * WALK_MPS, metres)
    spot = a + (b - a) * walked / metres
    feet, head = camera.project(spot, width, H), camera.project(spot + [0, 0, 1.65], width, H)
    size = max((feet[1] - head[1]) * 0.16, 7)
    type_.line([feet[:2], head[:2] + [0, size]], INK, ease(t, 0.5, 0.9), size * 1.3)
    type_.dot(head[:2], size, INK, ease(t, 0.5, 0.9))
    type_.dot(feet[:2], size * 0.9, AMBER, ease(t, 0.5, 0.9))
    mid = camera.project((a + b) / 2, width, H)
    type_.text((width / 2, H - 330), f"{metres * grow:.0f} m", 120, AMBER, ease(t, 0.1, 0.5), "ma")
    seconds = min(clock, metres / WALK_MPS)
    type_.text((width / 2, H - 196), f"{seconds:4.1f} s at 0.9 m/s, shown 2x", NOTE, INK, ease(t, 0.5, 0.9), "ma", mono=True)
    return type_.done()


# ------------------------------------------------------------------ the sidewalk, from above the kerb

WALK_SPAN = (56.0, 120.0)   # the stretch fv_walk_scene.py scanned again at 2 cm
WALK_AT = (68.9, 81.6)      # stripes: the checked clear width (fv_walk_floor.py)
PINCH = 73.0                # a green street cabinet by the kerb faces a shop's goods: 1.10 m
SPLAT = ("xyz", "normal", "planar", "radius", "rgb")
SHADE = np.array([0.028, 0.029, 0.033], np.float32)   # where the scanner saw nothing
WALK_TIME = np.arange(-1, 15, 0.05)


@lru_cache(None)
def walk_points():
    load = lambda n: np.load(SCENE / f"walk_{n}.npy", mmap_mode="r")
    points = {n: load(n) for n in ("xyz", "normal", "planar", "rgb", "s", "d", "above")}
    radius = np.array(load("radius"))
    points["radius"] = np.where(points["above"] > 0.1, np.minimum(radius, 0.03), radius)
    g = pd.read_csv(SCENE / "walk_clear.csv")
    edge = lambda name: np.interp(points["s"], g["s"], g[name])
    over = (points["d"] > edge("kerb") - 0.1) & (points["d"] < edge("wall") + 0.1) & (points["s"] < 84) & (points["above"] > 2.05)   # awnings and signs overhead
    passer = (points["d"] > edge("from") + 0.05) & (points["d"] < edge("to") - 0.05) & (points["s"] < 84) & (points["above"] > 0.09)   # last traces of walkers
    points["radius"][over | passer] = 0.0
    floor = np.load(SCENE / "walk_floor.npz")   # plain ground where the scanner saw none, behind the parked cars
    n = len(floor["xyz"])
    plain = (floor["xyz"], np.tile(np.array([0, 0, 1], np.float32), (n, 1)), np.ones(n, np.float32), np.full(n, 0.045, np.float32), floor["rgb"])
    return points, plain


@lru_cache(None)
def sidewalk():
    """Permanent clear width every half metre on the left sidewalk, people taken out (walk_permanent_people.py)."""
    g = pd.read_csv(SCENE / "walk_clear.csv")
    g = g[(g["s"] > WALK_AT[0]) & (g["s"] < WALK_AT[1])]
    return g["s"].to_numpy(), g["clear"].to_numpy(), g["from"].to_numpy(), g["to"].to_numpy()


def walk_beat(t):
    """Station the counter reads: open sidewalk on the first line, the pinch on the second."""
    turn = LINES[19][1] - LINES[18][1] + 0.3
    return float(np.interp(t, (0.0, turn - 1.1, turn - 0.2), (69.5, 71.5, PINCH)))


def walk_camera(place, t):
    """Above the kerb the whole way, closing in on the pinch."""
    along = lambda *points: float(np.interp(t, WALK_TIME, gaussian_filter1d(np.interp(WALK_TIME, *zip(*points)), 16, mode="nearest")))
    eye = place.world(along((-1, 63.6), (7.5, 68.4), (14, 69.4)), along((-1, 4.6), (14, 4.9)), along((-1, 4.1), (14, 3.4)))
    target = place.world(along((-1, 70.0), (7.5, 73.2), (14, 73.5)), along((-1, 5.5), (14, 5.6)), 0.3)
    camera = aim(eye, target, 56)
    camera.near = 1.4
    return camera


def shade(c, camera, place, image):
    """Unseen shop interiors and the ground hidden behind cars: plain dark instead of sky."""
    f = camera.focal(c.width)
    x, y = (np.arange(c.width) + 0.5 - c.width / 2) / f, (c.height / 2 - np.arange(c.height) - 0.5) / f
    ray = camera.axes[0] * x[None, :, None] + camera.axes[1] * y[:, None, None] + camera.axes[2]
    a, b = place.world(60.0, 9.6), place.world(110.0, 9.6)
    out = np.cross([0, 0, 1.0], (b - a) / np.linalg.norm(b - a))
    away = np.maximum(ray @ out, 1e-6)
    reach = ((a - camera.eye) @ out) / away
    top = camera.eye[2] + reach * ray[..., 2] - a[2]
    dark = np.clip((3.6 - top) * 2, 0, 1) * (away > 1e-3)
    down = np.clip(-ray[..., 2] * 25 - 0.5, 0, 1)
    hidden = np.maximum(dark, down)[..., None].astype(np.float32) * np.exp(-7 * c.wsum)[..., None]
    return image * (1 - hidden) + SHADE * hidden


def walk_label(type_, camera, spot, words, at, alpha):
    """A name with a thin line down to the thing it names."""
    x, y, _ = camera.project(spot[None], W, H)[0]
    type_.line([(x, y), (x + at[0], y + at[1])], INK, alpha, 3)
    type_.dot((x, y), 6, INK, alpha)
    type_.text((x + at[0], y + at[1] + (46 if at[1] > 0 else -8)), words, 38, INK, alpha, "ms")


def walk(t, now):
    place = street("chinatown")
    s, clear, near, far = sidewalk()
    camera = walk_camera(place, t)
    bar = int(np.abs(s - walk_beat(t)).argmin())
    p, plain = walk_points()
    at = place.path.local(camera.eye[None])[0][0]
    a, b = np.searchsorted(p["s"], [at - 1.0, WALK_SPAN[1]])
    solid = p["radius"][a:b] > 0
    c = canvas()
    c.draw(camera, [tuple(np.ascontiguousarray(p[n][a:b][solid]) for n in SPLAT), plain] + place.layers(camera, WALK_SPAN[1], at + 210), size=0.58)
    image = shade(c, camera, place, c.resolve("day", fog=900, exposure=3.9))
    paint = Paint(c, camera)
    turn = ease(now, LINES[19][1] - 0.3, LINES[19][1] + 0.5)
    for k in range(len(s)):
        tint = GREEN if clear[k] >= 1.8 - 1e-6 else AMBER
        paint.road(place, s[k] - 0.21, s[k] + 0.21, near[k], far[k], tint, 0.85 if k == bar else 0.42 - 0.2 * turn, up=0.07, step=0.5, slack=0.25)
    type_ = Type(finish(vignette(paint.apply(image))))
    tag(type_, "Jackson Street sidewalk", "kerb to shopfront, people taken out", note_size=NOTE)
    width = clear[bar]
    type_.text((W - 84, 66), f"{width:.1f} m", 128, GREEN if width >= 1.8 - 1e-6 else AMBER, 1, "ra")
    type_.text((W - 84, 214), "clear width" if width >= 1.8 - 1e-6 else "clear; city guide: 1.8 m clear path", 38, INK, 1, "ra")
    type_.text((84, 204), "3 m wide; the city guide asks for 3.7 m", 44, INK, ease(now, word(18, "The city's guide"), word(18, "The city's guide") + 0.5) * (1 - turn))
    type_.text((84, 266), "orange: under 1.8 m clear, about 4 % of Jackson", 38, AMBER, ease(t, 0.4, 0.9) * (1 - turn))
    type_.text((84, 204), "narrowest spot I found", 44, AMBER, turn)
    box = [[camera.project(place.world(PINCH + x, y, z)[None], W, H)[0][:2] for x, y in ((-0.25, 4.6), (-0.25, 4.95), (0.25, 4.95), (0.25, 4.6), (-0.25, 4.6))] for z in (0.12, 1.45)]
    for ring in box + [[a, b] for a, b in zip(*box)]:   # the cabinet's foot is hidden behind a parked car
        type_.line(ring, AMBER, turn, 4)
    walk_label(type_, camera, place.world(PINCH, 4.6, 0.7), "street cabinet", (230, 30), turn)
    walk_label(type_, camera, place.world(PINCH + 0.3, 6.4, 1.3), "shop goods", (-330, 200), turn)
    return type_.done()


# ------------------------------------------------------------------ kerb ramps

RAMP_PADS = ((36.0, -6.7), (34.3, -5.4))   # this corner in the study: 2 ramps, 2 warning pads (rideability/chinatown/corners.csv)


def ramps(t, now):
    place = street("chinatown")
    u = ease(t, -2, 13)
    camera = aim(place.world(41.6 - 0.5 * u, -1.9 - 0.7 * u, 3.5), place.world(36.4, -5.5, 0.0), 54)
    backdrop = shoot(place, camera, 0, 90, None).astype(np.float32)
    grid = ease(now, LINES[21][1] - 0.65, LINES[21][1] - 0.2)
    dim = 0.5 * grid
    type_ = Type((backdrop * (1 - dim) + np.array([13, 17, 25], np.float32) * dim).astype(np.uint8))
    first = ease(t, 0.1, 0.5) * (1 - ease(now, LINES[21][1] - 1.05, LINES[21][1] - 0.7))
    tag(type_, "Kerb ramps on Jackson Street", "Ouster Rev8 scan", first, note_size=33)
    pointed = ease(t, 0.5, 0.9) * first
    pads = [camera.project(place.world(*pad, 0.05), W, H)[:2] for pad in RAMP_PADS]
    x, y = np.mean([p[0] for p in pads]), max(p[1] for p in pads) + 170
    for pad in pads:
        type_.line([(x + 0.5 * (pad[0] - x), y + 4), pad], INK, pointed, 6)
        type_.dot(pad, 13, INK, pointed)
    type_.box((x - 290, y, x + 290, y + 144), (13, 17, 25), 0.85 * pointed, radius=16)
    type_.text((x, y + 8), "two kerb ramps", 58, INK, pointed, "ma")
    type_.text((x, y + 82), "orange = their warning pads", 40, INK, pointed, "ma", weight=600)
    tag(type_, "Corners with a kerb ramp", "city inventory (DataSF), whole city", grid, note_size=33)
    type_.box((W - 536, 78, W - 84, 206), (13, 17, 25), 0.75 * grid, radius=16)
    for row, (has, words) in enumerate(((True, "filled = has a ramp"), (False, "empty = no ramp"))):
        type_.dot((W - 494, 114 + 56 * row), 17, INK if has else (26, 32, 43), grid, INK, 4)
        type_.text((W - 456, 112 + 56 * row), words, 40, INK, grid, "lm", weight=600)
    t_half, t_wide = word(21, "half the corners"), word(21, "On wider")
    for column, (words, share, label, start, colour, x0) in enumerate((("streets under 10 m", 0.50, "50 %", LINES[21][1] - 0.25, AMBER, 84), ("wider streets", 0.775, "72 to 83 %", LINES[21][1] + 0.1, GREEN, 996))):
        type_.box((x0, 236, x0 + 840, 962), (13, 17, 25), 0.62 * ease(now, start - 0.4, start), radius=22)
        type_.text((x0 + 44, 252), words, 52, INK, ease(now, start - 0.4, start))
        for k in range(20):
            row, col = divmod(k, 5)
            cx, cy = x0 + 104 + col * 158, 388 + row * 122
            born = start + 0.055 * k
            a = ease(now, born, born + 0.35)
            corner(type_, cx, cy, 55 * (0.6 + 0.4 * a), a, k < share * 20 - 1e-6 and now > (t_wide if column else t_half) + 0.05 * k, colour)
        type_.text((x0 + 796, 832), label, 100, colour, ease(now, (t_wide if column else t_half) + 0.5, (t_wide if column else t_half) + 1.0), "ra")
    return type_.done()


def corner(type_, x, y, r, alpha, has, colour):
    """A street corner from above: the sidewalk's rounded corner, with or without a ramp cut into it."""
    if alpha <= 0.01:
        return
    type_.box((x - r, y - r, x + r, y + r), (92, 104, 124), alpha, radius=12)
    type_.draw.pieslice([x - r, y - r, x + 3 * r, y + 3 * r], 180, 270, fill=(38, 45, 58, int(255 * alpha)))
    if has:
        type_.dot((x + r * 0.08, y + r * 0.08), r * 0.5, colour, alpha)
    else:
        type_.dot((x + r * 0.08, y + r * 0.08), r * 0.44, (26, 32, 43), alpha, (206, 214, 226), 4)


# ------------------------------------------------------------------ High Injury Network, and the pull back

def aerial(at, back, up, side=0.0, fov=52.0, look=28.0):
    place = street("chinatown")
    return aim(place.world(at - back, side, up), place.world(at + look, 0, 0), fov)


def injury(t, now):
    place = street("chinatown")
    length = LINES[22][2] - LINES[22][1] + 0.6
    u = ease(t, -1.2, length + 1.2)
    camera = aerial(74 + 40 * u, 14, 8.5 + 4.5 * u, side=1.6 - 1.6 * u, look=30, fov=60)
    grow = ease(t, 0.3, length * 0.72)

    def paint(p):
        reach = 62 + 246 * grow
        p.road(place, 40, reach, -0.7, 0.7, RED, 0.95, step=1.5, slack=0.6)
        p.road(place, 40, reach, -4.3, 4.3, RED, 0.3, step=1.5, slack=0.4)
    type_ = Type(shoot(place, camera, -5, 330, None, paint=paint))
    tag(type_, "High Injury Network", "the city's 2024 list of its most dangerous streets", note_size=NOTE)
    type_.text((W - 84, 78), "Jackson: all of it", 56, INK, ease(t, 0.5, 1.0), "ra")
    type_.text((W - 84, 152), "Gough: 77 %", 48, INK, ease(t, 0.8, 1.3), "ra")
    type_.text((W - 84, 214), "Embarcadero: none", 48, INK, ease(t, 1.1, 1.6), "ra")
    return type_.done()


DRIVEN = [("brake_lights", "Gough St", 62.0, 0.0), ("embarcadero", "The Embarcadero", 54.0, -4.0), ("chinatown", "Jackson St", 226.0, 0.0)]


def closing(t, now):
    """The three drives side by side, each with the path the recording car took."""
    out = np.zeros((H, W, 3), np.uint8)
    width = W // 3
    length = LINES[28][2] - LINES[27][1] + 0.6
    u = ease(t, -1.5, length + 1.5)
    head = 14 + 70 * ease(t, -0.6, length * 0.8)
    for k, (drive, name, at, side) in enumerate(DRIVEN):
        place = street(drive)
        s = at - 14 + 8 * u
        camera = aim(place.world(s, side, 9 + 4 * u), place.world(s + 34, 0.4 * side, 0), 34)
        type_ = Type(shoot(place, camera, s - 2, s + 260, None, width=width, paint=lambda p: p.road(place, max(s - 4, 0), at + head, -0.35, 0.35, CYAN, 0.95, step=1.0, slack=1.5)))
        a = ease(t, 0.1, 0.6)
        type_.box((40, 868, 84 + type_.width(name, 50), 948), (13, 17, 25), 0.7 * a, radius=14)
        type_.text((62, 876), name, 50, INK, a)
        out[:, k * width:(k + 1) * width] = type_.done()
    out[:, width - 3:width + 3] = (13, 17, 25)
    out[:, 2 * width - 3:2 * width + 3] = (13, 17, 25)
    type_ = Type(out)
    a = ease(t, 0.1, 0.6)
    type_.text((84, 78), "Three drives, one driver", 60, INK, a)
    type_.text((86, 156), "blue line: the recording car's path", 33, INK, a, mono=True)
    type_.text((84, 214), "a pattern, not proof", 50, CYAN, ease(now, word(27, "It shows"), word(27, "It shows") + 0.5))
    type_.text((W - 84, 88), "part of the idea: Not Just Bikes", 33, INK, ease(now, LINES[28][1], LINES[28][1] + 0.5), "ra", mono=True)
    return type_.done()


# ------------------------------------------------------------------ three streets at once

TRIO = [("brake_lights", 1.2, "Gough St", "25 km/h", "faster", RED, "100 %", "84 %", GREEN, GREEN),
        ("embarcadero", 2.7, "The Embarcadero", "24 km/h", "faster", RED, "100 %", "86 %", GREEN, GREEN),
        ("chinatown", 131.6, "Jackson St", "13.5 km/h", "slower", GREEN, "17 %", "54 %", RED, RED)]


def trio(t, now):
    out = np.zeros((H, W, 3), np.uint8)
    width = W // 3
    t_room, t_speed, t_narrow, t_door, t_none = word(24, "room to pass"), word(24, "they give cars speed"), LINES[25][1], word(25, "leaves wheelchair"), LINES[26][1]
    for k, (drive, t0, name, median, pace, pace_colour, room, ramp, room_colour, ramp_colour) in enumerate(TRIO):
        place = street(drive)
        scan = t0 + t
        if drive == "embarcadero":   # a slow glide along the sunny stretch, not the recording car's speed; a car passing the scanner here is only half seen, so parked and fixed things only
            scan = None
            s = 50.0 + 0.7 * t
            camera = aim(place.world(s, -3.6, 2.2), place.world(s + 18, -2.6, 1.0), 44)
        else:
            s, camera = ride(place, scan, up=2.0, look=18, look_up=1.3, fov=44)
        image = shoot(place, camera, s - 2, s + 220, scan, width=width)
        wide = k < 2
        dim = 0.5 * (ease(now, t_room - 1.0, t_room - 0.4) * (1 - ease(now, t_narrow - 0.2, t_narrow + 0.3)) * (not wide) + ease(now, t_narrow - 0.2, t_narrow + 0.3) * (1 - ease(now, t_none - 0.2, t_none + 0.3)) * wide)
        type_ = Type((image * (1 - dim)).astype(np.uint8))
        type_.text((40, 58), name, 58, INK)
        rows = [("room to pass", room, room_colour, "", t_room - 0.1), ("median speed", median, pace_colour, pace, t_speed), ("corners with ramps", ramp, ramp_colour, "", t_door)]
        for j, (what, value, colour, note, start) in enumerate(rows):
            shown = ease(now, start, start + 0.45)
            a = shown * (1 - 0.8 * dim)
            y = 150 + j * 158
            type_.box((28, y - 4, 612, y + 144), (13, 17, 25), 0.72 * shown, radius=16)
            type_.text((48, y), value, 78, colour, a)
            type_.text((588, y + 72), note, 54, colour, a, "rs")
            type_.text((50, y + 90), what, 40, INK, a, weight=600)
        out[:, k * width:(k + 1) * width] = type_.done()
    out[:, width - 3:width + 3] = (13, 17, 25)
    out[:, 2 * width - 3:2 * width + 3] = (13, 17, 25)
    return out


# ------------------------------------------------------------------ end card, and type on the game shots

def end_card(t, now):
    place = street("chinatown")
    u = ease(t, -1.0, 6.0)
    camera = aerial(120 + 14 * u, 14, 9.5 + 3 * u, look=34, fov=60)
    image = shoot(place, camera, 95, 306, None)
    dim = 0.86 * ease(t, -0.2, 0.7)
    night = np.array([13, 17, 25], np.float32)
    type_ = Type((image * (1 - dim) + night * dim).astype(np.uint8))
    a = ease(t, 0.1, 0.7)
    type_.text((W / 2, 330), "Every street picks who it's for", 84, INK, a, "ma")
    type_.text((W / 2, 500), "damakubu.github.io/sf-lidar", 64, AMBER, ease(t, 0.35, 0.95), "ma")
    b = ease(t, 0.6, 1.2)
    type_.text((W / 2, 650), "Data: Ouster public sample data (CC BY-NC-SA) and DataSF (PDDL)", 32, INK, b, "ma", mono=True)
    return type_.done()


def game_type(name, image, t):
    """Titles over the game's own frames; t is seconds from the shot's cut."""
    type_ = Type(image)
    if name in ("play_fog", "play_bay", "play_night"):
        street_name = {"play_fog": "Gough Street · cars 25 to 29 km/h", "play_bay": "The Embarcadero · cars 24 to 42 km/h", "play_night": "Jackson Street · cars 13 to 22 km/h"}[name]
        type_.text((84, 78), "Door Zone Dash", 54, INK, 1)
        type_.text((86, 148), street_name, NOTE, INK, 1, mono=True)
    if name == "finale":
        type_.text((84, 78), "The finale: room to pass", 54, INK, 1)
        type_.text((86, 146), "the game's own count, every 0.5 m, the side you ride", NOTE, INK, ease(t, 0.0, 0.4), mono=True)
        for k, words in enumerate(("The Embarcadero", "Gough Street", "Jackson Street")):
            type_.text((100, 208 + 182 * k), words, 38, INK, ease(t, 0.1 + 0.4 * k, 0.5 + 0.4 * k))
        first = word(31, "room to pass") - LINES[31][1] + 0.3
        second = word(31, "only in the door") - LINES[31][1] + 0.3
        for x, start, share, words, colour in ((480, first, "70 %", "outside the door zone", GREEN), (1380, second, "30 %", "only in the door zone: all Jackson", AMBER)):
            a = ease(t, start, start + 0.5)
            type_.text((x, 742), share, 140, colour, a, "ma")
            type_.text((x, 902), words, NOTE, INK, a, "ma", mono=True)
    if name == "ride":
        type_.text((84, 78), "Play it", 84, INK, ease(t, 0.1, 0.5))
        type_.text((86, 186), "damakubu.github.io/sf-lidar", 40, AMBER, ease(t, 0.3, 0.7))
    return type_.done()


# ------------------------------------------------------------------ the cut

def cuts():
    """name, start, function; each shot runs until the next one starts."""
    start = lambda line: LINES[line][1] - 0.3
    return [
        ("hook", 0.0, hook),
        ("jackson", word(2, "built from"), jackson),
        ("gough", word(3, "Gough") - 0.75, gough),
        ("embarcadero", word(3, "and the Emb") - 0.2, embarcadero),
        ("jackson_sum", start(4), jackson_sum),
        ("gough_fit", start(5), gough_fit),
        ("embarcadero_fit", start(5) + 2.0, embarcadero_fit),
        ("jackson_above", start(6), jackson_above),
        ("gough_drive", start(9), gough_drive),
        ("embarcadero_drive", start(10) + 0.5, embarcadero_drive),
        ("jackson_drive", word(10, "On Jackson") - 1.25, jackson_drive),
        ("chart", start(11), chart),
        ("drone", start(13), drone_shot),
        ("friction", start(15), friction),
        ("queue", word(15, "queues") - 0.35, queue),
        ("crossing", start(16), crossing),
        ("walk", start(18), walk),
        ("ramps", start(20), ramps),
        ("injury", start(22), injury),
        ("trio", start(23), trio),
        ("closing", start(27), closing),
        ("play_fog", start(29), "game"),
        ("play_bay", start(29) + 2.4, "game"),
        ("play_night", start(29) + 4.75, "game"),
        ("finale", start(31), "game"),
        ("ride", start(32), "game"),
        ("end", LINES[32][2] + 0.2, end_card),
    ]


def spans():
    list_ = cuts()
    ends = [c[1] for c in list_[1:]] + [fv_script.TOTAL]
    return [(name, a, b, f) for (name, a, f), b in zip(list_, ends)]
