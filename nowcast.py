#!/usr/bin/env python3
"""Radar nowcast for Taipei and New Taipei districts.

Reads the Central Weather Administration's composite radar image (one every 10 minutes), measures how
the rain field moved over the last 30 minutes, moves the newest field forward up to 3 hours at that
velocity, and reports for each district how much of a circle around it is covered by rain at each lead
time. Writes nowcast.json for index.html, which blends it with the model forecast (weights in BLEND).

    python3 nowcast.py --out site/nowcast.json [--prev-url URL] [--at YYYYMMDDHHMM] [--cache DIR]

--prev-url: the deployed nowcast.json; if it already holds the newest radar frame, nothing is written and
"changed=false" goes to $GITHUB_OUTPUT. --at: run as if that frame (Taiwan time) were the newest (testing).
"""
import argparse
import io
import json
import math
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image

TW = timezone(timedelta(hours=8))
FRAME_URL = "https://www.cwa.gov.tw/Data/radar/CV1_TW_1000_{}.png"
STEP = 600                    # seconds between radar frames
RAIN_DBZ = 18                 # about 0.4 mm/h (Marshall-Palmer); weaker echoes are mostly drizzle or clutter
KM_X, KM_Y = 0.605, 0.665     # km per pixel at 25N in the 1000 px Taiwan image (166.7 px per degree)
LEADS = list(range(0, 190, 10))  # minutes after the radar frame; the page picks the ones in its hours
GROW_KM = 1.5                 # circle radius grows this much per 10 minutes of lead
# Weight of the radar nowcast against the model probability in the page, per hour from now. Chosen on a hindcast of
# 2026-12-09 16:00 to 12-11 16:40 (210 frames, 24 districts, radar 20 min old): Brier skill hour 1 +0.44, hour 2 +0.14,
# against -0.72 / -0.80 for the model alone. Radar alone in hour 2 was +0.01: it cannot see showers that have not formed.
BLEND = {"h1": 0.85, "h2": 0.7}

# Colour bar of the CWA image, read from its legend: (dBZ, R, G, B)
PALETTE = [(65,150,0,255), (64,171,0,255), (63,192,0,255), (62,213,0,255), (61,234,0,255), (60,255,0,255), (59,234,0,204), (58,213,0,153), (57,192,0,102), (56,171,0,51), (55,150,0,0), (54,160,0,0), (53,170,0,0), (52,180,0,0), (51,190,0,0), (50,200,0,0), (49,211,0,0), (48,222,0,0), (47,233,0,0), (46,244,0,0), (45,255,0,0), (44,255,24,0), (43,255,48,0), (42,255,72,0), (41,255,96,0), (40,255,120,0), (39,255,136,0), (38,255,152,0), (37,255,168,0), (36,255,184,0), (35,255,200,0), (34,255,211,0), (33,255,222,0), (32,255,233,0), (31,255,244,0), (30,255,255,0), (29,204,234,0), (28,153,213,0), (27,102,192,0), (26,51,171,0), (25,0,150,0), (24,0,160,0), (23,0,170,0), (22,0,180,0), (21,0,190,0), (20,0,200,0), (19,0,211,0), (18,0,222,0), (17,0,233,0), (16,0,244,0), (15,0,255,0), (14,0,0,255), (13,0,18,255), (12,0,36,255), (11,0,54,255), (10,0,72,255), (9,0,91,255), (8,0,109,255), (7,0,127,255), (6,0,145,255), (5,0,163,255), (4,0,182,255), (3,0,200,255), (2,0,218,255), (1,0,236,255), (0,0,255,255)]
_KEYS = np.array([(r << 16) | (g << 8) | b for _, r, g, b in PALETTE])
_ORDER = np.argsort(_KEYS)
_SKEYS = _KEYS[_ORDER]
_SDBZ = np.array([d for d, *_ in PALETTE], dtype=np.float32)[_ORDER]

# Image overlays that are not radar data: timestamp, station list, title, legend, logo (x0, y0, x1, y1)
OVERLAYS = [(0, 0, 340, 58), (0, 0, 135, 210), (760, 0, 1000, 78), (935, 665, 1000, 1000), (20, 880, 150, 995)]

# Same ids and coordinates as index.html
AREAS = {
    "daan": (25.026, 121.543), "xinyi": (25.033, 121.565), "songshan": (25.050, 121.577), "zhongshan": (25.064, 121.533),
    "zhongzheng": (25.032, 121.518), "datong": (25.063, 121.513), "wanhua": (25.028, 121.498), "wenshan": (24.989, 121.570),
    "nangang": (25.055, 121.607), "neihu": (25.083, 121.589), "shilin": (25.093, 121.520), "beitou": (25.132, 121.499),
    "banqiao": (25.012, 121.463), "sanchong": (25.062, 121.487), "zhonghe": (24.999, 121.499), "yonghe": (25.008, 121.515),
    "xinzhuang": (25.036, 121.450), "xindian": (24.968, 121.542), "shulin": (24.991, 121.421), "tamsui": (25.170, 121.441),
    "xizhi": (25.063, 121.661), "tucheng": (24.972, 121.444), "luzhou": (25.085, 121.473), "linkou": (25.078, 121.392),
}
COMPASS = ["北", "東北", "東", "東南", "南", "西南", "西", "西北"]


def to_px(lat, lon):
    return 667 + (lon - 122) * 166.7, 250 - (lat - 25) * 166.7


def stamp(ts):
    return datetime.fromtimestamp(ts, TW).strftime("%Y%m%d%H%M")


def get(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (taipei-rain nowcast)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def frame_bytes(ts, cache):
    path = os.path.join(cache, stamp(ts) + ".png") if cache else None
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    try:
        data = get(FRAME_URL.format(stamp(ts)))
    except (urllib.error.URLError, OSError):
        return None
    if not data.startswith(b"\x89PNG"):
        return None
    if path:
        with open(path, "wb") as f:
            f.write(data)
    return data


def dbz_field(data):
    """dBZ per pixel; 0 where there is no echo, NaN where a map line or label hides the data."""
    rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.int32)
    key = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    i = np.clip(np.searchsorted(_SKEYS, key), 0, len(_SKEYS) - 1)
    hit = _SKEYS[i] == key
    light = rgb.min(-1) > 200                     # sea, land and out-of-range background
    out = np.where(hit, _SDBZ[i], np.where(light, 0.0, np.nan)).astype(np.float32)
    for x0, y0, x1, y1 in OVERLAYS:
        out[y0:y1, x0:x1] = np.nan
    return out


def fill_lines(f, rounds=2):
    """Fill NaN pixels (thin map lines) from their neighbours so lines do not pin the motion to zero."""
    g = f.copy()
    for _ in range(rounds):
        nan = np.isnan(g)
        if not nan.any():
            break
        p = np.pad(g, 1, constant_values=np.nan)
        stack = np.stack([p[dy:dy + g.shape[0], dx:dx + g.shape[1]] for dy in range(3) for dx in range(3)])
        with np.errstate(all="ignore"):
            nb = np.nanmax(np.where(np.isnan(stack), -np.inf, stack), axis=0)
        g[nan] = np.where(np.isfinite(nb[nan]), nb[nan], np.nan)
    return np.nan_to_num(g, nan=0.0)


def intensity(f):
    """Rain intensity 0..1 on a half-resolution grid, for motion matching."""
    v = np.clip((fill_lines(f) - 15.0) / 30.0, 0, 1)
    return v[:v.shape[0] // 2 * 2, :v.shape[1] // 2 * 2].reshape(v.shape[0] // 2, 2, v.shape[1] // 2, 2).mean((1, 3))


def best_shift(old, new, search):
    """Shift (dx, dy) in half-res pixels that best moves old onto new inside a box around Taipei."""
    cx, cy, half = 295, 123, 80
    y0, y1, x0, x1 = cy - half, cy + half, cx - half, cx + half
    a = old[y0:y1, x0:x1]
    if (a > 0).mean() < 0.005 or (new[y0:y1, x0:x1] > 0).mean() < 0.005:
        return None
    best, arg = None, None
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            b = new[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            s = float(np.mean((a - b) ** 2))
            if best is None or s < best:
                best, arg = s, (dx, dy)
    return arg


def motion(fields):
    """Velocity in full-res pixels per 10 minutes from up to four frames (newest first), or None."""
    I = [intensity(f) if f is not None else None for f in fields]
    vecs = []
    for i, j, steps in [(1, 0, 1), (2, 0, 2), (3, 1, 2), (3, 0, 3)]:
        if j < len(I) and i < len(I) and I[i] is not None and I[j] is not None:
            s = best_shift(I[i], I[j], min(32, 11 * steps))
            if s:
                vecs.append((2 * s[0] / steps, 2 * s[1] / steps))
    if not vecs:
        return None
    return float(np.median([v[0] for v in vecs])), float(np.median([v[1] for v in vecs]))


def disk(f, cx, cy, r_km):
    rx, ry = r_km / KM_X, r_km / KM_Y
    x0, x1 = max(0, int(cx - rx)), min(f.shape[1], int(cx + rx) + 2)
    y0, y1 = max(0, int(cy - ry)), min(f.shape[0], int(cy + ry) + 2)
    if x0 >= x1 or y0 >= y1:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m = ((xx - cx) * KM_X) ** 2 + ((yy - cy) * KM_Y) ** 2 <= r_km ** 2
    v = f[y0:y1, x0:x1][m]
    v = v[~np.isnan(v)]
    return v if v.size >= 5 else None


def compass(dx_km, dy_km):
    ang = math.degrees(math.atan2(dx_km, -dy_km)) % 360       # bearing, clockwise from north
    return COMPASS[int((ang + 22.5) // 45) % 8]


def area_nowcast(f, vel, lat, lon, rain_yx, grow=None, thr=RAIN_DBZ):
    """Rain coverage of a circle around the area at each lead time, taken from the upstream position.

    The circle grows with lead time because the motion and the life of each shower get less certain.
    The page turns these into the next hour and the hour after, counted from the moment it is viewed."""
    grow = GROW_KM if grow is None else grow
    px, py = to_px(lat, lon)
    vx, vy = vel or (0.0, 0.0)
    cov, dbz = [], []
    for L in LEADS:
        v = disk(f, px - vx * L / 10, py - vy * L / 10, 3 + grow * L / 10)
        cov.append(round(float((v >= thr).mean()), 2) if v is not None else None)
        dbz.append(int(np.percentile(v, 95)) if v is not None else None)
    # nearest rain now, within 60 km
    near = None
    if len(rain_yx):
        dx, dy = (rain_yx[:, 1] - px) * KM_X, (rain_yx[:, 0] - py) * KM_Y
        d = np.hypot(dx, dy)
        k = int(np.argmin(d))
        if d[k] <= 60:
            near = {"km": round(float(d[k])), "dir": compass(float(dx[k]), float(dy[k]))}
    return {"cov": cov, "dbz": dbz, "near": near}


def window_p(cov, age, a, b):
    """Highest coverage between a and b minutes from now when the radar frame is `age` minutes old.
    Same rule as index.html: grid leads inside the window plus the interpolated values at both ends."""
    def at(m):
        i = m / 10
        j = int(i)
        if j + 1 >= len(cov):
            return cov[-1] if j < len(cov) else None
        c0, c1 = cov[j], cov[j + 1]
        if c0 is None or c1 is None:
            return c0 if c1 is None else c1
        return c0 + (c1 - c0) * (i - j)
    lo, hi = age + a, age + b
    vals = [at(lo), at(hi)] + [c for L, c in zip(LEADS, cov) if lo <= L <= hi]
    vals = [v for v in vals if v is not None]
    return max(vals) if vals else None


def latest_frame(now, cache):
    t = int((now - 360) // STEP * STEP)
    for _ in range(8):
        data = frame_bytes(t, cache)
        if data:
            return t, data
        t -= STEP
    return None, None


def run(now, cache):
    t0, data0 = latest_frame(now, cache)
    if t0 is None:
        return None
    fields = [dbz_field(data0)]
    for k in (1, 2, 3):
        d = frame_bytes(t0 - k * STEP, cache)
        fields.append(dbz_field(d) if d else None)
    vel = motion(fields)
    f = fields[0]
    rain_yx = np.argwhere(np.nan_to_num(f) >= RAIN_DBZ)
    out = {
        "radar_ms": t0 * 1000,
        "radar_time": datetime.fromtimestamp(t0, TW).isoformat(timespec="minutes"),
        "generated_ms": int(time.time() * 1000),
        "frames": [stamp(t0 - k * STEP) for k in range(4) if fields[k] is not None],
        "leads": LEADS,
        "rain_dbz": RAIN_DBZ,
        "blend": BLEND,
        "motion": None,
        "areas": {k: area_nowcast(f, vel, lat, lon, rain_yx) for k, (lat, lon) in AREAS.items()},
    }
    if vel:
        dx_km, dy_km = vel[0] * KM_X, vel[1] * KM_Y
        kmh = math.hypot(dx_km, dy_km) * 6
        out["motion"] = {"kmh": round(kmh), "toward": compass(dx_km, dy_km) if kmh >= 3 else None,
                         "from": compass(-dx_km, -dy_km) if kmh >= 3 else None, "px10": [round(vel[0], 1), round(vel[1], 1)]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prev-url")
    ap.add_argument("--at", help="YYYYMMDDHHMM, Taiwan time: treat this frame as the newest")
    ap.add_argument("--cache")
    a = ap.parse_args()
    now = time.time()
    if a.at:
        now = datetime.strptime(a.at, "%Y%m%d%H%M").replace(tzinfo=TW).timestamp() + 360
    changed = "false"
    if a.prev_url and not a.at:
        t0, _ = latest_frame(now, a.cache)
        try:
            prev = json.loads(get(a.prev_url, timeout=20))
        except Exception:
            prev = {}
        if t0 is not None and prev.get("radar_ms") == t0 * 1000:
            print("nowcast already has frame", stamp(t0))
            t0 = None
        if t0 is None:
            return set_output(changed)
    res = run(now, a.cache)
    if res is None:
        print("no radar frame found")
        return set_output(changed)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, separators=(",", ":"))
    print("radar", res["radar_time"], "motion", res["motion"], "daan cov", res["areas"]["daan"]["cov"])
    set_output("true")


def set_output(changed):
    gh = os.environ.get("GITHUB_OUTPUT")
    if gh:
        with open(gh, "a") as f:
            f.write(f"changed={changed}\n")


if __name__ == "__main__":
    main()
