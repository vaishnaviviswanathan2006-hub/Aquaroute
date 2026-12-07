"""AquaRoute core logic: map grid, segmentation, drone-frame placement, risk and priority zones.

No Streamlit in this file, so it can be tested on its own.
Heavy libraries (rasterio) are imported only inside Project.load().
"""
import io
import json
import math
import os
import re
import time

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

# ----------------------------------------------------------------------------
# Settings you may need to change (see README, "Check the model")
# ----------------------------------------------------------------------------
CLASSES = ["other", "building", "road", "water", "vegetation"]  # same order as test_metrics.json
PALETTE = np.array(
    [[128, 128, 128], [220, 50, 50], [240, 220, 60], [50, 100, 255], [50, 170, 70]], np.uint8
)  # grey other, red building, yellow road, blue water, green vegetation
MODEL_W, MODEL_H = 512, 384          # model input is [1, 3, 384, 512]
NORMALIZE = True                      # ImageNet mean/std. Set False if your training used plain 0-1 pixels
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
SCALE = 2                             # picture size = grid size x SCALE
NO_DRAIN_M = 50.0                     # "no drain within 50 m"
MIN_ZONE_HA = 0.25
TOP_ZONES = 10

# Replay tiles: 3 columns x 2 rows over area.jpg. One tile covers 0.40 x 0.56 = 22% of the area,
# which reproduces the "23% drone coverage after 1 frame" of the earlier dashboard.
TILE_COLS = [0.0, 0.3, 0.6]
TILE_W = 0.4
TILE_ROWS = [0.0, 0.44]
TILE_H = 0.56


# ----------------------------------------------------------------------------
# Coordinates: WGS84 <-> UTM (northern hemisphere), accurate to well under 1 m
# ----------------------------------------------------------------------------
_A = 6378137.0
_F = 1 / 298.257223563
_E2 = _F * (2 - _F)
_EP2 = _E2 / (1 - _E2)
_K0 = 0.9996


def latlon_to_utm(lat, lon, zone):
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)
    phi, lam = math.radians(lat), math.radians(lon)
    n = _A / math.sqrt(1 - _E2 * math.sin(phi) ** 2)
    t = math.tan(phi) ** 2
    c = _EP2 * math.cos(phi) ** 2
    a = math.cos(phi) * (lam - lon0)
    m = _A * (
        (1 - _E2 / 4 - 3 * _E2**2 / 64 - 5 * _E2**3 / 256) * phi
        - (3 * _E2 / 8 + 3 * _E2**2 / 32 + 45 * _E2**3 / 1024) * math.sin(2 * phi)
        + (15 * _E2**2 / 256 + 45 * _E2**3 / 1024) * math.sin(4 * phi)
        - (35 * _E2**3 / 3072) * math.sin(6 * phi)
    )
    x = _K0 * n * (a + (1 - t + c) * a**3 / 6 + (5 - 18 * t + t**2 + 72 * c - 58 * _EP2) * a**5 / 120) + 500000
    y = _K0 * (
        m
        + n * math.tan(phi) * (a**2 / 2 + (5 - t + 9 * c + 4 * c**2) * a**4 / 24
                               + (61 - 58 * t + t**2 + 600 * c - 330 * _EP2) * a**6 / 720)
    )
    return x, y


def utm_to_latlon(x, y, zone):
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)
    e1 = (1 - math.sqrt(1 - _E2)) / (1 + math.sqrt(1 - _E2))
    x -= 500000
    mu = (y / _K0) / (_A * (1 - _E2 / 4 - 3 * _E2**2 / 64 - 5 * _E2**3 / 256))
    phi1 = (
        mu
        + (3 * e1 / 2 - 27 * e1**3 / 32) * math.sin(2 * mu)
        + (21 * e1**2 / 16 - 55 * e1**4 / 32) * math.sin(4 * mu)
        + (151 * e1**3 / 96) * math.sin(6 * mu)
        + (1097 * e1**4 / 512) * math.sin(8 * mu)
    )
    n1 = _A / math.sqrt(1 - _E2 * math.sin(phi1) ** 2)
    t1 = math.tan(phi1) ** 2
    c1 = _EP2 * math.cos(phi1) ** 2
    r1 = _A * (1 - _E2) / (1 - _E2 * math.sin(phi1) ** 2) ** 1.5
    d = x / (n1 * _K0)
    lat = phi1 - (n1 * math.tan(phi1) / r1) * (
        d**2 / 2
        - (5 + 3 * t1 + 10 * c1 - 4 * c1**2 - 9 * _EP2) * d**4 / 24
        + (61 + 90 * t1 + 298 * c1 + 45 * t1**2 - 252 * _EP2 - 3 * c1**2) * d**6 / 720
    )
    lon = lon0 + (
        d - (1 + 2 * t1 + c1) * d**3 / 6 + (5 - 2 * c1 + 28 * t1 - 3 * c1**2 + 8 * _EP2 + 24 * t1**2) * d**5 / 120
    ) / math.cos(phi1)
    return math.degrees(lat), math.degrees(lon)


# ----------------------------------------------------------------------------
# Project data (risk grid, drains, image, stats)
# ----------------------------------------------------------------------------
def _find(root, name):
    skip = {"venv", ".venv", ".git", "__pycache__", "node_modules"}
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in skip]
        if name in files:
            return os.path.join(d, name)
    return None


class Project:
    """Everything that does not change while the dashboard is running."""

    def __init__(self, risk, area_img, cell, x0, ytop, utm_zone, osm=None, deficit=None,
                 stats=None, metrics=None, dem_shape=None, paths=None):
        risk = np.nan_to_num(np.asarray(risk, np.float32))
        if risk.max() > 1.0001 or risk.min() < 0:
            risk = (risk - risk.min()) / max(float(risk.max() - risk.min()), 1e-9)
        self.risk_base = risk
        self.shape = risk.shape
        self.cell = float(cell)
        self.cell_ha = (self.cell ** 2) / 10000.0
        self.x0, self.ytop, self.utm_zone = float(x0), float(ytop), int(utm_zone)
        self.osm = osm if (osm is not None and osm["building"].shape == risk.shape) else None
        self.deficit = deficit if (deficit is not None and deficit.shape == risk.shape) else None
        self.stats = stats or {}
        self.metrics = metrics or {}
        self.dem_shape = dem_shape
        self.paths = paths or {}
        H, W = self.shape
        self.area_img = area_img.convert("RGB")
        self.base_small = np.array(self.area_img.resize((W * SCALE, H * SCALE), Image.BILINEAR))
        self.high_share_default = float(self.stats.get("high_risk_pct", 8.7))

    # -- loading from files ---------------------------------------------------
    @classmethod
    def load(cls, root="."):
        import rasterio  # imported here so the rest of core.py works without it

        names = dict(model="best.onnx", risk="flood_risk.tif", deficit="drain_deficit.tif",
                     dem="real_dem.tif", image="area.jpg", stats="stats.json",
                     metrics="test_metrics.json", osm="osm_layers.npz", sample="sample.jpg")
        paths = {k: _find(root, v) for k, v in names.items()}
        missing = [names[k] for k in ("model", "risk", "image") if not paths[k]]
        if missing:
            raise FileNotFoundError("Missing files: " + ", ".join(missing) + ". See README, step 2.")
        with rasterio.open(paths["risk"]) as ds:
            risk = ds.read(1)
            cell, x0, ytop = abs(ds.transform.a), ds.bounds.left, ds.bounds.top
            crs = str(ds.crs)
        m = re.search(r"326(\d\d)$", crs)
        zone = int(m.group(1)) if m else 44
        deficit = dem_shape = osm = stats = metrics = None
        if paths["deficit"]:
            with rasterio.open(paths["deficit"]) as ds:
                deficit = np.nan_to_num(ds.read(1)) > 0
        if paths["dem"]:
            with rasterio.open(paths["dem"]) as ds:
                dem_shape = ds.shape
        if paths["osm"]:
            z = np.load(paths["osm"])
            osm = {k: z[k] for k in z.files}
        if paths["stats"]:
            stats = json.load(open(paths["stats"]))
        if paths["metrics"]:
            metrics = json.load(open(paths["metrics"]))
        return cls(risk, Image.open(paths["image"]), cell, x0, ytop, zone, osm, deficit,
                   stats, metrics, dem_shape, paths)

    # -- geometry helpers -----------------------------------------------------
    def cell_to_latlon(self, r, c):
        return utm_to_latlon(self.x0 + (c + 0.5) * self.cell, self.ytop - (r + 0.5) * self.cell, self.utm_zone)

    def corner_to_latlon(self, r, c):
        return utm_to_latlon(self.x0 + c * self.cell, self.ytop - r * self.cell, self.utm_zone)

    def bounds_latlon(self):
        H, W = self.shape
        north, west = self.corner_to_latlon(0, 0)
        south, east = self.corner_to_latlon(H, W)
        return south, west, north, east

    def center_latlon(self):
        H, W = self.shape
        return self.cell_to_latlon(H / 2 - 0.5, W / 2 - 0.5)

    def size_km(self):
        H, W = self.shape
        return W * self.cell / 1000, H * self.cell / 1000

    # -- risk and drains ------------------------------------------------------
    def threshold(self, share_pct):
        return float(np.quantile(self.risk_base, 1 - share_pct / 100.0))

    def nodrain_mask(self):
        if self.osm is not None:
            return self.osm["drain_dist"] > NO_DRAIN_M
        if self.deficit is not None:
            return self.deficit
        return np.ones(self.shape, bool)

    def n_drains(self):
        if self.osm is not None and "n_drain" in self.osm:
            return int(np.asarray(self.osm["n_drain"]).item())
        return self.stats.get("drain_features_in_osm")


# ----------------------------------------------------------------------------
# Segmentation
# ----------------------------------------------------------------------------
def segment(sess, rgb):
    """rgb: HxWx3 uint8. Returns class ids (MODEL_H x MODEL_W) and the resized rgb."""
    small = cv2.resize(rgb, (MODEL_W, MODEL_H), interpolation=cv2.INTER_AREA)
    x = small.astype(np.float32) / 255.0
    if NORMALIZE:
        x = (x - MEAN) / STD
    x = x.transpose(2, 0, 1)[None].astype(np.float32)
    logits = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]
    return logits.argmax(0).astype(np.uint8), small


def overlay_mask(small_rgb, mask, alpha=0.55):
    return (small_rgb * (1 - alpha) + PALETTE[mask] * alpha).astype(np.uint8)


# ----------------------------------------------------------------------------
# Where does a frame sit on the map?
# ----------------------------------------------------------------------------
def replay_frames(proj):
    """Six stored tiles cut from area.jpg, each with its place on the grid."""
    img = np.array(proj.area_img)
    ih, iw = img.shape[:2]
    H, W = proj.shape
    out = []
    for ri, ry in enumerate(TILE_ROWS):
        for ci, cx in enumerate(TILE_COLS):
            x0, x1 = int(cx * iw), int((cx + TILE_W) * iw)
            y0, y1 = int(ry * ih), int((ry + TILE_H) * ih)
            out.append(dict(label=f"replay r{ri}c{ci}", rgb=img[y0:y1, x0:x1],
                            rect=(ry * H, (ry + TILE_H) * H, cx * W, (cx + TILE_W) * W)))
    return out


def footprint_rect(proj, lat, lon, alt_m, img_w, img_h, hfov_deg=70.0):
    """Grid rectangle covered by a straight-down photo (north up, no heading correction)."""
    x, y = latlon_to_utm(lat, lon, proj.utm_zone)
    w = 2 * alt_m * math.tan(math.radians(hfov_deg / 2))
    h = w * img_h / img_w
    r0 = (proj.ytop - (y + h / 2)) / proj.cell
    r1 = (proj.ytop - (y - h / 2)) / proj.cell
    c0 = ((x - w / 2) - proj.x0) / proj.cell
    c1 = ((x + w / 2) - proj.x0) / proj.cell
    return (r0, r1, c0, c1)


def read_photo_meta(data):
    """GPS (lat, lon) and relative altitude from a photo's metadata. Returns a dict or None."""
    try:
        gps = Image.open(io.BytesIO(data)).getexif().get_ifd(0x8825)
        if not gps or 2 not in gps or 4 not in gps:
            return None

        def dms(v, ref):
            d = float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
            return -d if ref in ("S", "W") else d

        alt = None
        m = re.search(rb'RelativeAltitude="([+-]?[\d.]+)"', data[:400000])
        if m:
            alt = float(m.group(1))
        return dict(lat=dms(gps[2], gps.get(1, "N")), lon=dms(gps[4], gps.get(3, "E")), alt=alt)
    except Exception:
        return None


# ----------------------------------------------------------------------------
# The live engine: collects segmented frames, recomputes risk and zones
# ----------------------------------------------------------------------------
class Engine:
    """One per visitor. Holds everything the drone has seen so far."""

    def __init__(self, proj):
        self.p = proj
        H, W = proj.shape
        self.sum = np.zeros((len(CLASSES), H, W), np.float32)
        self.n = np.zeros((H, W), np.float32)
        self.frames = []
        self.last_overlay = None
        self.last_label = None

    def add_frame(self, sess, rgb, rect, label):
        t0 = time.time()
        H, W = self.p.shape
        mask, small = segment(sess, rgb)
        r0, r1, c0, c1 = [int(round(v)) for v in rect]
        nr, nc = r1 - r0, c1 - c0
        if nr < 2 or nc < 2:
            raise ValueError("The frame covers less than 2 grid cells (check altitude and field of view).")
        cr0, cr1, cc0, cc1 = max(r0, 0), min(r1, H), max(c0, 0), min(c1, W)
        if cr0 >= cr1 or cc0 >= cc1:
            raise ValueError("This frame is outside the study area (check its latitude/longitude).")
        for k in range(len(CLASSES)):
            f = cv2.resize((mask == k).astype(np.float32), (nc, nr), interpolation=cv2.INTER_AREA)
            self.sum[k, cr0:cr1, cc0:cc1] += f[cr0 - r0:cr1 - r0, cc0 - c0:cc1 - c0]
        self.n[cr0:cr1, cc0:cc1] += 1
        self.frames.append(dict(label=label, rect=(r0, r1, c0, c1), seconds=time.time() - t0))
        self.last_overlay = overlay_mask(small, mask)
        self.last_label = label

    def seen(self):
        return self.n > 0

    def frac(self):
        out = np.zeros_like(self.sum)
        np.divide(self.sum, self.n, out=out, where=self.n > 0)
        return out

    def water_frac(self):
        wf = np.zeros(self.p.shape, np.float32)
        np.divide(self.sum[3], self.n, out=wf, where=self.n > 0)
        return wf

    def water_seen(self):
        return self.water_frac() >= 0.5

    def coverage(self):
        return float(self.seen().mean())

    def risk(self, use_observed_water=False, weight=0.25):
        base = self.p.risk_base
        if not use_observed_water or not self.n.any():
            return base
        return np.clip(base + weight * self.water_frac(), 0, 1)

    def land_cover_seen(self):
        seen = self.seen()
        if not seen.any():
            return None
        fr = self.frac()[:, seen]
        share = fr.sum(1) / seen.sum()
        ha = share * seen.sum() * self.p.cell_ha
        return pd.DataFrame({"Class": CLASSES, "Share of seen area (%)": (share * 100).round(1),
                             "Area (ha)": ha.round(1)})


# ----------------------------------------------------------------------------
# Priority zones
# ----------------------------------------------------------------------------
def compute_zones(proj, risk, thr, seen, min_ha=MIN_ZONE_HA, top_n=TOP_ZONES):
    """Group high-risk cells into zones and rank them.

    priority score = area x mean risk, scaled so the top zone is 100.
    (This formula reproduces every row of the earlier dashboard's table within rounding.)
    Returns (table, label_grid, centres) with zones numbered 1.. by rank.
    """
    hi = ndi.binary_closing(risk >= thr, iterations=2)
    lab, n = ndi.label(hi)
    found = []
    for i in range(1, n + 1):
        m = lab == i
        area = m.sum() * proj.cell_ha
        if area < min_ha:
            continue
        mean_r, peak_r = float(risk[m].mean()), float(risk[m].max())
        found.append((area * mean_r, i, m, area, mean_r, peak_r))
    found.sort(key=lambda t: -t[0])
    found = found[:top_n]
    zlab = np.zeros(proj.shape, np.int16)
    rows, centres = [], []
    top = found[0][0] if found else 1.0
    for rank, (score, _, m, area, mean_r, peak_r) in enumerate(found, start=1):
        zlab[m] = rank
        d = ndi.distance_transform_edt(m)
        r, c = np.unravel_index(d.argmax(), d.shape)
        centres.append((int(r), int(c)))
        lat, lon = proj.cell_to_latlon(r, c)
        o = proj.osm
        rows.append({
            "Zone": rank,
            "Priority score": int(round(100 * score / top)),
            "Area (ha)": round(area, 2),
            "Mean risk": round(mean_r, 2),
            "Peak risk": round(peak_r, 2),
            "Impervious (%)": round(float((o["building"] | o["road"])[m].mean() * 100)) if o else None,
            "Buildings (%)": round(float(o["building"][m].mean() * 100)) if o else None,
            "Nearest mapped drain (m)": round(float(o["drain_dist"][m].min())) if o else None,
            "Seen by drone (%)": round(float(seen[m].mean() * 100)),
            "Location": f"https://www.google.com/maps?q={lat:.5f},{lon:.5f}",
        })
    cols = ["Zone", "Priority score", "Area (ha)", "Mean risk", "Peak risk", "Impervious (%)",
            "Buildings (%)", "Nearest mapped drain (m)", "Seen by drone (%)", "Location"]
    return pd.DataFrame(rows, columns=cols), zlab, centres


def summary(proj, risk, thr, zdf, eng):
    H, W = proj.shape
    hi = risk >= thr
    high_ha = hi.sum() * proj.cell_ha
    study_ha = H * W * proj.cell_ha
    if proj.osm is not None:
        nodrain_ha = (hi & (proj.osm["drain_dist"] > NO_DRAIN_M)).sum() * proj.cell_ha
        imperv = float((proj.osm["building"] | proj.osm["road"]).mean() * 100)
        osm_note = "from OpenStreetMap"
    else:
        pct = proj.stats.get("deficit_pct_of_high_risk")
        nodrain_ha = high_ha * pct / 100 if pct is not None else None
        imperv = proj.stats.get("impervious_pct")
        osm_note = "saved result (run prepare_osm.py for live values)"
    return dict(
        study_ha=study_ha, high_ha=high_ha, high_pct=100 * high_ha / study_ha,
        nodrain_ha=nodrain_ha, nodrain_pct=(100 * nodrain_ha / high_ha) if (nodrain_ha is not None and high_ha) else None,
        n_zones=len(zdf), largest=float(zdf["Area (ha)"].max()) if len(zdf) else 0.0,
        imperv=imperv, coverage=100 * eng.coverage(), frames=len(eng.frames), osm_note=osm_note,
        top_zone=None if not len(zdf) else int(zdf.iloc[0]["Zone"]),
    )


def zones_geojson(proj, zdf, zlab):
    feats = []
    for _, row in zdf.iterrows():
        m = (zlab == int(row["Zone"])).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2)
        if len(cnt) < 3:
            continue
        ring = []
        for c, r in cnt:
            lat, lon = proj.cell_to_latlon(int(r), int(c))
            ring.append([round(lon, 6), round(lat, 6)])
        ring.append(ring[0])
        props = {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
                 for k, v in row.items() if k != "Location"}
        feats.append({"type": "Feature", "properties": props,
                      "geometry": {"type": "Polygon", "coordinates": [ring]}})
    return json.dumps({"type": "FeatureCollection", "features": feats})


def mapped_land_cover(proj):
    """Building / road / water / other shares from OpenStreetMap (None if no OSM layers)."""
    o = proj.osm
    if o is None:
        return None
    b, r, w = o["building"], o["road"], o["water"]
    other = ~(b | r | w)
    tot = b.size
    rows = []
    for name, m in [("Building", b), ("Road", r), ("Water", w), ("Other / open land", other)]:
        share = m.sum() / tot * 100
        rows.append({"Class": name, "Share (%)": round(float(share), 1),
                     "Area (ha)": round(float(m.sum() * proj.cell_ha), 1)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------
def overlay_rgba(proj, risk, zlab, eng, show_water=True):
    """Transparent colour layer at grid resolution (orange/red risk, purple no-drain zones, blue seen water)."""
    H, W = proj.shape
    rgba = np.zeros((H, W, 4), np.uint8)
    t = np.clip((risk - 0.5) / 0.5, 0, 1)[..., None]
    col = np.array([255, 165, 0]) * (1 - t) + np.array([220, 30, 30]) * t
    m = risk > 0.5
    rgba[m, :3] = col[m].astype(np.uint8)
    rgba[m, 3] = (t[..., 0][m] * 150).astype(np.uint8)
    purple = (zlab > 0) & proj.nodrain_mask()
    rgba[purple] = [170, 40, 170, 175]
    if show_water and eng.n.any():
        rgba[eng.water_seen()] = [40, 100, 255, 175]
    return rgba


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def render_map(proj, risk, zlab, centres, eng):
    """Flood risk map picture for the Overview tab."""
    H, W = proj.shape
    up = cv2.resize(overlay_rgba(proj, risk, zlab, eng), (W * SCALE, H * SCALE), interpolation=cv2.INTER_NEAREST)
    a = up[..., 3:4] / 255.0
    out = (proj.base_small * (1 - a) + up[..., :3] * a).astype(np.uint8)
    img = Image.fromarray(out)
    d = ImageDraw.Draw(img)
    for i, f in enumerate(eng.frames):
        r0, r1, c0, c1 = [v * SCALE for v in f["rect"]]
        latest = i == len(eng.frames) - 1
        d.rectangle([c0, r0, c1, r1], outline=(255, 215, 0) if latest else (255, 255, 255), width=3 if latest else 1)
    font = _font(15)
    for rank, (r, c) in enumerate(centres, start=1):
        x, y = c * SCALE + SCALE / 2, r * SCALE + SCALE / 2
        d.ellipse([x - 11, y - 11, x + 11, y + 11], fill=(20, 20, 20), outline=(255, 255, 255), width=2)
        d.text((x, y), str(rank), fill=(255, 255, 255), font=font, anchor="mm")
    return img


def risk_overlay_png(proj, risk, zlab, eng, up=4):
    """RGBA picture of the colour layer, for the web map."""
    H, W = proj.shape
    big = cv2.resize(overlay_rgba(proj, risk, zlab, eng), (W * up, H * up), interpolation=cv2.INTER_NEAREST)
    buf = io.BytesIO()
    Image.fromarray(big, "RGBA").save(buf, format="PNG")
    return buf.getvalue()
