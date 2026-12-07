"""Run ONCE, with internet (your PC or Colab), before deploying:

    pip install rasterio geopandas osmnx shapely scipy numpy
    python prepare_osm.py

It reads flood_risk.tif to get the map grid, downloads buildings, roads, water and drains from
OpenStreetMap, and saves them as osm_layers.npz next to this file. The dashboard then reads that
small file, so the deployed app needs no internet access to OpenStreetMap and no heavy GIS packages.
"""
import os

import geopandas as gpd
import numpy as np
import osmnx as ox
import rasterio
from rasterio import features
from rasterio.warp import transform_bounds
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))


def find(name):
    skip = {"venv", ".venv", ".git", "__pycache__"}
    for d, dirs, files in os.walk(HERE):
        dirs[:] = [x for x in dirs if x not in skip]
        if name in files:
            return os.path.join(d, name)
    raise SystemExit(f"Cannot find {name} in {HERE}")


with rasterio.open(find("flood_risk.tif")) as ds:
    shape, transform, crs, bounds = ds.shape, ds.transform, ds.crs, ds.bounds
    cell = abs(transform.a)
west, south, east, north = transform_bounds(crs, "EPSG:4326", *bounds)
print("Grid", shape, "cell", cell, "m; box (W,S,E,N):", round(west, 5), round(south, 5), round(east, 5), round(north, 5))


def fetch(tags, what):
    """Download OSM features inside the box; returns an empty frame if there are none."""
    try:
        try:
            g = ox.features_from_bbox(bbox=(west, south, east, north), tags=tags)  # osmnx 2.x
        except TypeError:
            g = ox.features_from_bbox(north, south, east, west, tags=tags)         # osmnx 1.x
    except Exception as e:  # includes "no matching features"
        print(f"  {what}: nothing found ({type(e).__name__})")
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    print(f"  {what}: {len(g)} features")
    return g.to_crs(crs) if len(g) else g


def raster(geoms):
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return np.zeros(shape, bool)
    return features.rasterize([(g, 1) for g in geoms], out_shape=shape, transform=transform,
                              fill=0, dtype="uint8").astype(bool)


print("Downloading from OpenStreetMap...")
bld = fetch({"building": True}, "buildings")
roads = fetch({"highway": True}, "roads")
water = fetch({"natural": "water"}, "water")
drains = fetch({"waterway": ["drain", "ditch"]}, "drains")

building = raster(bld.geometry) if len(bld) else np.zeros(shape, bool)
road = raster([g.buffer(4.0) for g in roads.geometry if g.geom_type in ("LineString", "MultiLineString")]) if len(roads) else np.zeros(shape, bool)
wat = raster(water.geometry) if len(water) else np.zeros(shape, bool)
drain_lines = [g.buffer(1.5) for g in drains.geometry] if len(drains) else []
drain_mask = raster(drain_lines)
drain_dist = (ndi.distance_transform_edt(~drain_mask) * cell).astype(np.float32) if drain_mask.any() \
    else np.full(shape, 9999.0, np.float32)

out = os.path.join(HERE, "data", "osm_layers.npz")
os.makedirs(os.path.dirname(out), exist_ok=True)
np.savez_compressed(out, building=building, road=road, water=wat, drain_dist=drain_dist, n_drain=np.array(len(drains)))
print(f"Saved {out}")
print(f"  buildings {building.mean() * 100:.1f}% | roads {road.mean() * 100:.1f}% | water {wat.mean() * 100:.1f}% "
      f"| impervious {(building | road).mean() * 100:.1f}% | drain features {len(drains)}")
print("Your earlier results were: impervious 34.8%, 1 drain feature. Similar numbers mean the layers are right.")
