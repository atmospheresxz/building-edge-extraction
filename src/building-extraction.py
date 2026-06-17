import os
import webbrowser
import numpy as np
from pathlib import Path

import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.features import shapes

import geopandas as gpd
from shapely.geometry import shape , box
from shapely.ops import unary_union

from pyproj import CRS , Transformer

import cv2
import matplotlib.pyplot as plt

import folium

from pystac_client import Client
import planetary_computer as pc

import osmnx as ox

"""
Setup output folder for images to document workflow
"""
output_dir = Path("example_pngs")
output_dir.mkdir(parents=True, exist_ok=True)

"""
Define AOI + create AOI Polygon
""" 
# AOI - Gilbert, Arizona

west, south, east, north = -111.7890, 33.3470, -111.7740, 33.3570

aoi_geom = box(west, south, east, north)

aoi_gdf = gpd.GeoDataFrame({"name":["AOI"]}, geometry=[aoi_geom], crs="EPSG:4326")

"""
Download and load imagery (NAIP STAC)
"""
#Connect to STAC endpoint and Search imagery

stac_url= "https://planetarycomputer.microsoft.com/api/stac/v1"
catalog = Client.open(stac_url)

#search for the NAIP collection over the AOI
search = catalog.search(
    collections=["naip"],
    intersects=aoi_gdf.geometry.iloc[0].__geo_interface__,
    limit=10
)

items = list(search.items())

# Select most recent NAIP item
items_sorted = sorted(items, key=lambda it:it.datetime, reverse=True)
naip_item = items_sorted[0]
naip_item.id , naip_item.datetime

"""
Read imagery (clip to AOI) into NumPy Array
"""
#Planetry Computer requires signing the asset URL for access
signed_item = pc.sign(naip_item)

asset_href=signed_item.assets["image"].href

print(f"The NAIP asset href is:\n{asset_href}")

"""
Open raster and read a window clipped to AOI boundary
"""
with rasterio.open(asset_href) as src:
  #convert AOI bounding box to CRS bounds

  aoi_in_raster_crs = aoi_gdf.to_crs(src.crs)
  minx, miny, maxx, maxy = aoi_in_raster_crs.total_bounds

  #To build a rasterio window from bounds

  window = rasterio.windows.from_bounds(minx, miny, maxx, maxy, src.transform)

  #Read RGB Bands (NAIP often inculdes 4 bands : R , G , B , NIR; We will take the first 3 bands)
  rgb = src.read([1,2,3], window=window)

  #save the clipped transform ( so the pixels know where they are on Earth )
  transform = src.window_transform(window)
  raster_crs = src.crs


# Convert band-first (3, H, W) to image format (H, W, 3)
# RESULT: OpenCV expects H, W, C
img_rgb = np.transpose(rgb,(1,2,0))

print(f" The image shape is: {img_rgb.shape},\n The image CRS is: {raster_crs}")

""" Quick visualisation to check it is working. """

plt.figure(figsize=(7,7))
plt.imshow(img_rgb)
plt.title("NAIP RGB (Clipped to AOI)")
plt.axis("off")
plt.savefig(output_dir / "01_NAIP", dpi=300, bbox_inches="tight")
plt.close()


"""
Pre-processing (grayscale + denoise + Contrast Limited Adaptive Histogram Equalization (CLAHE) + gamma)
"""
#Convert RGB to grayscale for edge detection as one channel image simplifies edge finding

gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

#Denoise with Gaussian blur (fast) to reduce speckle noise it will give cleaner edges with fewer false detections
gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

# CLAHE (Contrast Limited Adaptive Histogram Equalization) increases local contrast (helps roof boundaries)
# RESULT: Roof edges become more distinct even under uneven lighting

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
gray_contrast = clahe.apply(gray_blur)

# Optional gamma correction to brighten shadows a bit
# RESULT: Shadowed roofs are less likely to disappear
gamma = 1.2
table = np.array([(i / 255.0) ** (1.0 / gamma) * 255 for i in range(256)]).astype("uint8")
gray_gamma = cv2.LUT(gray_contrast, table)

# Show preprocessing stages

plt.figure(figsize=(14,4))
plt.subplot(1,3,1); plt.imshow(gray, cmap="gray"); plt.title("Grayscale"); plt.axis("off")
plt.subplot(1,3,2); plt.imshow(gray_contrast, cmap="gray"); plt.title("Blur + CLAHE"); plt.axis("off")
plt.subplot(1,3,3); plt.imshow(gray_gamma, cmap="gray"); plt.title("Gamma adjusted"); plt.axis("off")
plt.savefig(output_dir / "02_preprocessing", dpi=300, bbox_inches="tight")
plt.close()


"""
Run Canny edge detection and edge extraction 
"""
# Run Canny edge detection
# RESULT: Binary edge map (white = edges)

low_thr, high_thr = 50, 150
edges = cv2.Canny(gray_gamma, low_thr, high_thr)

# Optional multi-scale edges (combine different blurs)
# RESULT: Captures both sharp and slightly soft boundaries
gray_blur2 = cv2.GaussianBlur(gray_gamma, (9, 9), 0)
edges2 = cv2.Canny(gray_blur2, low_thr, high_thr)

# Combine edges from multiple scales
# RESULT: More complete edge coverage
edges_combined = cv2.bitwise_or(edges, edges2)

plt.figure(figsize=(14,4))
plt.subplot(1,3,1); plt.imshow(edges, cmap="gray"); plt.title("Canny (5x5 blur)"); plt.axis("off")
plt.subplot(1,3,2); plt.imshow(edges2, cmap="gray"); plt.title("Canny (9x9 blur)"); plt.axis("off")
plt.subplot(1,3,3); plt.imshow(edges_combined, cmap="gray"); plt.title("Combined edges"); plt.axis("off")
plt.savefig(output_dir / "03_CannyEdgeDetection", dpi=300, bbox_inches="tight")
plt.close()

""" POST PROCESSING """

""" Morphological cleaning """

# Morphological closing connects broken edges
# RESULT: Roof boundaries become more continuous

kernel = np.ones((5, 5), np.uint8)

closed = cv2.morphologyEx(edges_combined, cv2.MORPH_CLOSE, kernel, iterations=2)

# Slight dilation thickens edges (helps fill shapes later)
# RESULT: More solid candidate regions
dilated = cv2.dilate(closed, kernel, iterations=1)

#Remove small speckles with opening
# RESULT: Cleaner candidate mask
opened = cv2.morphologyEx(dilated, cv2.MORPH_OPEN, kernel, iterations=1)

plt.figure(figsize=(14,4))
plt.subplot(1,3,1); plt.imshow(closed, cmap="gray"); plt.title("Closed"); plt.axis("off")
plt.subplot(1,3,2); plt.imshow(dilated, cmap="gray"); plt.title("Dilated"); plt.axis("off")
plt.subplot(1,3,3); plt.imshow(opened, cmap="gray"); plt.title("Opened (cleaned)"); plt.axis("off")
plt.savefig(output_dir / "04_MorphologicalCleaning", dpi=300, bbox_inches="tight")
plt.close()

""" Connected components filering
"""
# Connected components finds blobs (groups of connected pixels)
# RESULT: remove blobs that are too small to be buildings

num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(opened, connectivity=8)

# Create an empty mask for filtered components
# RESULT: This will hold likely building candidates
filtered = np.zeros_like(opened)

# Size threshold in pixels (tune based on NAIP resolution + AOI)
# RESULT: Removes tiny noise blobs
min_area_px = 200  # try 100–800 depending on AOI scale

for i in range(1, num_labels):  # skip label 0 (background)
    area = stats[i, cv2.CC_STAT_AREA]
    if area >= min_area_px:
        filtered[labels == i] = 255

plt.figure(figsize=(10,10))
plt.imshow(filtered, cmap="gray")
plt.title("Filtered candidate blobs (size-filtered)")
plt.axis("off")
plt.savefig(output_dir / "05_ConnectedComponentsFiltering", dpi=300, bbox_inches="tight")
plt.close()


""" Vectorisation (raster plots to polygons)
"""

# Convert binary mask to polygons using rasterio.features.shapes
# RESULT: A GeoDataFrame of candidate footprint polygons in raster CRS

mask = filtered > 0

polys = []
vals = []

for geom, val in shapes(filtered.astype(np.uint8), mask=mask, transform=transform):
    polys.append(shape(geom))
    vals.append(val)

cand_gdf = gpd.GeoDataFrame({"value": vals}, geometry=polys, crs=raster_crs)

# Remove tiny polygons by area (in meters) -> reproject to a metric CRS
# RESULT: More realistic footprint candidates
cand_metric = cand_gdf.to_crs(cand_gdf.estimate_utm_crs())

cand_metric["area_m2"] = cand_metric.geometry.area

min_area_m2 = 30   # tune: small sheds might be 15–30 m²
max_area_m2 = 3000 # tune: remove huge road-like polygons

cand_metric = cand_metric[(cand_metric["area_m2"] >= min_area_m2) & (cand_metric["area_m2"] <= max_area_m2)].copy()

# Simplify polygons to reduce jagged edges
# RESULT: Cleaner footprint shapes
cand_metric["geometry"] = cand_metric.geometry.simplify(tolerance=0.5, preserve_topology=True)

# Back to WGS84 for web mapping + GeoJSON
cand_out = cand_metric.to_crs("EPSG:4326")

cand_out.head(), len(cand_out)

""" Export GeoJSON """
# Export GeoJSON
# Export candidate footprints for portfolio + viewers
# RESULT: Downloadable GIS layer
os.makedirs("outputs/vectors", exist_ok=True)
cand_out.to_file("outputs/vectors/candidate_footprints.geojson", driver="GeoJSON")


""" 
COMPARE RESULTS WITH OPEN STREET MAP (OSM) 
"""
# Fetch OSM buildings
# WHY: Fetch OSM building footprints in AOI
# RESULT: Reference polygons to compare with our candidates

# Use AOI polygon in WGS84
aoi_poly_wgs84 = aoi_gdf.geometry.iloc[0]

# OSMnx: fetch building geometries
osm_buildings = ox.features_from_polygon(aoi_poly_wgs84, tags={"building": True})

# Keep only polygonal geometries
osm_buildings = osm_buildings[osm_buildings.geometry.type.isin(["Polygon", "MultiPolygon"])].copy()
osm_buildings = gpd.GeoDataFrame(osm_buildings, geometry="geometry", crs="EPSG:4326")

len(osm_buildings)

""" Compute simple overlap metrics 
"""
# WHY: Compute area overlaps in meters for meaningful stats
# RESULT: One-number “how much do we overlap?” metric

metric_crs = cand_out.estimate_utm_crs()
cand_m = cand_out.to_crs(metric_crs)
osm_m = osm_buildings.to_crs(metric_crs)

# Dissolve into single geometry for a lightweight global metric
cand_union = unary_union(cand_m.geometry)
osm_union = unary_union(osm_m.geometry)

inter_area = cand_union.intersection(osm_union).area
union_area = cand_union.union(osm_union).area

iou = inter_area / union_area if union_area > 0 else 0
overlap_pct = (inter_area / osm_union.area * 100) if osm_union.area > 0 else 0

iou, overlap_pct

""" Save metrics table """
# WHY: Save metrics as a table for README
# RESULT: Portfolio-friendly evaluation output

import pandas as pd
os.makedirs("outputs/tables", exist_ok=True)

df = pd.DataFrame([{
    "aoi_name": "Gilbert_AZ_example",
    "candidate_polygons": len(cand_out),
    "osm_buildings": len(osm_buildings),
    "intersection_area_m2": inter_area,
    "union_area_m2": union_area,
    "iou": iou,
    "overlap_pct_of_osm": overlap_pct
}])

df.to_csv("outputs/tables/evaluation_metrics.csv", index=False)
df


""" MAPS AND INTERACTIVE VISUALS """
# WHY: Build a single panel image
# RESULT: Clear storytelling in one screenshot

fig = plt.figure(figsize=(14,10))

ax1 = plt.subplot(2,2,1)
ax1.imshow(img_rgb); ax1.set_title("1) Original NAIP"); ax1.axis("off")

ax2 = plt.subplot(2,2,2)
ax2.imshow(gray_gamma, cmap="gray"); ax2.set_title("2) Preprocessed (CLAHE+Gamma)"); ax2.axis("off")

ax3 = plt.subplot(2,2,3)
ax3.imshow(edges_combined, cmap="gray"); ax3.set_title("3) Edges (Canny)"); ax3.axis("off")

ax4 = plt.subplot(2,2,4)
ax4.imshow(filtered, cmap="gray"); ax4.set_title("4) Candidate blobs"); ax4.axis("off")

os.makedirs("outputs/maps", exist_ok=True)
plt.tight_layout()
plt.savefig("outputs/maps/panel_before_after.png", dpi=200)
plt.close()

""" Interactive map """

# Build a quick folium map centered on the AOI
# RESULT: Interactive footprint visualization

center_lat = (south + north) / 2
center_lon = (west + east) / 2

m = folium.Map(location=[center_lat, center_lon], zoom_start=16, tiles="CartoDB positron")

# Add candidate footprints
folium.GeoJson(
    cand_out,
    name="Candidate Footprints",
    tooltip=folium.GeoJsonTooltip(fields=[], aliases=[]),
).add_to(m)

# Add OSM buildings for comparison
folium.GeoJson(
    osm_buildings,
    name="OSM Buildings",
).add_to(m)

# folium.LayerControl().add_to(m)

# Save interactive map
interactive_map_path = Path("outputs/maps/building_edge_extraction_interactive.html")
interactive_map_path.parent.mkdir(parents=True, exist_ok=True)
m.save(interactive_map_path)

# Convert to absolute path for browser opening 
abs_path = interactive_map_path.resolve()

print("Interactive map saved at:", interactive_map_path)

# Open in browser
webbrowser.open(abs_path.as_uri())