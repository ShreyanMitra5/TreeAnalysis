"""
Generate the detailed methodology PDF for the Davis urban-forest study.
Run with a Python that has reportlab + pillow installed:
    python docs/build_methodology_pdf.py
Output: docs/Davis_Urban_Forest_Methodology.pdf
"""

import os
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                PageBreak, Table, TableStyle, HRFlowable)
from PIL import Image as PILImage

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIZ_01_04 = os.path.join(BASE, "01_04_tree_detection/results/data/visualizations")
VIZ_06_07 = os.path.join(BASE, "06_07_climate_roads/results/data/visualizations")
VIZ_08    = os.path.join(BASE, "08_statistics/results")
OUT_PDF   = os.path.join(BASE, "docs/Davis_Urban_Forest_Methodology.pdf")
_CACHE    = os.path.join(BASE, "docs/.fig_cache")
os.makedirs(_CACHE, exist_ok=True)

def _downscaled(path, target_w_px=1500):
    """Return a path to a width-capped JPEG copy so the PDF stays small.
    The source figures are 300-DPI PNGs (tens of MB each); embedding them
    verbatim produced a 220 MB file."""
    im = PILImage.open(path).convert("RGB")
    if im.width > target_w_px:
        h = int(im.height * target_w_px / im.width)
        im = im.resize((target_w_px, h), PILImage.LANCZOS)
    out = os.path.join(_CACHE, os.path.splitext(os.path.basename(path))[0] + ".jpg")
    im.save(out, "JPEG", quality=82, optimize=True)
    return out

# ── Styles ───────────────────────────────────────────────────────────────────
ss = getSampleStyleSheet()
NAVY = colors.HexColor("#1a3c5e")
GREEN = colors.HexColor("#2e7d32")
GREY = colors.HexColor("#555555")

styles = {
    "title": ParagraphStyle("title", parent=ss["Title"], fontSize=22, textColor=NAVY,
                            spaceAfter=6, leading=26),
    "subtitle": ParagraphStyle("subtitle", parent=ss["Normal"], fontSize=12.5,
                               textColor=GREY, alignment=TA_CENTER, spaceAfter=4, leading=16),
    "h1": ParagraphStyle("h1", parent=ss["Heading1"], fontSize=16, textColor=NAVY,
                         spaceBefore=16, spaceAfter=6, leading=19),
    "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontSize=13, textColor=GREEN,
                         spaceBefore=11, spaceAfter=4, leading=16),
    "h3": ParagraphStyle("h3", parent=ss["Heading3"], fontSize=11.5, textColor=colors.black,
                         spaceBefore=8, spaceAfter=3, leading=14),
    "body": ParagraphStyle("body", parent=ss["Normal"], fontSize=10, alignment=TA_JUSTIFY,
                          leading=14.5, spaceAfter=6),
    "bullet": ParagraphStyle("bullet", parent=ss["Normal"], fontSize=10, alignment=TA_LEFT,
                            leading=14, spaceAfter=2, leftIndent=16, bulletIndent=6),
    "caption": ParagraphStyle("caption", parent=ss["Normal"], fontSize=8.5, textColor=GREY,
                             alignment=TA_CENTER, spaceBefore=3, spaceAfter=12, leading=11),
    "code": ParagraphStyle("code", parent=ss["Code"], fontSize=8.5, textColor=colors.HexColor("#222"),
                          backColor=colors.HexColor("#f4f4f4"), leading=11, leftIndent=8,
                          rightIndent=8, spaceBefore=4, spaceAfter=8, borderPadding=5),
    "note": ParagraphStyle("note", parent=ss["Normal"], fontSize=9.5, alignment=TA_JUSTIFY,
                          leading=13, spaceAfter=6, leftIndent=10, rightIndent=10,
                          backColor=colors.HexColor("#fff6e0"), borderPadding=7,
                          textColor=colors.HexColor("#5a4500")),
}

story = []

def H1(t): story.append(Paragraph(t, styles["h1"]))
def H2(t): story.append(Paragraph(t, styles["h2"]))
def H3(t): story.append(Paragraph(t, styles["h3"]))
def P(t):  story.append(Paragraph(t, styles["body"]))
def NOTE(t): story.append(Paragraph("<b>Caveat.</b> " + t, styles["note"]))
def CODE(t): story.append(Paragraph(t.replace(" ", "&nbsp;"), styles["code"]))
def SP(h=6): story.append(Spacer(1, h))
def RULE(): story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#cccccc"),
                                    spaceBefore=6, spaceAfter=6))
def BULLETS(items):
    for it in items:
        story.append(Paragraph("&bull;&nbsp; " + it, styles["bullet"]))
    SP(4)

def FIG(path, caption, max_w=6.3, max_h=7.2):
    if not os.path.exists(path):
        story.append(Paragraph(f"[figure missing: {os.path.basename(path)}]", styles["caption"]))
        return
    small = _downscaled(path)
    iw, ih = PILImage.open(small).size
    ar = ih / iw
    w = max_w * inch
    h = w * ar
    if h > max_h * inch:
        h = max_h * inch
        w = h / ar
    img = Image(small, width=w, height=h)
    img.hAlign = "CENTER"
    story.append(img)
    story.append(Paragraph(caption, styles["caption"]))

def TABLE(data, col_widths=None, font=8.5, header=True):
    t = Table(data, colWidths=col_widths, hAlign="CENTER")
    sty = [("FONTSIZE", (0, 0), (-1, -1), font),
           ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
           ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        sty += [("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6f9")])]
    t.setStyle(TableStyle(sty))
    story.append(t)
    SP(10)

# ═════════════════════════════════════════════════════════════════════════════
# TITLE
# ═════════════════════════════════════════════════════════════════════════════
SP(40)
story.append(Paragraph("Mapping the Urban Forest of Davis, California", styles["title"]))
story.append(Paragraph("A Reproducible Remote-Sensing Pipeline for Tree Detection, Canopy "
                       "Segmentation, and Cross-Domain Environmental Analysis", styles["subtitle"]))
SP(10)
story.append(Paragraph("Detailed Methodology and Data Description", styles["subtitle"]))
SP(6)
story.append(Paragraph("Prepared as supporting methods documentation for journal submission",
                       styles["caption"]))
SP(20)
FIG(os.path.join(VIZ_01_04, "08_full_combined.png"),
    "Figure 1. Synthesis of the core pipeline output over the City of Davis: DeepForest crown "
    "boxes (yellow), tree centroids (red), and the SAM+NDVI canopy mask (green) on 2022 NAIP "
    "imagery, with headline counts.", max_h=4.6)

story.append(PageBreak())

# ═════════════════════════════════════════════════════════════════════════════
# 1. OVERVIEW
# ═════════════════════════════════════════════════════════════════════════════
H1("1. Overview and Design Philosophy")
P("This document describes, in full, the eight-script computational pipeline used to map and "
  "characterise the urban forest of Davis, California. The pipeline ingests publicly available "
  "aerial imagery and open geospatial datasets and produces (i) a per-tree inventory, (ii) a "
  "high-resolution canopy mask, (iii) gridded density and coverage products, (iv) a temperature "
  "context layer, (v) a road and sidewalk infrastructure layer, and (vi) a fused, cell-level "
  "statistical analysis relating the urban forest to the built and climatic environment.")
P("The work is organised into three execution stages, each self-contained and reproducible:")
BULLETS([
    "<b>Stage A -- Tree detection and canopy (scripts 01-04).</b> Acquires NAIP imagery and "
    "produces the tree inventory, canopy mask, and gridded analysis. Runs on a GPU notebook.",
    "<b>Stage B -- Climate and infrastructure (scripts 06-07).</b> Derives a temperature layer "
    "for the exact imaging date and a road/sidewalk layer. Runs on a CPU notebook.",
    "<b>Stage C -- Cross-domain statistics (script 08).</b> Fuses every product onto one "
    "100 m grid and computes descriptive and inferential statistics. Runs locally.",
])
P("A guiding principle throughout is <b>methodological honesty</b>: every product is reported "
  "with its native resolution and known limitations, and no inferential claim is made beyond "
  "what the data can support (see Section 9). All thresholds and parameters are exposed as "
  "named constants so the analysis is fully reproducible.")

H2("1.1 Coordinate reference systems")
P("Raster and vector products are maintained in <b>EPSG:4326</b> (WGS-84 geographic) for "
  "interoperability with the source imagery. Area and distance computations are performed in "
  "<b>EPSG:32610</b> (UTM zone 10N, metres) so that crown areas, buffer widths, and cell areas "
  "are metrically correct. The independent CAL FIRE validation product is native to "
  "EPSG:3310 (California Teale Albers); comparisons are made after reprojecting to a common frame.")

# ═════════════════════════════════════════════════════════════════════════════
# 2. STUDY AREA AND DATA
# ═════════════════════════════════════════════════════════════════════════════
H1("2. Study Area and Data Sources")
P("The study area is the incorporated City of Davis, Yolo County, California, defined by an "
  "official municipal boundary polygon (<i>davis_city_boundary</i>, EPSG:4326). All products "
  "are clipped to this boundary so that statistics describe the city proper rather than a "
  "rectangular bounding box. The analysed land area is approximately 25.7 km2.")

H2("2.1 NAIP 2022 aerial imagery (primary input)")
P("The primary input is the USDA National Agriculture Imagery Program (NAIP) 2022 product, "
  "accessed through the Google Earth Engine collection <i>USDA/NAIP/DOQQ</i>. NAIP provides "
  "four spectral bands -- Red, Green, Blue, and Near-Infrared (NIR) -- at approximately 0.6 m "
  "ground sample distance. The four-band composition is essential to this study: the visible "
  "bands drive crown detection and segmentation, while the NIR band enables the Normalised "
  "Difference Vegetation Index (NDVI) used to distinguish living vegetation from spectrally "
  "similar but non-vegetated surfaces.")
P("Earth Engine reports that the tiles covering Davis were acquired on <b>two dates in 2022: "
  "20 May and 9 July</b>. The pipeline reads these acquisition timestamps programmatically and "
  "assigns the representative (most frequent) date of 20 May 2022, placing the imagery in the "
  "<b>spring</b> growing season. This date is propagated to the climate stage so that the "
  "temperature layer corresponds to the actual imaging conditions.")

H2("2.2 Supporting datasets")
TABLE([
    ["Dataset", "Source", "Role", "Native resolution"],
    ["NAIP 2022 (R/G/B/NIR)", "USDA via Google Earth Engine", "Detection, segmentation, NDVI", "~0.6 m"],
    ["Historical temperature", "Open-Meteo Archive (ERA5)", "Climate context layer", "~9 km (reanalysis)"],
    ["Roads & footways", "OpenStreetMap (OSMnx)", "Infrastructure layer", "Vector"],
    ["City boundary", "Municipal polygon", "Clipping / area normalisation", "Vector"],
    ["CA Urban Tree Canopy 2022", "CAL FIRE / EarthDefine", "Independent validation", "0.6 m (LiDAR+DCNN)"],
], col_widths=[1.7*inch, 1.9*inch, 1.7*inch, 1.1*inch])

# ═════════════════════════════════════════════════════════════════════════════
# 3. STAGE A
# ═════════════════════════════════════════════════════════════════════════════
story.append(PageBreak())
H1("3. Stage A -- Tree Detection and Canopy Segmentation (Scripts 01-04)")

H2("3.1 Script 01 -- NAIP acquisition and mosaicking")
P("Script 01 authenticates to Earth Engine using a service-account key (stored as an encrypted "
  "notebook secret, never in code), filters the NAIP/DOQQ collection to the Davis boundary and "
  "to calendar year 2022, and selects the R, G, B, and N bands. Because Earth Engine's "
  "single-request download endpoint (<i>getDownloadURL</i>) is capped at 50 MB, and Davis at "
  "0.6 m exceeds 1 GB, the region is tiled into a grid of 0.01-degree cells (about 1 km, "
  "roughly 14 MB each). Each tile is downloaded independently as a GeoTIFF and the tiles are "
  "mosaicked with <i>rasterio.merge</i> into a single four-band raster.")
P("<b>Output.</b> <i>davis_naip_2022.tif</i> -- a four-band (R, G, B, NIR), 0.6 m, ~22,000 x "
  "7,600 pixel GeoTIFF in EPSG:4326 (~560 MB), covering the city boundary. This single file is "
  "the common substrate for all downstream image processing.")
FIG(os.path.join(VIZ_01_04, "01_raw_naip_davis.png"),
    "Figure 2. The mosaicked NAIP 2022 true-colour composite for the City of Davis -- the raw "
    "input to detection and segmentation.", max_h=3.4)

H2("3.2 Script 02 -- Crown detection (DeepForest) with an NDVI vegetation gate")
P("Script 02 detects individual tree crowns using <b>DeepForest</b>, a RetinaNet-based deep "
  "object detector pre-trained on airborne RGB imagery for tree-crown bounding-box prediction. "
  "Model weights (the NEON release) are loaded from the Hugging Face Hub "
  "(<i>weecology/deepforest-tree</i>) for reliability. Because the mosaic is far too large to "
  "process at once, it is traversed with a sliding window of <b>512 x 512 pixels with 128 px "
  "overlap</b>; the overlap recovers crowns that would otherwise be split at patch edges.")
P("Two filters convert raw detections into a clean inventory:")
BULLETS([
    "<b>NDVI vegetation gate.</b> For each candidate box, the mean NDVI = (NIR - Red)/(NIR + Red) "
    "is computed from the NAIP bands. Boxes with mean NDVI below <b>0.2</b> are discarded. This "
    "removes false positives on rooftops, vehicles, painted surfaces, and bare ground that the "
    "RGB detector may flag, while retaining living tree crowns.",
    "<b>Non-maximum suppression (NMS).</b> After the per-patch detections are translated into "
    "global pixel coordinates, overlapping boxes from neighbouring windows are merged with NMS "
    "at an IoU threshold of <b>0.3</b>, preventing double counting in the overlap zones.",
])
P("A confidence floor of 0.05 is applied at the detector to favour recall, with the NDVI gate "
  "and NMS acting as precision guards. Surviving box centroids and corners are converted from "
  "pixel to geographic coordinates and clipped to the municipal boundary.")
P("<b>Outputs.</b> <i>trees.geojson</i> -- one point per tree (crown centroid) with a "
  "<i>confidence</i> attribute; and <i>trees_boxes.geojson</i> -- the corresponding crown "
  "bounding boxes. The current run yields <b>11,741 trees</b>.")
FIG(os.path.join(VIZ_01_04, "09_full_detections.png"),
    "Figure 3. DeepForest + NDVI detections across Davis: crown boxes (yellow) and centroids "
    "(green). The badge reports the total inventory size.", max_h=3.4)

H2("3.3 Script 03 -- Canopy segmentation (SAM) augmented with NDVI")
P("Script 02 yields where trees are; Script 03 delineates how much canopy each covers. It uses "
  "the <b>Segment Anything Model (SAM, ViT-B)</b> in box-prompted mode: each detection box is "
  "supplied to SAM as a prompt, and SAM returns a pixel-accurate crown mask. The mosaic is "
  "processed in 800 x 800 px windows (100 px overlap) for memory efficiency.")
P("SAM alone tends to under-segment large, contiguous, or shadowed canopy. To recover fuller "
  "crown extent without admitting unrelated vegetation, the canopy for each detection is taken "
  "as the <b>union of the SAM mask and the NDVI&gt;=0.2 pixels inside that detection box</b>. "
  "The box constraint keeps the augmentation tree-specific -- lawns and crops far from any "
  "detection are never included.")
P("<b>Outputs.</b> <i>canopy_mask.tif</i> -- a 0.6 m binary GeoTIFF (1 = canopy) with nodata "
  "encoded as 255 so that background (0) remains a valid, countable value; and "
  "<i>tree_crowns.geojson</i> -- vectorised crown polygons, each carrying an <i>area_m2</i> "
  "attribute computed in UTM. The choice of 255 (not 0) for nodata is deliberate and corrects "
  "a subtle but consequential accounting error described in Section 9.")
FIG(os.path.join(VIZ_01_04, "10_full_canopy_purple.png"),
    "Figure 4. The SAM+NDVI canopy mask (purple) over Davis. Reported canopy area is "
    "approximately 2.45 km2.", max_h=3.4)

H2("3.4 Script 04 -- Gridded analysis")
P("Script 04 summarises the point and pixel products onto a regular <b>100 m analysis grid</b> "
  "built in UTM and clipped to the city boundary (~2,750 cells). For each cell it computes:")
BULLETS([
    "<b>tree_count</b> -- number of detected crown centroids whose location falls within the "
    "cell (one-to-one spatial join, so each tree is counted exactly once);",
    "<b>canopy_pct</b> -- the percentage of the cell's pixels classified as canopy, computed "
    "as canopy pixels divided by all pixels inside the cell polygon.",
])
P("Cell values are written both as a tabular product (<i>summary.csv</i>) and as rasterised "
  "GeoTIFFs (<i>density_map.tif</i>, <i>canopy_coverage.tif</i>). An area-weighted summary over "
  "the boundary-clipped grid gives the headline canopy figures (~2.45 km2; ~9 percent cover).")
P("Script 04 also renders the publication figures for this stage, including the combined "
  "detection+canopy map (Figure 1), the density and coverage heatmaps (Figure 5), and "
  "automatically-placed zoom insets centred on the densest tree clusters (Figure 6).")
FIG(os.path.join(VIZ_01_04, "06_density_heatmap.png"),
    "Figure 5. Tree density per 100 m cell across Davis (corrected counts).", max_h=3.7)
FIG(os.path.join(VIZ_01_04, "11_zoom_inset_1.png"),
    "Figure 6. Representative high-density detail inset: raw NAIP (left) versus detections plus "
    "canopy (right), auto-selected at a dense cluster.", max_h=3.0)

# ═════════════════════════════════════════════════════════════════════════════
# 4. STAGE B
# ═════════════════════════════════════════════════════════════════════════════
story.append(PageBreak())
H1("4. Stage B -- Climate and Infrastructure (Scripts 06-07)")

H2("4.1 Script 06 -- Date-matched temperature layer")
P("Script 06 builds a temperature context layer for the exact NAIP imaging date. It first "
  "queries Earth Engine for the acquisition timestamps of the NAIP tiles over Davis (here "
  "20 May and 9 July 2022), derives the representative date and its season, and then retrieves "
  "daily-mean 2 m air temperature for that date from the <b>Open-Meteo historical archive</b> "
  "(which serves ERA5 reanalysis). To produce a spatial field rather than a single value, the "
  "script samples a grid of points spanning the city plus a 0.18-degree margin, then "
  "interpolates (cubic, with nearest-neighbour fill) onto a ~30 m raster and clips to the "
  "boundary.")
P("<b>Output.</b> <i>davis_temperature.tif</i> -- a single-band temperature raster (deg C, "
  "EPSG:4326) tagged with the NAIP date and season. The full set of acquisition dates is stored "
  "in the file metadata for traceability.")
NOTE("ERA5 reanalysis has an effective resolution of roughly 9 km, whereas Davis spans only a "
     "few kilometres. The within-city temperature range is therefore about 0.25 deg C -- below "
     "the resolving power of the source. This layer is treated strictly as descriptive context; "
     "it is NOT used to infer a canopy cooling effect (see Section 9).")
FIG(os.path.join(VIZ_06_07, "12_temperature_heatmap.png"),
    "Figure 7. Date-matched air-temperature field for Davis (20 May 2022). The near-uniform "
    "field reflects the coarse resolution of the ERA5 source.", max_h=3.4)

H2("4.2 Script 07 -- Road and sidewalk extraction")
P("Script 07 derives the built linear infrastructure from <b>OpenStreetMap</b> via the OSMnx "
  "library. It downloads the drivable road network and the pedestrian network (footways, paths, "
  "pedestrian ways, cycleways, steps) within the city polygon. Centrelines are buffered in UTM "
  "to realistic half-widths -- <b>4 m for roads, 1.5 m for sidewalks</b> -- reprojected to "
  "EPSG:4326, clipped to the boundary, and rasterised at ~2 m.")
P("<b>Outputs.</b> <i>davis_roads.tif</i> and <i>davis_sidewalks.tif</i> (binary masks) plus a "
  "combined classified raster <i>davis_roads_sidewalks.tif</i> (1 = road, 2 = sidewalk). These "
  "give the spatial footprint of the street network used in the street-tree analysis.")
FIG(os.path.join(VIZ_06_07, "14_roads_sidewalks_mask.png"),
    "Figure 8. OpenStreetMap-derived roads (red) and sidewalks/footways (cyan) for Davis.",
    max_h=3.6)

# ═════════════════════════════════════════════════════════════════════════════
# 5. STAGE C
# ═════════════════════════════════════════════════════════════════════════════
story.append(PageBreak())
H1("5. Stage C -- Cross-Domain Statistical Analysis (Script 08)")
P("Script 08 is the analytical heart of the study. It fuses every product from Stages A and B "
  "onto a single common 100 m grid (clipped to the boundary) and derives, for each cell, six "
  "variables: tree count, tree density per hectare, canopy cover (%), mean temperature (deg C), "
  "road cover (%), and sidewalk cover (%). From this fused table it computes descriptive "
  "statistics, the full correlation structure, targeted bivariate relationships, and a "
  "tree-to-road proximity analysis.")

H2("5.1 Zonal computation")
P("Continuous variables (temperature) are summarised by the mean of valid pixels per cell. "
  "Fractional cover variables (canopy, road, sidewalk) are computed as the count of target "
  "pixels divided by the total pixels inside the cell polygon, where 'inside' is defined "
  "geometrically rather than by the raster's nodata flag. This distinction is critical: the "
  "road and sidewalk masks store background as 0 with a nodata value of 0, so naively trusting "
  "the nodata flag would discard all background and report ~100 percent cover for any cell "
  "touching a road. The geometry-based denominator yields correct cover fractions (mean road "
  "cover ~9.5 percent per cell).")

H2("5.2 Tree-to-road proximity (distance transform)")
P("To quantify the street-tree pattern, a Euclidean distance transform is applied to the road "
  "raster, producing for every pixel its metric distance to the nearest road (anisotropic "
  "sampling accounts for the longitude/latitude pixel dimensions). Each tree is then sampled "
  "against this distance surface. The result is a clear street-tree signature: the median tree "
  "is ~16 m from a road and roughly half of all trees lie within 15 m of one.")
FIG(os.path.join(VIZ_08, "23_distance_to_nearest_road.png"),
    "Figure 9. Distribution (left) and cumulative distribution (right) of tree distance to the "
    "nearest road, evidencing a strong street-tree planting pattern.", max_h=3.0)

H2("5.3 Correlation structure and bivariate relationships")
P("A Pearson correlation matrix is computed across the six per-cell variables (Figure 10). "
  "Targeted regressions then examine the relationships of interest -- tree density and canopy "
  "versus road cover -- with slope, correlation coefficient, p-value, and sample size reported "
  "on each panel. Density-based regressions are restricted to near-full cells to avoid the "
  "inflation that small boundary slivers would introduce.")
FIG(os.path.join(VIZ_08, "19_correlation_matrix.png"),
    "Figure 10. Pearson correlation matrix among the fused per-cell variables.", max_h=4.0)
FIG(os.path.join(VIZ_08, "24_spatial_small_multiples.png"),
    "Figure 11. Spatial small-multiples of the four principal variables. The temperature panel "
    "visibly shows the coarse, interpolation-scale ERA5 field.", max_h=3.6)

H2("5.4 Distributions and descriptive products")
P("Script 08 also characterises the underlying distributions that a results section requires: "
  "per-cell variable histograms, the crown-area distribution (linear and log scale), and the "
  "DeepForest detection-confidence distribution. Two tabular products are emitted: "
  "<i>cell_level_dataset.csv</i> (the analysis-ready fused table, one row per cell) and "
  "<i>summary_statistics.csv</i> (count, mean, standard deviation, and quartiles for every "
  "variable).")
FIG(os.path.join(VIZ_08, "16_variable_distributions.png"),
    "Figure 12. Per-cell distributions of the six analysis variables with mean and median markers.",
    max_h=3.6)
FIG(os.path.join(VIZ_08, "17_crown_area_distribution.png"),
    "Figure 13. Segmented crown-area distribution (linear and log scale).", max_h=2.7)

# ═════════════════════════════════════════════════════════════════════════════
# 6. DATA DICTIONARY
# ═════════════════════════════════════════════════════════════════════════════
story.append(PageBreak())
H1("6. Data Dictionary -- What Each Product Means")
P("The following tables define every persistent product and the meaning of its key fields, so "
  "that the datasets can be interpreted and re-used independently of the code.")

H2("6.1 Vector and tabular products")
TABLE([
    ["Product", "Geometry / rows", "Key fields and meaning"],
    ["trees.geojson", "Points (one per tree)", "confidence: DeepForest detection score (0-1)"],
    ["trees_boxes.geojson", "Polygons (crown boxes)", "confidence: detection score"],
    ["tree_crowns.geojson", "Polygons (SAM+NDVI crowns)", "area_m2: crown area in square metres (UTM)"],
    ["summary.csv", "One row per 100 m cell", "tree_count; canopy_pct; lon/lat of cell centroid"],
    ["cell_level_dataset.csv", "One row per 100 m cell", "tree_count, trees_per_ha, canopy_pct, temp_c, road_pct, sidewalk_pct, area_ha"],
    ["summary_statistics.csv", "One row per variable", "count, mean, std, min, quartiles, max"],
], col_widths=[1.7*inch, 1.7*inch, 3.0*inch])

H2("6.2 Raster products")
TABLE([
    ["Raster", "Values / units", "Resolution / CRS"],
    ["davis_naip_2022.tif", "R,G,B,NIR reflectance (0-255)", "0.6 m / EPSG:4326"],
    ["canopy_mask.tif", "1 = canopy, 0 = background, 255 = nodata", "0.6 m / EPSG:4326"],
    ["density_map.tif", "trees per 100 m cell (float)", "cell-rasterised / EPSG:4326"],
    ["canopy_coverage.tif", "canopy fraction per cell (0-1)", "cell-rasterised / EPSG:4326"],
    ["davis_temperature.tif", "daily-mean air temperature (deg C)", "~30 m / EPSG:4326"],
    ["davis_roads.tif / sidewalks", "1 = present, 0 = absent", "~2 m / EPSG:4326"],
    ["davis_roads_sidewalks.tif", "1 = road, 2 = sidewalk", "~2 m / EPSG:4326"],
], col_widths=[1.9*inch, 2.5*inch, 2.0*inch])

# ═════════════════════════════════════════════════════════════════════════════
# 7. VALIDATION
# ═════════════════════════════════════════════════════════════════════════════
H1("7. Independent Validation")
P("The canopy product is validated against the <b>CAL FIRE / EarthDefine 'California Urban Tree "
  "Canopy 2022'</b> dataset, an independent, authoritative canopy map derived from the same "
  "2022 NAIP imagery but additionally fused with airborne LiDAR and produced by a deep "
  "convolutional semantic-segmentation workflow with manual quality control. Crucially, the "
  "reference is a <b>canopy-cover product, not a tree inventory</b>: it can validate canopy "
  "area and coverage, but it contains no count against which the 11,741-tree figure could be "
  "checked directly.")
P("Clipped to the identical municipal boundary, the reference reports about <b>7.12 km2 of "
  "canopy (27.7 percent cover)</b>, whereas this pipeline reports about <b>2.45 km2 (9.5 "
  "percent)</b> -- roughly one third of the reference. This gap is expected and informative: "
  "the reference exploits LiDAR <i>height</i> to separate trees from spectrally identical grass "
  "and low vegetation, information unavailable in four-band imagery alone. The present pipeline "
  "deliberately keeps canopy tree-specific (anchored to detected crowns) rather than labelling "
  "all green pixels, trading recall for specificity.")

# ═════════════════════════════════════════════════════════════════════════════
# 8. RESULTS SUMMARY
# ═════════════════════════════════════════════════════════════════════════════
H1("8. Headline Results")
TABLE([
    ["Metric", "Value"],
    ["Trees detected (city)", "11,741"],
    ["Analysed land area", "~25.7 km2"],
    ["Canopy area (this pipeline)", "~2.45 km2"],
    ["Mean canopy cover", "~9.3 %"],
    ["Reference canopy (CAL FIRE, same boundary)", "7.12 km2 / 27.7 %"],
    ["Mean road cover per cell", "~9.5 %"],
    ["Trees within 15 m of a road", "~49 % (median 16 m)"],
    ["Within-city temperature range (ERA5)", "~0.25 deg C (not resolvable)"],
], col_widths=[3.6*inch, 2.4*inch])

# ═════════════════════════════════════════════════════════════════════════════
# 9. LIMITATIONS
# ═════════════════════════════════════════════════════════════════════════════
H1("9. Limitations and Threats to Validity")
P("A credible paper must state its boundaries plainly. The following limitations are intrinsic "
  "to the data and methods and should be reported as such.")
BULLETS([
    "<b>Canopy under-detection.</b> Without LiDAR height, four-band imagery cannot separate "
    "trees from grass as the LiDAR-assisted reference does; the pipeline recovers ~34 percent "
    "of the reference canopy. The product is best read as a <i>crown-anchored, high-specificity</i> "
    "canopy estimate rather than a total green-cover estimate.",
    "<b>Temperature is not micro-climatic.</b> The ERA5 source (~9 km) yields a within-city "
    "range of ~0.25 deg C. Any apparent canopy-temperature correlation at the cell level is an "
    "interpolation artefact; consequently <b>no cooling effect is claimed</b>. Temperature is "
    "reported only as date-matched regional context.",
    "<b>Detector domain gap.</b> DeepForest's released weights were trained largely on NEON "
    "sites that differ from Californian urban canopy; some crowns are missed or merged. The "
    "0.05 confidence floor, 0.2 NDVI gate, and 128 px overlap mitigate but do not eliminate this.",
    "<b>NDVI threshold sensitivity.</b> The 0.2 NDVI gate trades recall against precision; a "
    "lower value would admit more marginal vegetation (and noise), a higher value would drop "
    "stressed or sparse crowns. The chosen value is conservative.",
    "<b>OSM completeness.</b> The road/sidewalk layer is only as complete and current as "
    "OpenStreetMap; sidewalk coverage in particular varies by contributor activity.",
    "<b>Boundary and edge effects.</b> Cells trimmed at the municipal boundary are smaller than "
    "1 ha; per-area rates for such slivers are excluded from density regressions.",
])

# ═════════════════════════════════════════════════════════════════════════════
# 10. REPRODUCIBILITY
# ═════════════════════════════════════════════════════════════════════════════
H1("10. Reproducibility and Key Parameters")
P("Every tunable parameter is a named constant at the top of its script. The principal values "
  "used in this study are:")
TABLE([
    ["Parameter", "Value", "Script / purpose"],
    ["Tile size (download)", "0.01 deg (~1 km)", "01 / stay under 50 MB GEE cap"],
    ["Detection patch / overlap", "512 px / 128 px", "02 / sliding-window detection"],
    ["NDVI vegetation gate", "0.20", "02, 03 / vegetation specificity"],
    ["Detection confidence floor", "0.05", "02 / recall-oriented"],
    ["NMS IoU threshold", "0.30", "02 / de-duplicate overlaps"],
    ["SAM patch / overlap", "800 px / 100 px", "03 / segmentation tiling"],
    ["Road / sidewalk buffer", "4.0 m / 1.5 m", "07 / centreline widths"],
    ["Analysis grid", "100 m", "04, 08 / aggregation unit"],
], col_widths=[2.0*inch, 1.5*inch, 2.5*inch])
P("Execution environments: Stage A requires a GPU notebook with internet and a Google Earth "
  "Engine service-account secret; Stage B requires a CPU notebook with internet and the same "
  "secret; Stage C runs locally with the Python scientific stack (numpy, pandas, geopandas, "
  "rasterio, scipy, matplotlib). The repository is organised by stage, with each stage's scripts "
  "and results co-located, plus a boundary folder and this documentation.")

# ═════════════════════════════════════════════════════════════════════════════
# 11. REFERENCES
# ═════════════════════════════════════════════════════════════════════════════
H1("11. Selected References and Data Citations")
for ref in [
    "USDA Farm Service Agency. National Agriculture Imagery Program (NAIP), 2022. "
    "Accessed via Google Earth Engine, collection USDA/NAIP/DOQQ.",
    "B. G. Weinstein, S. Marconi, S. Bohlman, A. Zare, and E. White, "
    "\"Individual tree-crown detection in RGB imagery using semi-supervised deep learning "
    "neural networks,\" Remote Sensing, 2019. (DeepForest).",
    "A. Kirillov et al., \"Segment Anything,\" Proc. IEEE/CVF ICCV, 2023. (SAM).",
    "H. Hersbach et al., \"The ERA5 global reanalysis,\" Q. J. R. Meteorol. Soc., 2020. "
    "Served via the Open-Meteo Historical Weather API.",
    "OpenStreetMap contributors, 2024. Road and footway networks via the OSMnx library "
    "(G. Boeing, 2017).",
    "California Department of Forestry and Fire Protection (CAL FIRE) and EarthDefine, "
    "\"California Urban Tree Canopy 2022,\" derived from 2022 NAIP imagery and LiDAR.",
    "Gorelick et al., \"Google Earth Engine: Planetary-scale geospatial analysis for everyone,\" "
    "Remote Sensing of Environment, 2017.",
]:
    story.append(Paragraph(ref, ParagraphStyle("ref", parent=styles["body"], fontSize=9,
                          leftIndent=14, firstLineIndent=-14, spaceAfter=5)))

RULE()
story.append(Paragraph("Generated programmatically from the project pipeline. All figures are "
             "the actual outputs of scripts 01-08 over the City of Davis, 2022.",
             styles["caption"]))


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GREY)
    canvas.drawString(0.9 * inch, 0.55 * inch, "Davis Urban Forest -- Methodology")
    canvas.drawRightString(7.6 * inch, 0.55 * inch, "Page %d" % doc.page)
    canvas.restoreState()


doc = SimpleDocTemplate(OUT_PDF, pagesize=letter,
                        leftMargin=0.9*inch, rightMargin=0.9*inch,
                        topMargin=0.85*inch, bottomMargin=0.85*inch,
                        title="Davis Urban Forest -- Methodology")
doc.build(story, onFirstPage=_footer, onLaterPages=_footer)

import shutil
shutil.rmtree(_CACHE, ignore_errors=True)   # remove temp downscaled-image cache
print("Wrote", OUT_PDF)
