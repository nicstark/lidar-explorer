"""Settings for the Rutland County falls and gorge finder.

Thresholds were calibrated on the Gully Brook / Bird Mountain pilot (Nov 2026):
28 of 28 reviewed gorge reaches confirmed real; Gully Brook upper and lower falls found.
"""
import os
from pathlib import Path

ROOT = Path(__file__).parent
# Area to run: "rutland" (default) or "vermont" (all 14 counties). Set with `python run.py <step> --region vermont`
# or the LIDAR_REGION environment variable. Vermont keeps its own work_vt/, out_vt/ and site_vt/, so the Rutland
# results and the published map are untouched by a statewide run.
REGION = os.environ.get("LIDAR_REGION", "rutland").strip().lower()
assert REGION in ("rutland", "vermont"), f"LIDAR_REGION must be rutland or vermont, not {REGION!r}"
STATE = REGION == "vermont"
_SFX = "_vt" if STATE else ""
WORK = ROOT / f"work{_SFX}"   # downloads, per-tile outputs (safe to delete and rebuild)
OUT = ROOT / f"out{_SFX}"     # merged results
SITE = ROOT / f"site{_SFX}"   # review map, ready to open or publish

COUNTY = "RUTLAND"
COUNTY_WHERE = "1=1" if STATE else f"CNTYNAME='{COUNTY}'"   # statewide: the union of all counties is the study area
CRS = 32145                   # Vermont State Plane (m)

# ---- tiling ----
TILE_M = 10_000               # tile core size
BUFFER_M = 1_000              # extra DEM around each core so flow routing and cross-sections see past the edge
DEM_RES = 1.0                 # m; DEM is pulled at 1 m, routed at 2 m
BURN_DEPTH_M = 10.0           # VHD streams are lowered this much in a second copy of the coarse DEM (canals/ditches left out)
BURN_FTYPES = ["StreamRiver", "ArtificialPath", "Connector"]
COARSE_RES = 20.0 if STATE else 10.0  # m; area-wide DEM used only for true drainage area (20 m statewide keeps
                                       # flow routing to about 6 GB of memory; 10 m would need 20 GB or more)

# ---- services ----
DEM_URL = "https://maps.vcgi.vermont.gov/arcgis/rest/services/EGC_services/IMG_VCGI_LIDARDEM_SP_NOCACHE_v1/ImageServer/exportImage"
VCGI = "https://services1.arcgis.com/BkFxaEFNwHqX3tAw/arcgis/rest/services"
BASEMAP = "https://maps.vcgi.vermont.gov/arcgis/rest/services/VCGI_services/VCGI_BASEMAP_SP_v2/MapServer"
ANR_WATER = "https://anrmaps.vermont.gov/arcgis/rest/services/Open_Data/OPENDATA_ANR_WATER_SP_NOCACHE_v2/MapServer"
ANR_GEO = "https://anrmaps.vermont.gov/arcgis/rest/services/Open_Data/OPENDATA_ANR_GEOLOGIC_SP_NOCACHE_v2/MapServer"

LAYERS = {  # name: (url, where)
    "county":     (f"{BASEMAP}/22", COUNTY_WHERE),
    "towns":      (f"{BASEMAP}/20", "1=1"),
    "streams":    (f"{VCGI}/FS_VCGI_OPENDATA_Water_VHDCARTO_line_SP_v1/FeatureServer/0", "1=1"),
    "waterbodies": (f"{VCGI}/FS_VCGI_OPENDATA_Water_VHDCARTO_poly_SP_v1/FeatureServer/0", "1=1"),  # lakes, ponds, wide rivers (map only)
    "roads_pub":  (f"{BASEMAP}/16", "1=1"),
    "roads_priv": (f"{BASEMAP}/17", "1=1"),
    "rail":       (f"{BASEMAP}/19", "1=1"),
    "trails":     (f"{VCGI}/Trails_Non_Motorized_Feature/FeatureServer/0", "1=1"),
    "protected":  (f"{VCGI}/FS_VCGI_VT_Protected_Lands_Database_WM_v2/FeatureServer/0", "1=1"),
    "soils":      (f"{VCGI}/FS_VCGI_OPENDATA_Geologic_SO_poly_SP_v1/FeatureServer/0", "1=1"),
    "geonames":   (f"{VCGI}/FS_VCGI_OPENDATA_Basemap_GEONAME_point_SP_v1/FeatureServer/0", "1=1"),
    "bedrock":    (f"{ANR_GEO}/165", "1=1"),
    "faults":     (f"{ANR_GEO}/171", "1=1"),
    "outcrops":   (f"{ANR_GEO}/181", "1=1"),
    "sga1_reaches": (f"{ANR_WATER}/169", "1=1"),
    "sga1_breaks":  (f"{ANR_WATER}/171", "1=1"),
    "sga2_reaches": (f"{ANR_WATER}/170", "1=1"),
    "structures": (f"{VCGI}/FS_VCGI_OPENDATA_STRUCTURES_POLY_SP_v1/FeatureServer/0", "1=1"),  # E911 building footprints, all structures
    "parcels":    (f"{VCGI}/FS_VCGI_OPENDATA_Cadastral_VTPARCELS_poly_standardized_parcels_SP_v1/FeatureServer/0", "1=1"),
}
# Parcels owned by a town, village or city count as public land (Nic, 2026-12-03). Matches "TOWN OF X", "X TOWN OF",
# "CITY OF RUTLAND", "VILLAGE OF LUDLOW", a bare town name, and "<town> TOWN|CITY|VILLAGE [HALL|GARAGE|OFFICE|LAND|CEMETERY|FOREST]".
# Fire districts, school districts and businesses with a town name in them ("RUTLAND CITY RESCUE MISSION") do not count.
MUNI_OF_PAT = r"\b(?:TOWN|VILLAGE|CITY)\s+OF\b"
MUNI_SUFFIX = r"(?:\s+(?:TOWN|CITY|VILLAGE)(?:\s+(?:HALL|GARAGE|OFFICE|LAND|CEMETERY|FOREST))?)?"
LAYER_FIELDS = {  # layers that need (or should only get) specific fields instead of '*'
    "sga1_breaks": "RchID,StreamName,GradeControl",   # ANR MapServer/171 fails on outFields=*
    "parcels": "SPAN,OWNER1,OWNER2,ACRESGL",
    "structures": "SITETYPE,PRIMARYADD",          # owner names only; no mailing addresses or values
}
# Owner names go to site/owners.json only (local review). Leave that file out of any public push (see CLAUDE.md).

# ---- detection thresholds (pilot-calibrated) ----
MIN_AREA_M2 = 100_000         # stream network: >= 0.1 km2 contributing area
FEATURE_MIN_AREA_KM2 = 0.15   # candidates need at least this much drainage
FALLS = dict(steep_join=0.15, min_sharp_10m=3.0, min_height=4.0, cascade_len=120)
GORGE = dict(smooth_cells=10, seed_inc25=7, seed_wall=38, grow_inc25=5, grow_wall=30,
             min_seed_m=40, min_len_m=60, slot_inc10=5)
# Slot canyon = a tight notch at the very bottom of the channel (Nic, 2026-12-03: "the tightness at the very bottom being almost
# 90 degree walls and taller than 6'"). The `notch` step measures lidar cross-sections every 4 m along every candidate; a slot
# canyon has a run of at least min_run_m where the notch is at most w18 m wide 1.8 m (6 ft) above the bed and at most w3 m wide
# 3 m above it. Finel Hollow Brook's slot reads 3 to 4.3 m and 4 to 7.5 m over about 36 m. Lidar can't see into slots under
# about 2 m wide or under overhangs, so the tightest slots read wider than they are.
NOTCH = dict(w18=4.5, w3=6.0, min_run_m=8, step_m=4.0, fine_step_m=2.0,
             tight_win_m=30, slot_w30=6.3, tight_lo_w30=6.3, tight_hi_w30=5.0, tight_bonus=3.0, half_m=8.0, dx=0.25, bed_win_m=5.0,
             trace_half_m=10.0, trace_step_m=8.0, falls_reach_m=40, cascade_reach_max_m=200)
# Falls and cascades have no channel line, so the notch step traces one from the lidar: 8 m steps downhill and uphill
# from the point, each to the lowest ground in the arc ahead. One station that misses the test inside a run is bridged.
# Gorge vs ravine for reaches without a notch. gorge_slot_m was the slot canyon rule from 2026-12-03 until the notch test
# replaced it: at least 30 m of sections 5 m deep within 10 m of the channel. Those reaches are steep-sided gorges.
CLASSES = dict(gorge_slot_m=30, gorge_wall=40, gorge_slot_frac=0.25)

# ---- flagging ----
ROAD_CROSS_M = 25
ROAD_ALONG_M = 25           # was 40; two real gorges Nic knows (East Poultney, Finel Hollow Brook slot) sat 26 and 37 m from a road (2026-12-03)
RAIL_M = 30
RAIL_TRAIL_PAT = r"\brail(?:road)?\b|\brail[- ]?trail|D\s*(?:&|and)\s*H\b"  # word-bounded: plain "rail" matches inside "Trail"
STRAIGHT_BEND = 0.045

# ---- flow estimates ----
# Monthly flow at each candidate = its drainage area x the flow per square mile at nearby USGS stream gauges (daily statistics,
# averaged by month; inverse-distance weighted over the nearest GAUGE_N). Gauges need GAUGE_MIN_YEARS of record. La Chute is
# the outlet of Lake George, and East Creek at Rutland sits below Chittenden Reservoir (summer flow twice its neighbors'), so
# their flow is set by the lake or dam rather than by their own drainage.
GAUGE_BBOX = (-73.6, 42.6, -71.3, 45.1) if STATE else (-73.45, 43.15, -72.65, 43.95)
GAUGE_SKIP = ("04279000", "04279001", "04281500")
GAUGE_MIN_YEARS = 10
GAUGE_N = 3

# Big-river pass (run.py rivers). The tile detector misses falls on big rivers behind dams (Sutherland, Carver, Center
# Rutland): the flat pool above a dam breaks the flow routing. This walks the mapped VHD rivers instead, takes the lowest
# lidar point within `half` m every `step` m, keeps a running minimum downstream, and flags runs where the bed drops at
# least `slope` over `win` m. Kept when the run drops `min_h` m with `min_sharp` m in its steepest 10 m.
RIVERS = dict(scan_order=3, min_order=4, pond_order=3, step=3.0, half=15.0, dx=1.5, win=21.0, slope=0.15, min_h=4.0, min_sharp=2.0,
              gap_m=30.0, cascade_m=120.0, merge_m=120.0, line_m=100.0, same_m=100.0, on_river_m=20.0)

# falls score multiplier, so falls and gorges share one scale (step_score)
FALLS_K = 2.1

# water factor exponent in the falls score: (drainage area / 10 km2) ** FALLS_WATER_EXP, clipped to 0.4-1.8
FALLS_WATER_EXP = 0.35  # 0.25 before; 0.35 lifted 5 guidebook falls (Upper Mill Brook 245 -> 119) and dropped 3 seasonal ones
# map shortlist for falls and cascades: drainage >= area km2 and height_m * sqrt(min(area_km2, 50)) >= vis.
# Set 2026-12-03 so every guidebook falls the lidar found stays in (smallest: Gully Brook upper 4.3 m on 4.2 km2,
# Branch Brook 11.6 m on 0.69 km2); about 370 of 2,648 falls and cascades pass before the flag filter
SHORTLIST = dict(area=0.6, vis=8)
# "slope or road embankment?" flag: tile falls cut less than EMBANK_INC25 m below the bank, within EMBANK_ROAD_M of a road
EMBANK_INC25 = 1.0
EMBANK_ROAD_M = 50
# traced falls lines stop upstream where the flow falls below LINE_KEEP x the flow at the falls
LINE_KEEP = 0.4

# one feature per stretch (step_score): footprint radius for falls and cascades (at least, else half their length) and
# buffer around reach lines; overlapping footprints merge into the highest score
DEDUPE_FALLS_M = 30
DEDUPE_REACH_M = 20
