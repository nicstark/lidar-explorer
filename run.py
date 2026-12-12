"""Rutland County falls and gorge finder.

    python run.py all            # everything, resumable (re-running skips finished tiles)
    python run.py fetch          # reference layers (county-wide)
    python run.py coarse         # 10 m county DEM + true drainage area
    python run.py tiles [--only r_c ...] [--keep-dem]
    python run.py merge | notch | score | known | site
    python run.py test           # two tiles around Gully Brook, for a quick check
    add --region vermont to any step for the statewide run (own work_vt/, out_vt/, site_vt/)
"""
import argparse, json, os, re, shutil, sys, time
# --region must reach config before it is imported (it picks the work/out/site folders)
if "--region" in sys.argv: os.environ["LIDAR_REGION"] = sys.argv[sys.argv.index("--region") + 1]
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from shapely import wkt
from shapely.geometry import box, Point
import config as C
import lib

VEC = C.WORK / "vec"; TILES = C.WORK / "tiles"
for d in (C.WORK, VEC, TILES, C.OUT, C.SITE): d.mkdir(parents=True, exist_ok=True)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


def municipal_parcels():
    """Parcels owned by a town, village or city (see config.MUNI_*), with NAME = the owner as written. Empty without parcels."""
    import re
    f = VEC / "parcels.gpkg"
    if not f.exists(): return gpd.GeoDataFrame({"NAME": []}, geometry=[], crs=C.CRS)
    P = gpd.read_file(f); P["geometry"] = P.geometry.make_valid()
    towns = sorted({str(t).upper() for t in vec("towns").TOWNNAME if isinstance(t, str) and t.strip()}, key=len, reverse=True)
    whole = re.compile(rf"\s*(?:{'|'.join(map(re.escape, towns))}){C.MUNI_SUFFIX}\s*")
    o1 = P.OWNER1.fillna("").str.upper().str.strip(); o2 = P.OWNER2.fillna("").str.upper().str.strip()
    is_m = (o1.str.contains(C.MUNI_OF_PAT) | o2.str.contains(C.MUNI_OF_PAT)) | o1.map(lambda s: bool(whole.fullmatch(s)) if s else False)
    M = P[is_m].copy(); M["NAME"] = (P.OWNER1[is_m].str.strip().str.title() + " (town parcel)")
    return M[["NAME", "geometry"]]


def bedrock_units():
    """Unit descriptions for the 1:100k bedrock map codes (ANR table 190: formation, member, rock types, age), cached."""
    f = VEC / "bedrock_units.csv"
    if not f.exists():
        rows, off = [], 0
        while True:
            j = lib._get(f"{C.ANR_GEO}/190/query", dict(where="1=1", outFields="*", returnGeometry="false", f="json",
                                                        resultOffset=off, resultRecordCount=1000)).json()
            rows += [x["attributes"] for x in j.get("features", [])]; off += 1000
            if not j.get("exceededTransferLimit") and len(j.get("features", [])) < 1000: break
        pd.DataFrame(rows).to_csv(f, index=False)
    return pd.read_csv(f).drop_duplicates("CODE").set_index("CODE")


# plain-language notes on how each rock type tends to behave in a stream bed (general geology, keyed on ROCKTYPE1)
ROCK_NOTES = [
    (r"slate|phyllite|shale", "Soft, platy rock that splits along thin layers. Streams cut down into it quickly, often as narrow notches and slots."),
    (r"quartzite", "Very hard and resistant. Tends to hold up ledges and the lips of falls while softer rock around it wears away."),
    (r"marble|limestone|dolostone|carbonate", "Dissolves slowly in water. Look for potholes, smoothed channels, sinking streams and small solution caves."),
    (r"schist", "Layered, moderately hard metamorphic rock. Often makes ledgy, stair-step cascades."),
    (r"gneiss|granite|granulite|amphibolite|metaplutonic|greenstone|metabasalt", "Hard, massive crystalline rock. Streams tend to drop over resistant ledges; long gorges are less common."),
    (r"conglomerate|sandstone|graywacke|wacke|arkose", "Hard sedimentary rock that breaks into blocks; can form ledges and boulder-choked channels."),
]


def vec(name):
    g = gpd.read_file(VEC / f"{name}.gpkg")
    if name == "sga1_breaks" and "GradeControl" in g:  # ANR pads some values ("Ledge  ")
        g["GradeControl"] = g["GradeControl"].str.strip()
    return g


def county():
    return vec("county").geometry.union_all()


# ------------------------------------------------------------------ fetch
def step_fetch(force=False):
    url, where = C.LAYERS["county"]
    if force or not (VEC / "county.gpkg").exists():
        lib.fetch_layer(url, VEC / "county.gpkg", where)
    bb = tuple(np.round(county().buffer(2000).bounds))
    for name, (url, where) in C.LAYERS.items():
        f = VEC / f"{name}.gpkg"
        if name == "county" or (f.exists() and not force): continue
        log("fetch", name)
        try:
            g = lib.fetch_layer(url, f, where, bbox=bb, fields=C.LAYER_FIELDS.get(name, "*"))
            log("  ", name, len(g))
        except Exception as e:
            log("  FAILED", name, e)


# ------------------------------------------------------------------ coarse drainage area
def step_coarse(bbox=None):
    f = C.WORK / "coarse_area_km2.tif"; fb = C.WORK / "coarse_area_burned_km2.tif"
    if f.exists() and fb.exists(): return
    x0, y0, x1, y1 = np.round(bbox if bbox else county().buffer(3000).bounds, -1)
    dem = C.WORK / "coarse_dem.tif"
    if not dem.exists():
        log("coarse DEM", (x1 - x0) / 1000, "x", (y1 - y0) / 1000, "km")
        lib.fetch_dem(x0, y0, x1, y1, C.COARSE_RES, dem)
    with rasterio.open(dem) as s:
        z = s.read(1); T = s.transform; prof = s.profile
    prof.update(dtype="float32", nodata=None)
    def write(path, zz):
        _, acc = lib.flow_accum(zz, T)
        with rasterio.open(path, "w", **prof) as d:
            d.write((acc * C.COARSE_RES ** 2 / 1e6).astype("float32"), 1)
    if not f.exists(): write(f, z); log("coarse area done")
    if not fb.exists():
        # Burn the mapped (VHD) streams in, so rivers follow their mapped channel where a bridge deck, dam or
        # flat pond in the bare-earth DEM sends 10 m routing elsewhere (e.g. Poultney River at East Poultney).
        from rasterio.features import rasterize
        S = vec("streams"); S = S[S.FTYPE.isin(C.BURN_FTYPES)]
        m = rasterize(((g, 1) for g in S.to_crs(C.CRS).geometry if g is not None), out_shape=z.shape, transform=T, fill=0, dtype="uint8")
        write(fb, np.where(m == 1, z - C.BURN_DEPTH_M, z)); log("burned coarse area done,", int(m.sum()), "stream cells burned")


# ------------------------------------------------------------------ tiles
def grid():
    cty = county(); x0, y0, x1, y1 = cty.bounds
    x0 = np.floor(x0 / C.TILE_M) * C.TILE_M; y0 = np.floor(y0 / C.TILE_M) * C.TILE_M
    out = []
    for r, y in enumerate(np.arange(y0, y1, C.TILE_M)):
        for c, x in enumerate(np.arange(x0, x1, C.TILE_M)):
            core = box(x, y, x + C.TILE_M, y + C.TILE_M)
            if core.intersects(cty): out.append((f"{r:02d}_{c:02d}", core))
    return out


def run_tile(tid, core, roads, keep_dem=False):
    d = TILES / tid; d.mkdir(exist_ok=True)
    if (d / "done").exists(): return
    t = time.time()
    x0, y0, x1, y1 = core.buffer(C.BUFFER_M, join_style=2).bounds
    dem = d / "dem1m.tif"
    if not dem.exists(): lib.fetch_dem(x0, y0, x1, y1, C.DEM_RES, dem)
    P, rcv, step = lib.hydro(dem)
    cand = lib.detect(P, rcv, step, roads)
    if len(cand):
        cand = cand[cand.within(core)].copy(); cand["tile"] = tid
    cand.to_file(d / "candidates.gpkg", driver="GPKG")
    P[(P.drop10 >= 1.5) | (P.inc25 >= 5)].to_file(d / "streampts_slim.gpkg", driver="GPKG")  # for guidebook-falls snapping
    if not keep_dem: dem.unlink()
    (d / "done").write_text(f"{len(cand)} candidates in {time.time() - t:.0f}s")
    log("tile", tid, (d / "done").read_text())


def step_tiles(only=None, keep_dem=False):
    roads = pd.concat([vec("roads_pub"), vec("roads_priv")]).geometry.union_all()
    tiles = grid()
    if only: tiles = [t for t in tiles if t[0] in only]
    log(len(tiles), "tiles")
    for i, (tid, core) in enumerate(tiles):
        try:
            run_tile(tid, core, roads, keep_dem)
        except Exception as e:
            log("TILE FAILED", tid, repr(e))
        log(f"progress {i + 1}/{len(tiles)}")


# ------------------------------------------------------------------ merge
def step_merge():
    parts = [gpd.read_file(f) for f in sorted(TILES.glob("*/candidates.gpkg"))]
    parts = [p for p in parts if len(p)]
    M = pd.concat(parts, ignore_index=True)
    M = gpd.GeoDataFrame(M, geometry="geometry", crs=C.CRS)
    M = M[M.within(county().buffer(200))].reset_index(drop=True)
    # de-duplicate gorges that cross tile edges (found from both sides)
    isg = M.kind == "gorge"; drop = set()
    lines = {i: wkt.loads(M.at[i, "line"]) for i in M.index[isg]}
    ids = sorted(lines, key=lambda i: -M.at[i, "length_m"])
    for a_i, a in enumerate(ids):
        if a in drop: continue
        A = lines[a].buffer(6)
        for b in ids[a_i + 1:]:
            if b in drop or M.at[a, "tile"] == M.at[b, "tile"]: continue
            pts = list(lines[b].geoms); share = np.mean([A.contains(p) for p in pts])
            if share > .3: drop.add(b)
    falls = M.index[~isg]
    for i in falls:
        if i in drop: continue
        near = M.loc[falls][(M.loc[falls].distance(M.geometry[i]) < 20) & (M.loc[falls].index != i)]
        for j in near.index:
            if M.at[j, "tile"] != M.at[i, "tile"] and M.at[j, "height_m"] <= M.at[i, "height_m"]: drop.add(j)
    M = M.drop(index=list(drop)).reset_index(drop=True)
    M.to_file(C.OUT / "candidates_raw.gpkg", driver="GPKG")
    log("merged", len(M), "candidates;", len(drop), "edge duplicates removed")


# ------------------------------------------------------------------ score + enrich
def read_reviews():
    from pyproj import Transformer
    t = Transformer.from_crs(4326, C.CRS, always_xy=True); out = []
    for f in sorted((C.ROOT / "reviews").glob("*.txt")):
        for ln in open(f):
            x = [s.strip() for s in ln.split("|")]
            if len(x) >= 7 and "," in x[6] and "," not in x[5]: x = x[:1] + x[2:]  # newer exports carry an id column after rank
            if len(x) < 6 or "," not in x[5] or x[0] == "rank": continue
            la, lo = map(float, x[5].split(","))
            out.append(dict(kind=x[1], v=x[3], what=x[4], note=x[6] if len(x) > 6 else "", pt=Point(*t.transform(lo, la))))
    return out


def gauge_yields():
    """USGS stream gauges around the county with their flow per square mile by month: median (p50), dry-year (p20) and
    wet-year (p80) daily flow, averaged over the days of each month. Cached in work/usgs/gauges.csv."""
    import io, requests
    f = C.WORK / "usgs" / "gauges.csv"
    if f.exists(): return pd.read_csv(f, dtype={"site": str})
    f.parent.mkdir(exist_ok=True)
    rdb = lambda t: pd.read_csv(io.StringIO(chr(10).join(l for l in t.splitlines() if not l.startswith("#"))), sep=chr(9), dtype=str).iloc[1:]
    W = "https://waterservices.usgs.gov/nwis/"
    S = rdb(requests.get(W + "site/", params=dict(format="rdb", bBox=",".join(map(str, C.GAUGE_BBOX)), parameterCd="00060", siteType="ST",
                                                    siteOutput="expanded", hasDataTypeCd="dv"), timeout=60).text)
    S = S[~S.site_no.isin(C.GAUGE_SKIP) & S.drain_area_va.notna()]
    rows = []
    for k in range(0, len(S), 10):  # the stats service takes 10 sites per request
        T = rdb(requests.get(W + "stat/", params=dict(format="rdb", sites=",".join(S.site_no.iloc[k:k + 10]), statReportType="daily",
                                                        statTypeCd="p20,p50,p80", parameterCd="00060"), timeout=120).text)
        for c in ("p20_va", "p50_va", "p80_va", "count_nu", "month_nu"): T[c] = pd.to_numeric(T[c], errors="coerce")
        for site, G in T.groupby("site_no"):
            if G.count_nu.median() < C.GAUGE_MIN_YEARS: continue
            m = G.groupby("month_nu")[["p20_va", "p50_va", "p80_va"]].mean()
            if len(m) < 12: continue
            s = S[S.site_no == site].iloc[0]; a = float(s.drain_area_va)
            rows.append(dict(site=site, name=s.station_nm.title().replace(", Vt", ", VT").replace(" Ny", " NY"), lat=float(s.dec_lat_va),
                             lon=float(s.dec_long_va), area_mi2=a, years=int(G.count_nu.median()),
                             **{f"{q}_{mo:02d}": round(m.loc[mo, f"{q}_va"] / a, 4) for q in ("p20", "p50", "p80") for mo in range(1, 13)}))
    G = pd.DataFrame(rows); G.to_csv(f, index=False); log("USGS gauges used for flow:", len(G)); return G


def flow_gauges(M):
    """Nearest GAUGE_N gauges per candidate and their inverse-distance weights. The map multiplies the weighted flow per
    square mile (reference.json gauges) by the candidate's drainage area, so the monthly numbers aren't stored per candidate."""
    G = gauge_yields(); W = M.to_crs(4326).geometry
    gx = np.c_[G.lon.values * np.cos(np.radians(43.6)), G.lat.values]; idx, wts = [], []
    for g in W:
        d = np.hypot(*(gx - [g.x * np.cos(np.radians(43.6)), g.y]).T) * 111.0; k = np.argsort(d)[:C.GAUGE_N]
        w = 1 / np.maximum(d[k], 1.0) ** 2; w /= w.sum()
        idx.append(",".join(map(str, k))); wts.append(",".join(f"{v:.2f}" for v in w))
    return idx, wts


def stable_ids(M, tol=20.0):
    """IDs that survive reranking and reruns: work/ids.csv keeps every id ever given and its location. A candidate takes the
    id of the nearest unused one within `tol` m; the rest get new numbers in rank order. Ids are never reused.
    The first run numbers them by rank."""
    from scipy.spatial import cKDTree
    f = C.WORK / "ids.csv"
    I = pd.read_csv(f) if f.exists() else pd.DataFrame({"id": pd.Series(dtype=int), "x": [], "y": []})
    xy = np.c_[M.geometry.x, M.geometry.y]; ids = np.full(len(M), -1)
    if len(I):
        d, j = cKDTree(I[["x", "y"]].values).query(xy, k=4, distance_upper_bound=tol)
        used = set()
        for k in np.argsort(d[:, 0]):  # closest matches first
            for dd, jj in zip(d[k], j[k]):
                if np.isinf(dd): break
                if jj not in used: used.add(jj); ids[k] = int(I.id.iloc[jj]); break
    nxt = int(I.id.max()) + 1 if len(I) else 1; new = []
    for k in range(len(M)):  # M is in rank order
        if ids[k] < 0: ids[k] = nxt; new.append(dict(id=nxt, x=round(xy[k, 0], 1), y=round(xy[k, 1], 1))); nxt += 1
    if new: pd.concat([I, pd.DataFrame(new)], ignore_index=True).to_csv(f, index=False)
    log("ids:", len(M) - len(new), "kept,", len(new), "new"); return ids


def step_score():
    M = gpd.read_file(C.OUT / "candidates_raw.gpkg")
    # Tiles run 1 km past the county line, and the Vermont lidar stops at the New York line: the cliff where it ends read
    # as 100+ m "falls" (Nic, 2026-12-03, #107). Those all sit 90 m or more into New York. Where the Poultney River is the
    # state line, real features sit just over it, so anything within 75 m of the county stays.
    cty = county(); inside = M.within(cty) | (M.distance(cty) <= 75); log("outside the county, dropped:", int((~inside).sum()))
    M = M[inside].reset_index(drop=True)
    # big-river pass (step_rivers): add its falls, and drop tile falls on the same river stretch (seen poorly there)
    BR = big_rivers().geometry.union_all(); rf = C.OUT / "river_falls.gpkg"
    if rf.exists():
        RF = gpd.read_file(rf); RF = RF[RF.within(cty) | (RF.distance(cty) <= 75)]
        if len(RF):
            hit = RF.geometry.union_all()
            SS = vec("streams"); SL = SS[(SS.STREAM_ORDER >= C.RIVERS["scan_order"]) & SS.FTYPE.isin(["StreamRiver", "ArtificialPath"])].geometry.union_all()
            same = M.kind.isin(["falls", "cascade reach"]) & (M.tile != "river") & (M.distance(hit) <= C.RIVERS["same_m"]) & (M.distance(SL) <= C.RIVERS["on_river_m"])
            log("river falls added:", len(RF), "; tile falls they replace:", int(same.sum()))
            M = pd.concat([M[~same], RF], ignore_index=True)
    else:
        log("no out/river_falls.gpkg yet: run `python run.py rivers` for falls on the big rivers")
    geoms = gpd.GeoSeries([wkt.loads(l) if isinstance(l, str) and l else g for l, g in zip(M.line, M.geometry)], crs=C.CRS)
    isfall = M.kind.isin(["falls", "cascade reach"])

    # true drainage area from the county-wide 10 m routing (tiles undercount rivers entering from outside)
    # Both the plain and the stream-burned rasters are read; the larger wins, so burning can only fix an undercount.
    for ca in (C.WORK / "coarse_area_km2.tif", C.WORK / "coarse_area_burned_km2.tif"):
        if not ca.exists(): continue
        with rasterio.open(ca) as s:
            a = s.read(1); T = s.transform
            def amax(g, buf):
                # ~T maps (x, y) to (col, row); index the array as [row, col]. (It was transposed before 2026-12-03,
                # so this lookup read an unrelated spot and features kept their tile-only area.)
                x0, y0, x1, y1 = g.buffer(buf).bounds
                col0, row0 = ~T * (x0, y1); col1, row1 = ~T * (x1, y0)
                row0, col0 = int(max(row0, 0)), int(max(col0, 0))
                w = a[row0:int(row1) + 1, col0:int(col1) + 1]
                return float(w.max()) if w.size else np.nan
            # 25 m reaches across the offset between the 10 m and lidar channels, but beside a big river it also picks up
            # the river: a side-stream falls got the river's area (#112: 0.2 km2 stream, 66 km2). So 25 m only within 25 m
            # of a big river line, 10 m elsewhere.
            # Falls on the big rivers come from the big-river pass with their own area. A tile falls within 25 m of a big
            # river that the river pass didn't find is a drop down the bank or a side stream (#164: 22 m up the Neshobe
            # valley wall, a 0.4 km2 gully; #1925: road fill above the Mill River), so it keeps its tile area.
            bank = isfall & (M.tile != "river") & (geoms.distance(BR) <= 25)
            M["area_km2"] = np.where(bank, M.area_km2, np.fmax(M.area_km2, [amax(g, 25 if nr else 10) for g, nr in zip(geoms, geoms.distance(BR) <= 25)])).round(2)

    # channel form classes. Slot canyon = a tight bottom notch (see config.NOTCH), for any kind, falls and cascades included;
    # other reaches are gorge or ravine.
    Cc = C.CLASSES; g_ = ~isfall
    M["slot_m"] = (M.slot_frac.fillna(0) * M.length_m).round()  # total length of deep sections (5 m deep within 10 m)
    M.loc[g_, "kind"] = np.where((M.slot_m >= Cc["gorge_slot_m"]) | (M.wall_deg >= Cc["gorge_wall"]) | (M.slot_frac >= Cc["gorge_slot_frac"]),
                                 "gorge", "ravine")[g_.values]
    nf = C.WORK / "notch.csv"
    if nf.exists():
        N = pd.read_csv(nf).drop_duplicates("key").set_index("key")
        key = [nkey(g) for g in M.geometry]
        for c in ("notch_m", "notch_w18", "notch_w3", "notch_wall", "notch_lat", "notch_lon"): M[c] = [N[c].get(k, np.nan) for k in key]
        T30 = tight_width(); M["notch_w30"] = [T30.get(k, np.nan) for k in key]
        M["was_kind"] = M.kind
        # slot canyon = the tightest 30 m of channel has a median width of slot_w30 m or less 3 m above the bed (Nic,
        # 2026-12-03: ID 182 "defines the category"). Before: 8 m of consecutive sections under the width limits, which
        # a single wider section broke and which counted a short pinch in a long gorge the same as a real slot.
        M.loc[M.notch_w30 <= C.NOTCH["slot_w30"], "kind"] = "slot canyon"
    else:
        log("no work/notch.csv yet: run `python run.py notch` for slot canyons"); M["notch_m"] = np.nan; M["notch_w30"] = np.nan

    # flags
    roads = pd.concat([vec("roads_pub"), vec("roads_priv")]).geometry.union_all()
    # rail lines plus rail trails only (old rail beds cut like gorges). Hiking trails are not rail: counting every trail
    # flagged falls that have trail access, e.g. Thundering Brook Falls beside the AT. In VCGI's layer only the D&H qualifies.
    tr = vec("trails"); is_rt = (tr.TRAILNAME.str.contains(C.RAIL_TRAIL_PAT, case=False, na=False)
                                 | tr.TRAILSYSTE.str.contains(C.RAIL_TRAIL_PAT, case=False, na=False))
    rail = pd.concat([vec("rail"), tr[is_rt]]).geometry.union_all()
    M["rail_m"] = geoms.distance(rail).round()
    M["road_med"] = [float(np.median([p.distance(roads) for p in g.geoms])) if g.geom_type == "MultiPoint" else np.nan for g in geoms]
    def bend(g):
        if g.geom_type != "MultiPoint": return np.nan
        p = np.array([(q.x, q.y) for q in g.geoms]); p = p - p.mean(0)
        ev = np.sort(np.linalg.eigvalsh(np.cov(p.T))); return float(np.sqrt(ev[0] / ev[1]))
    M["bend"] = [bend(g) for g in geoms]
    # a bridge over a big river at a falls is the usual mill-town layout (Center Rutland), so no road flag on river-pass falls
    # (and the same for a rail bridge: Center Rutland has a truss bridge over the falls)
    big = (M.tile == "river") & (geoms.distance(BR) <= 25)
    # C. a tile falls with no channel cut below its banks (under 1 m at 25 m) close to a road is usually a slope or road
    # embankment the routing ran down (Nic's reviews, 2026-12-03: every falls marked false matched, #164, 223, 313, 1888, 2770)
    emb = isfall & (M.tile != "river") & (M.inc25 < C.EMBANK_INC25) & (M.road_m < C.EMBANK_ROAD_M)
    M["flag"] = np.select([isfall & (M.road_m < C.ROAD_CROSS_M) & ~big, M.pit, (M.rail_m < C.RAIL_M) & ~big, M.road_med < C.ROAD_ALONG_M, emb],
                          ["road crossing", "pit / quarry?", "rail line or rail trail", "runs along a road", "slope or road embankment?"], "")
    M["note"] = np.where((M.bend < C.STRAIGHT_BEND) & (M.length_m >= 100), "Unusually straight: could be a cut or ditch", "")

    # flow class + score
    M["src"] = np.where(M.tile == "river", "river", "")
    M["flow"] = np.select([M.area_km2 >= 1, M.area_km2 >= .3], ["year-round likely", "seasonal"], "wet-weather only")
    try:
        M["qg"], M["qw"] = flow_gauges(M)
    except Exception as e:
        log("flow estimates unavailable:", e)
    # falls: drop and water (guidebook review, 2026-12-03). Half the drop (capped at 40 m) plus the steepest 10 m (capped at
    # 15 m), times a water factor (drainage area / 10 km2)^FALLS_WATER_EXP between 0.4 and 1.8, times FALLS_K to put falls on the
    # gorge scale: the known great falls (Carver, Sutherland, Thundering Brook) should sit among the top gorges. Before:
    # 0.3 x drop + 1.2 x steepest 10 m with a 1 / 0.6 / 0.3 flow class weight, and no falls made the top 72.
    fs = (0.5 * M.height_m.clip(upper=40) + M.sharpest_10m.fillna(0).clip(upper=15)) * C.FALLS_K
    fw = np.clip((M.area_km2 / 10) ** C.FALLS_WATER_EXP, .4, 1.8)
    # gorges, ravines and reach slots: rank by how impressive the feature is (Nic, 2026-12-03): depth counts most
    # (depth^1.5), then wall steepness ((wall angle / 40)^2, angle capped at 60), then length ((length / 60)^0.3), plus up to
    # 30% for 150 m or more of deep sections. Water matters less for a gorge than for a falls: x1 / 0.8 / 0.6 by flow class.
    # Before: depth x sqrt(length / 60), with no wall term.
    gw = np.select([M.area_km2 >= 1, M.area_km2 >= .3], [1.0, .8], .6)
    # a falls inside the reach (any falls or cascade within 20 m of its line) adds up to 40% for a 15 m drop: a gorge with a
    # waterfall in it is the better visit (Upper Mill Brook Falls sits inside gorge #206)
    fpts = M[isfall]; M["falls_in"] = 0.0
    if len(fpts):
        for i in M.index[~isfall]:
            h_ = fpts.height_m[fpts.distance(geoms[i]) <= 20]
            if len(h_): M.at[i, "falls_in"] = float(h_.max())
    gs = (M.height_m ** 1.5 * (M.length_m / 60) ** .3 * (M.wall_deg.clip(upper=60) / 40) ** 2
          * (1 + .3 * (M.slot_m.fillna(0) / 150).clip(upper=1)) * gw * (1 + .4 * (M.falls_in / 15).clip(upper=1)))
    raw = pd.Series(np.where(isfall, fs * fw * np.where(M.inc25 >= 7, 1.3, 1.0), 0.3 * gs), index=M.index)
    # slots: the tighter the narrowest 30 m, the bigger the lift: x1 at tight_lo_w30 (6.3 m, the slot cutoff) up to x(1 + tight_bonus) at
    # tight_hi_w30 (5 m) and narrower. Before: a flat x1.3 for any slot.
    Nt = C.NOTCH; tf = 1 + Nt["tight_bonus"] * ((Nt["tight_lo_w30"] - M.notch_w30) / (Nt["tight_lo_w30"] - Nt["tight_hi_w30"])).clip(0, 1).fillna(0)
    raw[M.kind == "slot canyon"] *= tf[M.kind == "slot canyon"]
    M["score"] = raw.round(2)
    M.loc[M.flag != "", "score"] *= .3

    # one feature per stretch of stream (Nic, 2026-12-03: "multiple waterfalls on the same stretch"). Footprints: a falls or
    # cascade covers half its length (at least 30 m) around its point, a reach its line plus 20 m. Where footprints overlap,
    # the highest score keeps the spot and lists what it absorbed. A gorge keeps its falls-inside bonus.
    fp = gpd.GeoSeries([g.buffer(max(float(l) / 2, C.DEDUPE_FALLS_M)) if f else g.buffer(C.DEDUPE_REACH_M)
                        for g, l, f in zip(geoms, M.length_m.fillna(0), isfall)], crs=C.CRS)
    order = list(M.score.sort_values(ascending=False, kind="stable").index); pos = {i: n for n, i in enumerate(order)}
    from shapely.strtree import STRtree
    tree = STRtree(list(fp)); keep = []; kept = set(); absorbed = {}
    for i in order:
        # a falls absorbs a gorge or ravine only when it covers at least half of it (else a short falls at one end
        # would hide a long gorge); everything else merges on any overlap
        c = [int(j) for j in tree.query(fp[i], predicate="intersects") if int(j) in kept
             and (isfall[i] or not isfall[int(j)] or fp[i].intersection(fp[int(j)]).area >= .5 * fp[i].area)]
        if c: absorbed.setdefault(min(c, key=pos.get), []).append(i)
        else: keep.append(i); kept.add(i)
    lbl = lambda i: f"{M.kind[i]} {M.height_m[i]:.0f} m"
    M["absorbed"] = ["; ".join(lbl(j) for j in absorbed.get(i, [])) for i in M.index]
    from shapely.geometry import MultiPoint
    for i, js in absorbed.items():  # a kept reach draws the channel of the reaches it absorbed too
        ls = [M.line[k] for k in [i] + js if isinstance(M.line[k], str) and M.line[k]]
        if len(ls) > 1 and isinstance(M.line[i], str) and M.line[i]:
            M.at[i, "line"] = MultiPoint([p for l in ls for p in wkt.loads(l).geoms]).wkt
    log("overlapping features merged:", len(M) - len(keep), "of", len(M))
    M = M.loc[sorted(keep)].reset_index(drop=True); geoms = geoms.loc[sorted(keep)].reset_index(drop=True); isfall = isfall.loc[sorted(keep)].reset_index(drop=True)

    # access
    prot = vec("protected"); pub = prot[prot.PUBACCESS.astype(str).isin(["1", "1.0"])][["NAME", "geometry"]]
    muni = municipal_parcels(); log("town, village and city parcels counted as public:", len(muni))
    pub = pd.concat([pub, muni.to_crs(pub.crs)], ignore_index=True)  # protected lands first, so their name wins on overlap
    first = lambda d: d.sort_values("index_right", kind="stable").pipe(lambda d: d[~d.index.duplicated()]).sort_index()
    j = first(gpd.sjoin(M[["geometry"]], pub, how="left", predicate="within"))
    nb = first(gpd.sjoin(gpd.GeoDataFrame(geometry=M.buffer(100), crs=C.CRS), pub, how="left", predicate="intersects"))
    M["land"] = j.NAME.fillna(nb.NAME).fillna("")
    M["access"] = np.select([j.NAME.notna(), nb.NAME.notna()], ["Public land", "Edge of public land: check boundary"], "Private: unposted custom applies")
    M["town"] = gpd.sjoin(M[["geometry"]], vec("towns")[["TOWNNAMEMC", "geometry"]], how="left", predicate="within").groupby(level=0).TOWNNAMEMC.first().fillna("")
    # stream name for the card header: nearest named VHD stream within 60 m
    St = vec("streams"); St = St[St.GNIS_NAME.fillna("").str.strip() != ""][["GNIS_NAME", "geometry"]]
    js = gpd.sjoin_nearest(M[["geometry"]], St, how="left", max_distance=60); js = js[~js.index.duplicated()]
    M["stream"] = js.GNIS_NAME.fillna("").str.strip()
    M.loc[M.stream == "", "stream"] = tributary_names(M.geometry[M.stream == ""])
    if (M.town == "").any():  # just over the state line (Carver Falls): nearest town
        Tw = vec("towns"); e = M.town == ""
        M.loc[e, "town"] = [Tw.TOWNNAMEMC.iloc[int(Tw.distance(g).argmin())] for g in M.geometry[e]]

    # geology and soils
    So = vec("soils")
    def soil(g):
        h = So.iloc[list(So.sindex.query(g.buffer(10), predicate="intersects"))]
        return (float(h.ROCKSHALLO.min()), h.loc[h.ROCKSHALLO.idxmin(), "MUNAME"].split(",")[0]) if len(h) else (np.nan, "")
    M["rock_in"], M["soil"] = zip(*[soil(g) for g in geoms])
    Bd = vec("bedrock")
    jb = gpd.sjoin(M[["geometry"]], Bd[["CODE", "geometry"]], how="left", predicate="within"); jb = jb[~jb.index.duplicated()]
    M["rock_unit"] = jb.CODE.fillna("")
    F = vec("faults"); flt = F[F.TYPE.str.contains("thrust|fault", case=False, na=False)].geometry.union_all()
    M["fault_m"] = geoms.distance(flt).round()
    O = vec("outcrops"); M["outcrops_100m"] = [len(O.sindex.query(g.buffer(100), predicate="intersects")) for g in geoms]

    # DEC stream geomorphic assessment
    L1 = sga1()
    L2 = vec("sga2_reaches")
    try:
        segs = fetch_sga_segments(); L2 = L2.merge(segs, on="SGAT_ID", how="left")
    except Exception as e:
        log("SGA segment attributes unavailable:", e); L2["InRockGorge"] = None
    sg = []
    for g in geoms:
        o = dict(sga_reach="", sga_stream="", sga_grade="", sga_gorge="", sga_bed="", sga_note="")
        h = L1.iloc[list(L1.sindex.query(g.buffer(40), predicate="intersects"))]
        if len(h):
            r = h.iloc[0]; o.update(sga_reach="" if pd.isna(r.RchID) else r.RchID, sga_stream="" if pd.isna(r.StreamName) else r.StreamName,
                                    sga_grade=r.GradeControl if r.GradeControl not in ("None", "No Data") else "")
        h = L2.iloc[list(L2.sindex.query(g.buffer(40), predicate="intersects"))]
        h = h[h.InRockGorge.notna()] if "InRockGorge" in h else h.iloc[:0]
        if len(h):
            r = h.sort_values("InRockGorge", ascending=False).iloc[0]
            sv = lambda k: "" if pd.isna(r.get(k)) else str(r.get(k))
            o.update(sga_gorge=sv("InRockGorge"), sga_bed=sv("BedMaterial"), sga_note=sv("Comments")[:220])
        sg.append(o)
    M = pd.concat([M, pd.DataFrame(sg)], axis=1)

    # Nic's reviews, carried by location
    R = read_reviews(); M["nic_v"] = ""; M["nic_what"] = ""; M["nic_note"] = ""
    for i, g in enumerate(geoms):
        hits = [r for r in R if g.distance(r["pt"]) < 25 and (("gorge" in r["kind"] or "canyon" in r["kind"] or "ravine" in r["kind"]) == (not isfall.iloc[i]))]
        if hits:
            vs = [h["v"] for h in hits]
            M.at[i, "nic_v"] = "real" if "real" in vs else vs[0]
            M.at[i, "nic_what"] = next((h["what"] for h in hits if h["what"]), "")
            M.at[i, "nic_note"] = next((h["note"] for h in hits if h["note"]), "")

    M = M.sort_values("score", ascending=False).reset_index(drop=True); M["rank"] = np.arange(1, len(M) + 1)
    M["id"] = stable_ids(M)
    M.to_file(C.OUT / "candidates.gpkg", driver="GPKG")
    M.drop(columns=["geometry", "line"]).assign(lat=M.to_crs(4326).geometry.y, lon=M.to_crs(4326).geometry.x).to_csv(C.OUT / "candidates.csv", index=False)
    rock_stats(M)
    names_check(M)
    log("scored", len(M), dict(M.kind.value_counts()))


def sga1():
    """DEC Phase 1 reaches with stream name and grade control from the reach-break points.
    RchID repeats across DEC projects (24 projects reuse M01, M02...), so a break only counts for a reach it touches."""
    L1 = vec("sga1_reaches"); B = vec("sga1_breaks")[["RchID", "StreamName", "GradeControl", "geometry"]]
    m = L1.reset_index().merge(B.rename(columns={"geometry": "bg"}), on="RchID", how="left")
    m["dm"] = [g.distance(b) if b is not None else np.inf for g, b in zip(m.geometry, m.bg)]
    m = m[m.dm <= 50].sort_values("dm").drop_duplicates("index").set_index("index")[["StreamName", "GradeControl"]]
    L1 = L1.join(m); L1["GradeControl"] = L1.GradeControl.fillna("").str.strip()
    return L1


def fetch_sga_segments():
    """Phase 2 segment attributes. This layer fails on outFields=*, so pull fields one at a time."""
    url = f"{C.ANR_WATER}/172/query"
    base = lib._get(url, dict(where="1=1", outFields="SGAT_ID", returnGeometry="false", f="json")).json()
    df = pd.DataFrame([f["attributes"] for f in base["features"]])
    for fld in ["InRockGorge", "BedMaterial", "Comments", "StreamType"]:
        j = lib._get(url, dict(where="1=1", outFields=f"SGAT_ID,{fld}", returnGeometry="false", f="json")).json()
        if "features" in j:
            df = df.merge(pd.DataFrame([f["attributes"] for f in j["features"]]).drop_duplicates("SGAT_ID"), on="SGAT_ID", how="left")
    return df.drop_duplicates("SGAT_ID")


def rock_stats(M):
    """Gorge reaches per 10 km of mapped stream, by bedrock unit."""
    S = vec("streams"); Bd = vec("bedrock")[["CODE", "geometry"]]
    cty = county()
    S = gpd.clip(S, cty); Bd = gpd.clip(Bd, cty)
    sl = gpd.overlay(S[["geometry"]], Bd, how="intersection", keep_geom_type=True)
    km = sl.assign(km=sl.length / 1000).groupby("CODE").km.sum()
    G = M[M.kind.isin(["slot canyon", "gorge", "ravine"])]
    n = G.groupby("rock_unit").size(); good = G[G.kind != "ravine"].groupby("rock_unit").size()
    T = pd.DataFrame({"stream_km": km.round(1), "gorge_reaches": n, "gorges_and_slots": good}).fillna(0)
    T["per_10km"] = (10 * T.gorges_and_slots / T.stream_km.replace(0, np.nan)).round(2)
    T = T[T.stream_km >= 5].sort_values("per_10km", ascending=False)
    T.to_csv(C.OUT / "rock_unit_stats.csv")
    log("rock units with most gorges per 10 km of stream:\n" + T.head(12).to_string())


def names_check(M):
    """Do GNIS falls / gorge / gulf names have a candidate nearby?"""
    G = vec("geonames")
    k = G[G.GNAME.str.contains(r"Falls\b|Gulf|Gorge|Glen\b|Flume|Chasm|Cascade", case=False, na=False) & ~G.GNTYPE.isin(["Populated Place", "Locale", "Reservoir", "Lake", "Stream"])]
    k = k[k.within(county().buffer(500))].copy()
    k["nearest_rank"] = [int(M.loc[M.distance(p).idxmin(), "rank"]) for p in k.geometry]
    k["nearest_m"] = [round(M.distance(p).min()) for p in k.geometry]
    k[["GNAME", "GNTYPE", "TOWNNAME", "nearest_rank", "nearest_m"]].to_csv(C.OUT / "named_features_check.csv", index=False)
    log("named features check:\n" + k[["GNAME", "GNTYPE", "TOWNNAME", "nearest_rank", "nearest_m"]].to_string(index=False))


# ------------------------------------------------------------------ guidebook falls
def step_known():
    """Place New England Waterfalls entries: stream + town -> biggest lidar drop on that stream in that town."""
    K = pd.read_csv(C.ROOT / "known_falls.csv").fillna("")
    S = vec("streams"); T = vec("towns"); M = gpd.read_file(C.OUT / "candidates.gpkg")
    pts = pd.concat([gpd.read_file(f) for f in TILES.glob("*/streampts_slim.gpkg")], ignore_index=True) if list(TILES.glob("*/streampts_slim.gpkg")) else None
    MG = gpd.GeoSeries([wkt.loads(l) if isinstance(l, str) and l else g for l, g in zip(M.line, M.geometry)], crs=C.CRS)  # gorges by their line
    out = []
    for r in K.itertuples():
        row = dict(name=r.name, town=r.town, stream=r.stream, url=r.url, how="", rank="", drop_m="", geometry=None)
        if r.lat and r.lon:
            row["geometry"] = gpd.GeoSeries([Point(float(r.lon), float(r.lat))], crs=4326).to_crs(C.CRS).iloc[0]; row["how"] = "given coordinates"
        elif r.stream:
            tw = T[T.TOWNNAMEMC.str.lower() == r.town.lower()].geometry.union_all() if r.town else county()
            st = S[(S.GNIS_NAME.fillna("").str.lower() == r.stream.lower())]
            st = st[st.intersects(tw)]
            if not len(st): row["how"] = "stream name not found in VHD for that town"
            if len(st):
                line = st.geometry.union_all().intersection(tw.buffer(300))
                c = M[M.kind.isin(["falls", "cascade reach"]) & (M.distance(line) < 60)]
                if len(c):
                    b = c.sort_values("height_m", ascending=False).iloc[0]
                    row.update(geometry=b.geometry, how="snapped to biggest detected drop on the stream", rank=int(b["rank"]), drop_m=b.height_m)
                elif pts is not None:
                    p = pts[pts.distance(line) < 60]
                    if len(p):
                        b = p.loc[p.drop10.idxmax()]
                        row.update(geometry=b.geometry, how="steepest lidar step on the stream (no detection)", drop_m=round(b.drop10, 1))
                if row["geometry"] is None and not row["how"]: row["how"] = "stream found, but no processed lidar tile covers it yet"
        if row["geometry"] is None:
            row["how"] = row["how"] or "not placed: needs stream name or coordinates"
        else:
            near = M[MG.distance(row["geometry"]) < 300]  # guidebook points sit at a viewpoint or the falls below a gorge, often 100-250 m off (Clarendon Gorge lower falls: 255 m)
            if len(near) and not row["rank"]: row["rank"] = int(near.sort_values("score", ascending=False).iloc[0]["rank"])
        out.append(row)
    G = gpd.GeoDataFrame(out, geometry="geometry", crs=C.CRS)
    G.to_file(C.OUT / "known_falls.gpkg", driver="GPKG")
    G.drop(columns="geometry").to_csv(C.OUT / "known_falls_check.csv", index=False)
    log("guidebook falls:\n" + G.drop(columns=["geometry", "url"]).to_string(index=False))


# ------------------------------------------------------------------ site
def write_owners(M):
    """Parcel owners per candidate, to site/owners.json (kept apart from candidates.json so a public push can leave it out).
    Streams often follow parcel lines and gorges cross several lots, so list every parcel within 15 m of the
    feature (its channel line when it has one), largest overlap first."""
    f = VEC / "parcels.gpkg"; out = C.SITE / "owners.json"
    if not f.exists():
        out.unlink(missing_ok=True); return
    P = gpd.read_file(f); P["geometry"] = P.geometry.make_valid()  # some town parcel maps have self-intersections
    geoms = [wkt.loads(ln) if isinstance(ln, str) and ln else g for ln, g in zip(M["line"], M.geometry)]
    F = gpd.GeoDataFrame({"rank": M["rank"].values}, geometry=gpd.GeoSeries(geoms, crs=C.CRS).buffer(15).values, crs=C.CRS)
    j = gpd.sjoin(F, P, how="inner", predicate="intersects")
    j["ov"] = [F.geometry.iloc[i].intersection(P.geometry.loc[p]).area for i, p in zip(j.index, j.index_right)]
    res = {}
    for rk, g in j.sort_values("ov", ascending=False).groupby("rank", sort=False):
        lst = []
        for r in g.itertuples():
            name = " & ".join(str(x).strip() for x in (r.OWNER1, r.OWNER2) if isinstance(x, str) and x.strip())
            if name and name not in [o["o"] for o in lst]:
                lst.append({"o": name, "span": r.SPAN or "", "ac": None if pd.isna(r.ACRESGL) else round(float(r.ACRESGL), 1)})
        res[int(rk)] = lst[:6]
    json.dump(res, open(out, "w"), separators=(",", ":"))
    log("owners for", len(res), "of", len(M), "candidates")


HOME_TYPES = {"Single Family Dwelling", "Seasonal Home", "Camp", "Mobile Home", "Multi-family Residence", "Multi-Family Complex",
              "Residential / Mixed Use", "Residential Farm", "Residential Other"}


def write_structures():
    """site/structures.json: every E911 footprint's center, area, type and a home flag, for the map's glow layer."""
    f = VEC / "structures.gpkg"; out = C.SITE / "structures.json"
    if not f.exists():
        out.unlink(missing_ok=True); return
    S = gpd.read_file(f); S = S[S.geometry.notna() & ~S.geometry.is_empty]
    area = S.geometry.area.round().astype(int).values
    ctr = S.geometry.representative_point().to_crs(4326)
    st = S.SITETYPE.fillna("Unknown").astype(str).str.strip()
    types = sorted(st.unique()); ti = {t: i for i, t in enumerate(types)}
    pts = [[round(p.y, 5), round(p.x, 5), int(a), ti[t], int(t in HOME_TYPES)] for p, a, t in zip(ctr, area, st)]
    json.dump({"types": types, "pts": pts}, open(out, "w"), separators=(",", ":"))
    log("structures for the glow layer:", len(pts), "homes:", sum(p[4] for p in pts))


def reach_lines(mp, gap=3.5, tol=1.0):
    """Channel cells of a gorge reach (an unordered MultiPoint, 2 m cells) as ordered lines: one per connected run of cells,
    following the longest path through each run, simplified to `tol` m. Returns a list of shapely LineStrings."""
    from scipy.sparse.csgraph import minimum_spanning_tree, connected_components, shortest_path
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from shapely.geometry import LineString
    xy = np.array([(p.x, p.y) for p in mp.geoms])
    if len(xy) < 2: return []
    pairs = cKDTree(xy).query_pairs(gap, output_type="ndarray")
    if not len(pairs): return []
    w = np.hypot(*(xy[pairs[:, 0]] - xy[pairs[:, 1]]).T)
    G = coo_matrix((w, (pairs[:, 0], pairs[:, 1])), shape=(len(xy),) * 2).tocsr()
    T = minimum_spanning_tree(G); T = T + T.T
    n, lab = connected_components(T, directed=False)
    out = []
    for c in range(n):
        idx = np.where(lab == c)[0]
        if len(idx) < 3: continue
        sub = T[idx][:, idx]
        d0 = shortest_path(sub, directed=False, indices=0); a = int(np.argmax(np.where(np.isinf(d0), -1, d0)))
        da, pred = shortest_path(sub, directed=False, indices=a, return_predecessors=True); b = int(np.argmax(np.where(np.isinf(da), -1, da)))
        path = [b]
        while path[-1] != a and pred[path[-1]] >= 0: path.append(int(pred[path[-1]]))
        if len(path) >= 2: out.append(LineString(xy[idx[path]]).simplify(tol))
    return out


# ------------------------------------------------------------------ notch (slot canyon test)
DEM_SAMPLES = "https://maps.vcgi.vermont.gov/arcgis/rest/services/EGC_services/IMG_VCGI_LIDARDEM_SP_NOCACHE_v1/ImageServer/getSamples"
nkey = lambda g: f"{g.x:.0f}_{g.y:.0f}"  # candidate key that survives rescoring (ranks change, locations don't)


def dem_samples(xy, session):
    """Lidar elevations at up to 1000 points (state plane meters) from VCGI's DEM image service; NaN where it fails."""
    for k in range(5):
        try:
            b = dict(geometry=json.dumps({"points": xy, "spatialReference": {"wkid": 32145}}), geometryType="esriGeometryMultipoint",
                     returnFirstValueOnly="true", outFields="", f="json")
            r = session.post(DEM_SAMPLES, data=b, timeout=90).json(); v = [np.nan] * len(xy)
            if r.get("error", {}).get("code") == 400: return v  # every point off the lidar (New York side): no retry
            for q in r["samples"]:
                try: v[q["locationId"]] = float(q["value"])  # "NoData" past the lidar edge (New York side)
                except (TypeError, ValueError): pass
            return v
        except Exception:
            time.sleep(2 + 3 * k)
    return [np.nan] * len(xy)


def notch_stations(line, step):
    """(dist, x, y, tx, ty) every `step` m; direction from a 10 m chord so a kink in the line doesn't skew the section"""
    c = np.array(line.coords); seg = np.hypot(*np.diff(c, axis=0).T); cum = np.r_[0, np.cumsum(seg)]; out = []
    for d in np.arange(0, cum[-1], step):
        i = min(np.searchsorted(cum, d, side="right") - 1, len(seg) - 1)
        a = np.interp(max(d - 5, 0), cum, c[:, 0]), np.interp(max(d - 5, 0), cum, c[:, 1])
        b = np.interp(min(d + 5, cum[-1]), cum, c[:, 0]), np.interp(min(d + 5, cum[-1]), cum, c[:, 1])
        t = np.array([b[0] - a[0], b[1] - a[1]]); t /= np.linalg.norm(t) or 1
        p = c[i] + (c[i + 1] - c[i]) / (seg[i] or 1) * (d - cum[i])
        out.append((d, p[0], p[1], t[0], t[1]))
    return out


def notch_section(z, offs, win):
    """Bed = lowest point within `win` m of the line; widths of the notch 1.0, 1.8 and 3 m above it; steeper and gentler
    wall angle over the bottom 1.8 m."""
    if np.isnan(z).mean() > .2: return None
    m = np.abs(offs) <= win; c = int(np.flatnonzero(m)[np.nanargmin(z[m])]); h = z - z[c]
    def edge(side, H):  # distance from the bed to where the ground first reaches H above it
        for i in (range(c - 1, -1, -1) if side < 0 else range(c + 1, len(z))):
            if h[i] >= H:
                j = i + 1 if side < 0 else i - 1
                f = (H - h[j]) / ((h[i] - h[j]) or 1); return abs(offs[j] + (offs[i] - offs[j]) * f - offs[c])
        return np.nan
    eL, eR = edge(-1, 1.8), edge(1, 1.8)
    ang = [np.degrees(np.arctan2(1.8, e)) for e in (eL, eR) if e == e]
    return dict(w1=edge(-1, 1.0) + edge(1, 1.0), w18=eL + eR, w3=edge(-1, 3.0) + edge(1, 3.0),
                wall_lo=min(ang) if ang else np.nan, wall_hi=max(ang) if ang else np.nan, off=float(offs[c]))


def trace_channels(starts, reach, session, pool):
    """Channel lines through falls / cascade points, traced on the lidar: from each point, steps of trace_step_m downhill
    (first step to the lowest point on a ring, then the lowest in the 140 degree arc ahead) and uphill (the lowest in the
    half ring facing away from the first downhill step, then the arc ahead), `reach[k]` m each way. Batched: one round
    of requests per step for all points."""
    from shapely.geometry import LineString
    r = C.NOTCH["trace_step_m"]; ang = np.radians(np.arange(0, 360, 7.5)); ring = np.c_[np.cos(ang), np.sin(ang)]
    n = len(starts); paths = {(k, s): [np.array(starts[k])] for k in range(n) for s in (1, -1)}; dirs = {}
    for step in range(int(np.ceil(max(reach) / r))):
        live = [(k, s) for (k, s) in paths if step * r < reach[k] and not (step and (k, s) not in dirs)]
        if not live: break
        pts = [list(paths[q][-1] + r * u) for q in live for u in ring]
        z = np.array(sum(pool.map(lambda ch: dem_samples(ch, session), [pts[j:j + 1000] for j in range(0, len(pts), 1000)]), [])).reshape(len(live), len(ang))
        for q, zz in zip(live, z):
            k, s = q
            if np.isnan(zz).all(): dirs.pop(q, None); continue
            if step == 0 and s == 1: ok = np.ones(len(ang), bool)
            elif step == 0:  # uphill: the half ring away from the downhill direction, found by the s=1 pass of this round
                d0 = dirs.get((k, 1)); ok = (ring @ (-d0) > 0) if d0 is not None else np.ones(len(ang), bool)
            else: ok = ring @ dirs[q] > np.cos(np.radians(70))
            zo = np.where(ok, zz, np.nan)
            if np.isnan(zo).all(): dirs.pop(q, None); continue  # no lidar ahead (edge of coverage): stop this trace
            j = int(np.nanargmin(zo))
            dirs[q] = ring[j]; paths[q].append(paths[q][-1] + r * ring[j])
    out = []
    for k in range(n):
        c = paths[(k, -1)][::-1] + paths[(k, 1)][1:]
        out.append(LineString(c) if len(c) >= 2 else None)
    return out


def step_notch(only=None, step=None):
    """Measure the bottom notch along every candidate from lidar cross-sections (VCGI DEM service, about an hour for the
    county). Gorge-type reaches use their channel line; falls and cascades the line routed on the lidar (falls_lines). Resumable: per-candidate results go to work/notch.csv, sections to work/notch_sections.csv."""
    import requests, concurrent.futures as cf
    N = dict(C.NOTCH, **({"step_m": step} if step else {})); M = gpd.read_file(C.OUT / "candidates_raw.gpkg")
    out, secf = C.WORK / "notch.csv", C.WORK / "notch_sections.csv"
    done = set(pd.read_csv(out).key) if out.exists() else set()
    todo = [i for i in range(len(M)) if (nkey(M.geometry.iloc[i]) in only if only is not None else nkey(M.geometry.iloc[i]) not in done)]
    log(f"notch: {len(todo)} of {len(M)} candidates to scan")
    FL = falls_lines(M)
    ses = requests.Session(); pool = cf.ThreadPoolExecutor(8); t0 = time.time()
    for b0 in range(0, len(todo), 25):
        batch = todo[b0:b0 + 25]; jobs = []  # (cand, part, station, offs, win)
        has = lambda i: isinstance(M.line.iloc[i], str) and M.line.iloc[i] != ""
        traced = {}
        for i in batch:  # falls and cascades: the routed channel line (falls_lines), cut to the scan length around the point
            w = FL.get(nkey(M.geometry.iloc[i]))
            if has(i) or not isinstance(w, str) or not w: continue
            from shapely.ops import substring
            ln = wkt.loads(w); d = ln.project(M.geometry.iloc[i])
            Rr = N["falls_reach_m"] if M.kind.iloc[i] == "falls" else min(max(M.length_m.iloc[i] / 2, 40), N["cascade_reach_max_m"])
            traced[i] = substring(ln, max(d - Rr, 0), min(d + Rr, ln.length))
        for i in batch:
            if has(i): parts, half = [p for p in reach_lines(wkt.loads(M.line.iloc[i])) if p.length >= 8], N["half_m"]
            else: parts, half = [traced[i]] if traced.get(i) is not None else [], N["trace_half_m"]
            offs = np.arange(-half, half + N["dx"] / 2, N["dx"])
            for pi, p in enumerate(parts):
                for st in notch_stations(p, N["step_m"]): jobs.append((i, pi, st, offs, N["bed_win_m"]))
        pts = [[x - ty * o, y + tx * o] for (_, _, (_, x, y, tx, ty), offs, _) in jobs for o in offs]
        z = sum(pool.map(lambda ch: dem_samples(ch, ses), [pts[k:k + 1000] for k in range(0, len(pts), 1000)]), [])
        rows, summ, k = [], [], 0
        for (i, pi, (d, x, y, _, _), offs, win) in jobs:
            r = notch_section(np.array(z[k:k + len(offs)]), offs, win); k += len(offs)
            if r: rows.append(dict(key=nkey(M.geometry.iloc[i]), part=pi, d=round(d), x=round(x, 1), y=round(y, 1), **{a: round(v, 2) for a, v in r.items()}))
        R = pd.DataFrame(rows)
        for i in batch:
            key = nkey(M.geometry.iloc[i]); best = dict(key=key, kind=M.kind.iloc[i], notch_m=0.0)
            Q = R[R.key == key] if len(R) else R
            for pi, P in (Q.groupby("part") if len(Q) else []):
                P = P.sort_values("d"); tight = ((P.w18 <= N["w18"]) & (P.w3 <= N["w3"])).to_numpy().copy()
                tight[1:-1] |= tight[:-2] & tight[2:]  # bridge one missed station inside a run
                # longest run of consecutive tight stations
                run, s0, bestrun = 0, 0, (0, 0)
                for j, t in enumerate(tight):
                    run = run + 1 if t else 0
                    if run > bestrun[0]: bestrun = (run, j - run + 1)
                if bestrun[0] * N["step_m"] > best["notch_m"]:
                    T = P.iloc[bestrun[1]:bestrun[1] + bestrun[0]]; tt = T.loc[T.w18.idxmin()]
                    p = gpd.GeoSeries([Point(tt.x, tt.y)], crs=C.CRS).to_crs(4326).iloc[0]
                    best.update(notch_m=bestrun[0] * N["step_m"], notch_w18=round(T.w18.median(), 1), notch_w3=round(T.w3.median(), 1),
                                notch_wall=round(T.wall_hi.median()), notch_lat=round(p.y, 5), notch_lon=round(p.x, 5))
            summ.append(best)
        pd.DataFrame(summ).reindex(columns=["key", "kind", "notch_m", "notch_w18", "notch_w3", "notch_wall", "notch_lat", "notch_lon"]).to_csv(out, mode="a", header=not out.exists(), index=False)
        if len(R): R.to_csv(secf, mode="a", header=not secf.exists(), index=False)
        log(f"notch: {b0 + len(batch)}/{len(todo)}, {time.time() - t0:.0f} s")
    A = pd.read_csv(out); log("notch done:", int((A.notch_m >= N["min_run_m"]).sum()), "candidates with a tight notch run")


def tight_width():
    """Per candidate key: the narrowest stretch of tight_win_m (30 m) along its notch sections, as the median width 3 m
    above the bed. A section that never reaches 3 m deep within the scan counts as 16 m (open)."""
    S = pd.read_csv(C.WORK / "notch_sections.csv"); W = C.NOTCH["tight_win_m"]; out = {}
    for (k, p), Q in S.groupby(["key", "part"]):
        Q = Q.sort_values("d"); d = Q.d.to_numpy(); w = Q.w3.fillna(16).clip(upper=16).to_numpy()
        if d[-1] - d[0] < W * .8: continue  # too short a line to judge a 30 m stretch
        best = min(np.median(w[(d >= a) & (d <= a + W)]) for a in d[d <= d[-1] - W * .8])
        out[k] = round(float(min(best, out.get(k, 99))), 2)
    return out


def step_notchfine():
    """Rescan every candidate with any tight notch at fine_step_m (2 m) instead of 4 m, so run lengths, which decide slot
    canyons, come in 2 m steps. Replaces their rows in work/notch.csv and work/notch_sections.csv. A minute or two."""
    out, secf = C.WORK / "notch.csv", C.WORK / "notch_sections.csv"
    A = pd.read_csv(out); keys = set(A.key[A.notch_m > 0]); log(f"notch fine: {len(keys)} candidates at {C.NOTCH['fine_step_m']} m")
    A[~A.key.isin(keys)].to_csv(out, index=False)
    S = pd.read_csv(secf); S[~S.key.isin(keys)].to_csv(secf, index=False)
    step_notch(only=keys, step=C.NOTCH["fine_step_m"])


_COARSE = {}
def coarse_area(xs, ys):
    """True drainage area (km2) at points, from the county-wide 10 m routing (larger of plain and stream-burned)."""
    if not _COARSE:
        import rasterio
        for f in ("coarse_area_km2.tif", "coarse_area_burned_km2.tif"):
            if (C.WORK / f).exists():
                with rasterio.open(C.WORK / f) as src: _COARSE[f] = (src.read(1), src.transform)
    out = np.zeros(len(xs))
    for a, T in _COARSE.values():
        c, r = ~T * (np.asarray(xs), np.asarray(ys)); r = np.clip(r.astype(int), 0, a.shape[0] - 1); c = np.clip(c.astype(int), 0, a.shape[1] - 1)
        out = np.fmax(out, np.nan_to_num(a[r, c]))
    return out


def flow_line(x, y, reach, res=2.0):
    """Channel through (x, y) by D8 flow routing on a small lidar grid: fetch a 2 m DEM patch, fill and route it (as the
    detector does), snap to the highest-flow cell within 8 m, then follow the flow downstream and the biggest inflow
    upstream, `reach` m each way. Unlike step-by-step tracing, it can't loop. Returns a LineString or None."""
    import rasterio
    from shapely.geometry import LineString
    half = reach + 150; n = int(2 * half / res); x0, y1 = x - half, y + half
    p = dict(bbox=f"{x0},{y - half},{x + half},{y1}", bboxSR=C.CRS, imageSR=C.CRS, size=f"{n},{n}", format="tiff",
             pixelType="F32", interpolation="RSP_BilinearInterpolation", f="image")
    try:
        r = lib._get(C.DEM_URL, p)
        with rasterio.MemoryFile(r.content) as m, m.open() as src: z = src.read(1).astype(float)
    except Exception:
        return None
    z[(z < -100) | (z > 2000)] = np.nan
    if np.isnan(z).mean() > .3: return None
    from rasterio.transform import from_origin
    # Routing inside the patch only counts water that starts in it, so a river entering at the edge looks like a trickle
    # and a side gully can win (Nic, 2026-12-03: ID 112, 119). Cells on the patch edge carry the true drainage area from the
    # county 10 m routing, so the main stem keeps its real flow.
    from pysheds.grid import Grid
    from pysheds.sview import Raster, ViewFinder
    T = from_origin(x0, y1, res, res); nod = ~np.isfinite(z)
    vf = ViewFinder(affine=T, shape=z.shape, crs=f"EPSG:{C.CRS}", nodata=np.nan); g = Grid(viewfinder=vf)
    cond = g.resolve_flats(g.fill_depressions(g.fill_pits(Raster(np.where(nod, np.nanmax(z) + 50, z), viewfinder=vf))))
    dm = (64, 128, 1, 2, 4, 8, 16, 32); fdr = g.flowdir(cond, dirmap=dm); fd = np.asarray(fdr)
    wt = np.ones(z.shape); e = np.zeros(z.shape, bool); e[[2, -3], 2:-2] = True; e[2:-2, [2, -3]] = True  # a ring 2 cells in: the outer cells aren't routed
    er, ec = np.nonzero(e); ex, ey = x0 + (ec + .5) * res, y1 - (er + .5) * res
    wt[er, ec] += coarse_area(ex, ey) * 1e6 / res ** 2 * 0.2  # 0.2: a 10 m river cell spans several 2 m edge cells
    acc = np.asarray(g.accumulation(fdr, dirmap=dm, weights=Raster(wt, viewfinder=vf)))
    dr = {64: (-1, 0), 128: (-1, 1), 1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1)}
    c0 = r0 = n // 2; k = int(15 / res)  # snap to the biggest flow within 15 m (the point can sit on a side branch just above a junction)
    def down(r, c):
        out = [(r, c)]; d = 0.0
        while d < reach:
            m = dr.get(int(fd[r, c]))
            if not m: break
            r, c = r + m[0], c + m[1]
            if not (0 <= r < n and 0 <= c < n): break
            out.append((r, c)); d += res * (1.414 if m[0] and m[1] else 1)
        return out
    # upstream, take the branch the county routing says drains more (max within 8 m, since the 10 m grid sits a few meters
    # off the lidar channel); the patch's own flow only breaks ties
    from scipy.ndimage import maximum_filter
    cc_, rr_ = np.meshgrid(np.arange(n), np.arange(n))
    CA = maximum_filter(coarse_area(x0 + (cc_.ravel() + .5) * res, y1 - (rr_.ravel() + .5) * res).reshape(n, n), size=9)
    rank = CA + acc * res ** 2 / 1e6 * 1e-3
    def up(r, c):
        out = []; d = 0.0
        while d < reach:
            best = None
            for code, (a, b) in dr.items():  # neighbors whose flow points at (r, c)
                rr, cc = r - a, c - b
                if 0 <= rr < n and 0 <= cc < n and int(fd[rr, cc]) == code and (best is None or rank[rr, cc] > rank[best]): best = (rr, cc)
            # stop where the line leaves the channel: upstream of a falls the channel keeps most of its flow (at a fork the
            # bigger branch keeps at least half), so a big drop means it is climbing a bank or hillside (Nic, #272, 1888)
            if best is None or acc[best] < 3 or acc[best] < C.LINE_KEEP * a0: break
            d += res * (1.414 if best[0] != r and best[1] != c else 1); r, c = best; out.append((r, c))
        return out[::-1]
    w = rank[r0 - k:r0 + k + 1, c0 - k:c0 + k + 1]; i, j = np.unravel_index(np.nanargmax(w), w.shape); r0, c0 = r0 - k + i, c0 - k + j
    a0 = acc[r0, c0]; cells = up(r0, c0) + down(r0, c0)
    if len(cells) < 3: return None
    xy = np.array([(x0 + (c + .5) * res, y1 - (r + .5) * res) for r, c in cells])
    xy = np.vstack([xy[:1], (xy[:-2] + xy[1:-1] + xy[2:]) / 3, xy[-1:]])  # soften the D8 zigzag
    return LineString(xy).simplify(1.0)


def falls_lines(M):
    """Channel line for every falls and cascade (they have no line of their own), routed on the lidar with flow_line:
    100 m each way for falls, half the length plus 60 m (up to 300) for cascades, so the map can draw it and its profiles
    follow the real channel instead of the nearest VHD line. Cached by location in work/falls_lines.csv."""
    import requests, concurrent.futures as cf
    f = C.WORK / "falls_lines_d8.csv"
    have = pd.read_csv(f).drop_duplicates("key", keep="last").set_index("key").wkt.to_dict()  # newest wins: the river pass rewrites its lines if f.exists() else {}
    need = [i for i in range(len(M)) if not (isinstance(M.line.iloc[i], str) and M.line.iloc[i]) and nkey(M.geometry.iloc[i]) not in have]
    if need:
        log("routing", len(need), "falls and cascade channels"); pool = cf.ThreadPoolExecutor(6); t0 = time.time()
        reach = lambda i: 100 if M.kind.iloc[i] == "falls" else min(M.length_m.iloc[i] / 2 + 60, 300)
        for b0 in range(0, len(need), 60):
            b = need[b0:b0 + 60]
            L = list(pool.map(lambda i: flow_line(M.geometry.iloc[i].x, M.geometry.iloc[i].y, reach(i)), b))
            rows = [dict(key=nkey(M.geometry.iloc[i]), wkt=l.wkt if l is not None else "") for i, l in zip(b, L)]
            log(f"  {b0 + len(b)}/{len(need)}, {time.time() - t0:.0f} s")
            pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False); have.update({r["key"]: r["wkt"] for r in rows})
    return have


def tributary_names(pts):
    """'tributary of X' for points on unnamed streams: from the nearest VHD line (within 60 m) follow the lines downstream
    (VHD lines run downstream; the next one starts where this one ends) to the first named stream."""
    S = vec("streams").explode(index_parts=False).reset_index(drop=True)
    S = S[S.geometry.geom_type == "LineString"]
    start = {}
    for i, g in zip(S.index, S.geometry): start.setdefault((round(g.coords[0][0]), round(g.coords[0][1])), []).append(i)
    name = S.GNIS_NAME.fillna("").str.strip(); memo = {}
    def walk(i):
        seen = []
        for _ in range(200):
            if i in memo: r = memo[i]; break
            if name[i]: r = name[i]; break
            seen.append(i); e = S.geometry[i].coords[-1]; nx = start.get((round(e[0]), round(e[1])), [])
            nx = [j for j in nx if j not in seen]
            if not nx: r = ""; break
            i = max(nx, key=lambda j: S.STREAM_ORDER[j])
        else: r = ""
        for j in seen: memo[j] = r
        return r
    j = gpd.sjoin_nearest(gpd.GeoDataFrame(geometry=pts.values, index=pts.index, crs=C.CRS), S[["geometry"]], how="left", max_distance=60)
    j = j[~j.index.duplicated()]
    return [("tributary of " + walk(int(k))) if k == k and walk(int(k)) else "" for k in j.index_right]


def big_rivers():
    """VHD rivers the big-river pass walks: order >= RIVERS.min_order, plus paths through ponds of order >= pond_order."""
    Rv = C.RIVERS; S = vec("streams")
    return S[((S.STREAM_ORDER >= Rv["min_order"]) & S.FTYPE.isin(["StreamRiver", "ArtificialPath"]))
             | ((S.STREAM_ORDER >= Rv["pond_order"]) & (S.FTYPE == "ArtificialPath"))]


def river_area(line):
    """Drainage area of a river stretch: the largest 10 m routing value within 40 m of the line. The bed point alone often
    misses: through a dam pool the 10 m routing channel can sit tens of meters off the lidar bed (Carver read 2 km2).
    step_rivers also takes the largest value upstream on the same river: the 10 m routing loses Otter Creek at Proctor."""
    pts = [line.interpolate(d) for d in np.arange(0, line.length, 10)]
    xs, ys = zip(*[(p.x + dx, p.y + dy) for p in pts for dx in range(-40, 41, 10) for dy in range(-40, 41, 10)])
    return float(coarse_area(xs, ys).max())


def step_rivers():
    """Big-river pass: falls and cascades on the mapped rivers, from a lidar bed profile (see config.RIVERS). Resumable:
    bed profiles per river chain go to work/river_bed.csv. Writes out/river_falls.gpkg, which step_score adds to the
    tile candidates, and puts each hit's river line into the falls line cache so the map draws and profiles it."""
    import requests, concurrent.futures as cf
    from shapely.ops import linemerge, substring
    Rv = C.RIVERS
    def merged(S):
        S = S[S.intersects(county().buffer(100))]; ml = linemerge(list(S.geometry.explode(index_parts=False)))
        # clipped to the county: rivers that run on into New York (the Mettawee) have no Vermont lidar there
        ml = ml.intersection(county().buffer(75)); ml = linemerge(list(getattr(ml, "geoms", [ml])))
        return sorted([g for g in getattr(ml, "geoms", [ml]) if g.geom_type == "LineString"], key=lambda g: -g.length)
    # big rivers first, then order-3 streams as their own chains, so the cached chain numbers of the big rivers stay valid.
    # Order 3 was added after Upper Mill Brook Falls (Danby): a staircase of 3 m steps with short pools between, about
    # 12.5 m over 80 m, which the tile detector split into pieces under its 4 m minimum. This pass bridges the pools.
    SS = vec("streams"); extra = SS[(SS.STREAM_ORDER >= Rv["scan_order"]) & (SS.STREAM_ORDER < Rv["min_order"]) & (SS.FTYPE == "StreamRiver")]
    chains = merged(big_rivers()) + merged(extra)
    bf = C.WORK / "river_bed.csv"
    done = set(pd.read_csv(bf, usecols=["chain"]).chain) if bf.exists() else set()
    offs = np.arange(-Rv["half"], Rv["half"] + Rv["dx"] / 2, Rv["dx"])
    log(f"rivers: {len(chains)} stream chains, {sum(g.length for g in chains) / 1000:.0f} km; {len(done)} done")
    ses = requests.Session(); pool = cf.ThreadPoolExecutor(8); t0 = time.time()
    for ci, L in enumerate(chains):
        if ci in done or L.length < 30: continue
        st = notch_stations(L, Rv["step"])
        xy = [[x - ty * o, y + tx * o] for (_, x, y, tx, ty) in st for o in offs]
        z = sum(pool.map(lambda c: dem_samples(c, ses), [xy[i:i + 1000] for i in range(0, len(xy), 1000)]), [])
        Z = np.array(z, dtype=float).reshape(len(st), len(offs))
        ok = ~np.isnan(Z).all(1); k = np.where(ok, np.nanargmin(np.where(np.isnan(Z), np.inf, Z), 1), len(offs) // 2)
        rows = pd.DataFrame(dict(chain=ci, d=[q[0] for q in st], z=np.where(ok, Z[np.arange(len(st)), k], np.nan),
                                 x=[q[1] - q[4] * offs[j] for q, j in zip(st, k)], y=[q[2] + q[3] * offs[j] for q, j in zip(st, k)])).round(2)
        rows.to_csv(bf, mode="a", header=not bf.exists(), index=False)
        if ci % 50 == 0: log(f"  chain {ci}/{len(chains)}, {time.time() - t0:.0f} s")
    B = pd.read_csv(bf); out = []; w = int(round(Rv["win"] / Rv["step"])); s10 = max(int(round(10 / Rv["step"])), 1)
    roads = pd.concat([vec("roads_pub"), vec("roads_priv")]).geometry.union_all()
    for ci, b in B.groupby("chain"):
        b = b.sort_values("d").reset_index(drop=True); L = chains[ci]
        z = b.z.ffill().bfill().to_numpy()
        if len(z) <= w or np.isnan(z).all(): continue
        n10 = max(len(z) // 10, 1)
        flip = np.median(z[:n10]) < np.median(z[-n10:]) - 1   # VHD lines run downstream; check anyway
        if flip: b = b.iloc[::-1].reset_index(drop=True); z = z[::-1]
        zr = np.minimum.accumulate(z)
        dz = zr[:-w] - zr[w:]; steep = np.zeros(len(zr), bool)
        for i in np.flatnonzero(dz >= Rv["slope"] * Rv["win"]): steep[i:i + w + 1] = True
        idx = np.flatnonzero(steep); runs = []
        for i in idx:
            if runs and i - runs[-1][1] <= Rv["gap_m"] / Rv["step"]: runs[-1][1] = i
            else: runs.append([i, i])
        grp = []  # runs closer than merge_m are one falls (Sutherland: dam and the falls below it read as two); kind by the longest run
        for a, e in runs:
            if grp and (a - grp[-1][1]) * Rv["step"] <= Rv["merge_m"]: grp[-1][1] = e; grp[-1][2] = max(grp[-1][2], e - a)
            else: grp.append([a, e, e - a])
        for a, e, sub in grp:
            h = zr[a] - zr[e]; d10 = zr[a:e + 1 - s10] - zr[a + s10:e + 1]
            if not len(d10): continue
            j = a + int(np.argmax(d10)); sharp = float(d10.max()) * 10 / (s10 * Rv["step"])
            if h < Rv["min_h"] or sharp < Rv["min_sharp"]: continue
            c = min(j + s10 // 2, len(b) - 1); P = Point(b.x[c], b.y[c]); ln = (e - a) * Rv["step"]; casc = sub * Rv["step"] > Rv["cascade_m"]
            # the line runs from 60 m above the run's top to 60 m below its bottom (at least line_m each way), so the profile
            # shows the whole falls; it was centered on the dot before and stopped short below tall falls like Sutherland
            dm = L.project(P); up = max(Rv["line_m"], (c - a) * Rv["step"] + 60); dn = max(Rv["line_m"], (e - c) * Rv["step"] + 60)
            if flip: up, dn = dn, up   # the chain runs upstream here, so its 'before' side is downstream
            seg = substring(L, max(dm - up, 0), min(dm + dn, L.length))
            h0 = max(Rv["line_m"], ln / 2 + 60); aseg = substring(L, max(dm - h0, 0), min(dm + h0, L.length))  # drainage area on the old window, so scores don't move
            if flip: seg = type(seg)(list(seg.coords)[::-1])
            # up_m / dn_m: where the run starts and ends along the river, from the dot (the steepest 10 m). The map shades
            # that span on the bed profile; centering it on the dot cut Sutherland Falls off halfway down (Nic, 2026-12-07).
            out.append(dict(kind="cascade reach" if casc else "falls", height_m=round(float(h), 1), length_m=int(ln), up_m=int((c - a) * Rv["step"]), dn_m=int((e - c) * Rv["step"]),
                            sharpest_10m=round(sharp, 1), area_km2=max(river_area(aseg), river_area(substring(L, dm, L.length) if flip else substring(L, 0, dm)) if dm > 10 and L.length - dm > 10 else 0), inc25=np.nan, wall_deg=np.nan,
                            road_m=int(P.distance(roads)), pit=False, z_top=float(zr[a]), line="", tile="river", river_line=seg.wkt, geometry=P))
    G = gpd.GeoDataFrame(out, geometry="geometry", crs=C.CRS)
    # The 10 m routing covers the county only, so a river entering from outside reads low (Otter Creek at Proctor: about
    # 260 km2; the USGS gauge at Center Rutland drains 795 km2). A hit within 10 km of a gauge on the same named river takes
    # at least the gauge's drainage area.
    if len(G):
        named = SS[SS.GNIS_NAME.fillna("").str.strip() != ""][["GNIS_NAME", "geometry"]]
        Gg = gauge_yields(); Gg = gpd.GeoDataFrame(Gg, geometry=gpd.points_from_xy(Gg.lon, Gg.lat), crs=4326).to_crs(C.CRS)
        nm = lambda P_: gpd.sjoin_nearest(gpd.GeoDataFrame(geometry=P_, crs=C.CRS), named, how="left", max_distance=100).groupby(level=0).GNIS_NAME.first()
        Gg["river"] = nm(Gg.geometry.values).values; G["river"] = nm(G.geometry.values).values
        for i in G.index:
            g_ = Gg[(Gg.river == G.river[i]) & (Gg.distance(G.geometry[i]) <= 10000)]
            if G.river[i] and len(g_): G.loc[i, "area_km2"] = max(G.area_km2[i], float(g_.area_mi2.max()) * 2.59)
        G = G.drop(columns="river")
        f = C.WORK / "falls_lines_d8.csv"
        pd.DataFrame(dict(key=[nkey(g) for g in G.geometry], wkt=G.river_line)).to_csv(f, mode="a", header=not f.exists(), index=False)
    G.drop(columns="river_line").to_file(C.OUT / "river_falls.gpkg", driver="GPKG")
    log("river falls:", len(G), dict(G.kind.value_counts()) if len(G) else {})


# fields the map reads; everything else stays in out/candidates.gpkg
SITE_FIELDS = ["rank", "id", "kind", "height_m", "length_m", "up_m", "dn_m", "sharpest_10m", "area_km2", "inc25", "wall_deg", "road_m", "width75", "slot_frac", "slot_m", "notch_m", "notch_w30", "notch_w18", "notch_w3", "notch_wall", "notch_lat", "notch_lon", "was_kind", "src", "stream", "falls_in", "absorbed", "qg", "qw",
               "flag", "note", "flow", "score", "land", "access", "town", "rock_in", "rock_unit", "outcrops_100m",
               "sga_reach", "sga_stream", "sga_grade", "sga_gorge", "sga_bed", "sga_note", "nic_v", "nic_what", "known", "gnis"]


def step_relief():
    """Sky illumination relief for the map's Map view (Nic, 2026-12-07): the 10 m coarse DEM lit by an overcast CIE sky
    (Kennelly and Stewart 2014, via the vendored trf package, CC0), cut into web map tiles at zoom 9 to 14 in site/relief.
    Grayscale JPEG, flat open ground white so the map multiplies it over its light ground. Runs in a few minutes; rerun only
    if the DEM changes."""
    sys.path.insert(0, str(C.ROOT / "vendor"))
    from trf import sky, terrain
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_bounds
    from PIL import Image
    import math
    src = rasterio.open(C.WORK / "coarse_dem.tif"); dem = src.read(1).astype(np.float32)
    bad = ~np.isfinite(dem) | (dem < -1000)
    if src.nodata is not None: bad |= dem == src.nodata
    dem[bad] = dem[~bad].min()
    L = sky.lights(sky.build_mesh(sky.SkyDensity.MEDIUM), sky.CIEregistry["OVERCAST"], 315, 45, min_elevation=2.5)
    log("relief: sky illumination,", len(L), "lights,", dem.shape)
    r = sky.illuminate(terrain.Terrain(dem=dem, dx=src.transform.a, dy=src.transform.e), L, dtype=np.float32)
    top = np.percentile(r[~bad], 99.5)
    g = np.clip(1 - (1 - np.clip(r / top, 0, 1)) * 1.7, 0, 1)   # open flat ground white, contrast lifted for multiply
    g = (g * 255).astype(np.uint8); g[bad] = 255
    out = C.SITE / "relief"; shutil.rmtree(out, ignore_errors=True)
    R = 6378137 * math.pi
    from rasterio.warp import transform_bounds
    w, s_, e, n = transform_bounds(src.crs, "EPSG:3857", *src.bounds)
    count = 0
    for z in range(9, 15):
        t = 2 * R / 2 ** z
        for x in range(int((w + R) // t), int((e + R) // t) + 1):
            for y in range(int((R - n) // t), int((R - s_) // t) + 1):
                x0 = -R + x * t; y1 = R - y * t
                dst = np.full((256, 256), 255, np.uint8)
                reproject(g, dst, src_transform=src.transform, src_crs=src.crs, dst_transform=from_bounds(x0, y1 - t, x0 + t, y1, 256, 256),
                          dst_crs="EPSG:3857", resampling=Resampling.bilinear if z >= 13 else Resampling.average, src_nodata=None, dst_nodata=255,
                          init_dest_nodata=True)  # outside the DEM stays white; with no nodata GDAL filled it black (gray band zoomed out)
                if dst.min() >= 250: continue
                f = out / str(z) / str(x); f.mkdir(parents=True, exist_ok=True)
                Image.fromarray(dst, "L").save(f / f"{y}.jpg", quality=80, optimize=True); count += 1
    log("relief tiles:", count, "in", out)


def rings_of(g):
    """polygon or multipolygon in 4326 to [[ [lat,lon], ... ], ...] rings, holes included"""
    return [[[round(y, 5), round(x, 5)] for x, y in r.coords] for p in (g.geoms if hasattr(g, "geoms") else [g]) if p.geom_type == "Polygon" for r in [p.exterior, *p.interiors]]


def step_site():
    html = open(C.ROOT / "site_template" / "index.html", encoding="utf-8").read()
    html = re.sub(r"const WEXP=[0-9.]+;", f"const WEXP={C.FALLS_WATER_EXP};", html)  # the spider chart mirrors the falls score
    html = re.sub(r"const TIGHT=\{[^}]*\};", "const TIGHT={lo:%s,hi:%s,bonus:%s};" % (C.NOTCH["tight_lo_w30"], C.NOTCH["tight_hi_w30"], C.NOTCH["tight_bonus"]), html)  # slot tightness
    html = re.sub(r"const SHORT=\{[^}]*\};", "const SHORT={area:%s,vis:%s};" % (C.SHORTLIST["area"], C.SHORTLIST["vis"]), html)  # map shortlist
    open(C.SITE / "index.html", "w", encoding="utf-8").write(html)
    M = gpd.read_file(C.OUT / "candidates.gpkg"); W = M.to_crs(4326)
    from shapely.geometry import MultiLineString
    # guidebook and GNIS within 300 m (guidebook points are often a viewpoint or the falls below a gorge; GNIS points are rough) names, each on the best-ranked
    # candidate within reach, gorges by their line
    MG = gpd.GeoSeries([wkt.loads(l) if isinstance(l, str) and l else g for l, g in zip(M.line, M.geometry)], crs=C.CRS)
    M["known"] = ""; M["gnis"] = ""
    def put(col, name, pt, rad):
        near = M[MG.distance(pt) < rad]
        if not len(near): return
        i = near["rank"].idxmin(); base = re.sub(r"\s*\(.*\)", "", name)
        M.at[i, col] = base if M.at[i, col] and re.sub(r"\s*\(.*\)", "", M.at[i, col]) == base else (M.at[i, col] + " / " + name if M.at[i, col] else name)
    if (C.OUT / "known_falls.gpkg").exists():
        for r in gpd.read_file(C.OUT / "known_falls.gpkg").itertuples():
            if r.geometry is not None: put("known", r.name, r.geometry, 300)
    Gn = vec("geonames"); Gn = Gn[Gn.GNAME.str.contains(r"Falls\b|Gulf|Gorge|Glen\b|Flume|Chasm|Cascade", case=False, na=False) & ~Gn.GNTYPE.isin(["Populated Place", "Locale", "Reservoir", "Lake", "Stream"])]
    for r in Gn.to_crs(C.CRS).itertuples(): put("gnis", r.GNAME, r.geometry, 300)
    W = M.to_crs(4326)
    recs = []
    for i, r in W.iterrows():
        d = {}
        for k in SITE_FIELDS:
            if k not in r.index: continue
            v = r[k]; v = v.item() if hasattr(v, "item") else v
            if v is None or (isinstance(v, float) and np.isnan(v)) or v == "": continue  # the map treats missing as empty
            if isinstance(v, float): v = round(v, 2)
            if k in ("qg", "qw"): v = [float(q) if k == "qw" else int(q) for q in str(v).split(",")]
            d[k] = v
        d["lat"], d["lon"] = round(r.geometry.y, 5), round(r.geometry.x, 5)
        ln = M.at[i, "line"]
        if isinstance(ln, str) and ln:
            ls = reach_lines(wkt.loads(ln))
            if ls:
                g = gpd.GeoSeries([MultiLineString(ls)], crs=C.CRS).to_crs(4326).iloc[0]
                d["pts"] = [[[round(y, 5), round(x, 5)] for x, y in s.coords] for s in g.geoms]
        recs.append(d)
    json.dump(recs, open(C.SITE / "candidates.json", "w"), separators=(",", ":"))
    # traced channel lines for falls and cascades, by id; the map loads this file the first time one is opened
    FL = falls_lines(M); tl = {}
    for i in range(len(M)):
        w = FL.get(nkey(M.geometry.iloc[i]))
        if isinstance(w, str) and w:
            g = gpd.GeoSeries([wkt.loads(w)], crs=C.CRS).to_crs(4326).iloc[0]
            tl[int(M.id.iloc[i])] = [[round(y, 5), round(x, 5)] for x, y in g.coords]
    json.dump(tl, open(C.SITE / "lines.json", "w"), separators=(",", ":"))
    write_owners(M)
    write_structures()

    def lines(gdf, props):
        gdf = gdf.to_crs(4326); gdf = gdf[~gdf.geometry.is_empty]; gdf["geometry"] = gdf.simplify(.00002); out = []
        for r in gdf.itertuples():
            gs = r.geometry.geoms if r.geometry.geom_type.startswith("Multi") else [r.geometry]
            if r.geometry.geom_type.endswith("Polygon"): gs = [p.exterior for p in gs]
            out.append({**{k: ("" if pd.isna(getattr(r, k)) else getattr(r, k)) for k in props},
                        "g": [[[round(y, 5), round(x, 5)] for x, y in p.coords] for p in gs]})
        return out
    cty = county()
    L1 = sga1()
    L2 = vec("sga2_reaches")
    try: L2 = L2.merge(fetch_sga_segments(), on="SGAT_ID", how="left")
    except Exception: L2["InRockGorge"] = None
    stats = pd.read_csv(C.OUT / "rock_unit_stats.csv", index_col=0) if (C.OUT / "rock_unit_stats.csv").exists() else pd.DataFrame()
    Bd = gpd.clip(vec("bedrock")[["CODE", "geometry"]], cty).dissolve("CODE").reset_index()
    Bd["per_10km"] = Bd.CODE.map(stats.per_10km if len(stats) else {}).fillna(-1)
    Bd = Bd.to_crs(4326); Bd["geometry"] = Bd.simplify(.0002)
    units = []
    for r in Bd.itertuples():
        gs = r.geometry.geoms if r.geometry.geom_type == "MultiPolygon" else [r.geometry]
        units.append({"CODE": r.CODE, "rate": float(r.per_10km), "g": [[[round(y, 4), round(x, 4)] for x, y in p.exterior.coords] for p in gs if p.area > 1e-6]})
    prot = vec("protected"); prot = prot[prot.PUBACCESS.astype(str).isin(["1", "1.0"])][["NAME", "geometry"]]
    prot = pd.concat([prot, municipal_parcels().to_crs(prot.crs)], ignore_index=True).dissolve("NAME").reset_index()
    # one merged shape for drawing (no stacked fills or crossing edges where differently named lands overlap), holes kept
    pu = gpd.GeoSeries([prot.geometry.buffer(0).union_all()], crs=prot.crs).buffer(1).buffer(-1).to_crs(4326).simplify(.00002).iloc[0]
    prot_all = [[[[round(y, 5), round(x, 5)] for x, y in r.coords] for r in [p.exterior, *(h for h in p.interiors if h.length > 0.0008)]]
                for p in (pu.geoms if pu.geom_type == "MultiPolygon" else [pu]) if p.area > 2e-8]
    Tr = vec("trails"); Tr = Tr[Tr.intersects(cty.buffer(1000))][["TRAILNAME", "TRAILSYSTE", "TRAILMANAG", "geometry"]]
    K = gpd.read_file(C.OUT / "known_falls.gpkg") if (C.OUT / "known_falls.gpkg").exists() else None
    G = vec("geonames")
    G = G[G.GNAME.str.contains(r"Falls\b|Gulf|Gorge|Glen\b|Flume|Chasm|Cascade|Ledge", case=False, na=False) & G.within(cty.buffer(500)) & ~G.GNTYPE.isin(["Populated Place", "Locale", "Reservoir", "Lake"])].to_crs(4326)
    U = bedrock_units(); codes = set(Bd.CODE) | set(M.rock_unit.dropna())
    clean = lambda v: "" if pd.isna(v) else str(v).strip()
    unitinfo = {}
    for c in codes:
        if c not in U.index: continue
        u = U.loc[c]; rt = " ".join(clean(u.get(k)) for k in ("ROCKTYPE1", "ROCKTYPE2", "ROCKCLASS")).lower()
        unitinfo[c] = dict(name=", ".join(x for x in (clean(u.get("FORMATION")), clean(u.get("MEMBER"))) if x),
                           group=clean(u.get("GROUP_")), types=", ".join(x for x in (clean(u.get("ROCKTYPE1")), clean(u.get("ROCKTYPE2"))) if x),
                           desc=clean(u.get("ROCKTYPES")), age=clean(u.get("AGE")), belt=clean(u.get("BELT")),
                           note=next((n for p, n in ROCK_NOTES if re.search(p, rt)), ""),
                           rate=float(stats.per_10km.get(c, -1)) if len(stats) else -1)
    ref_avg = round(float(stats.gorges_and_slots.sum() / stats.stream_km.sum() * 10), 2) if len(stats) else None
    Tw = vec("towns"); Tw = Tw[Tw.representative_point().within(cty)].to_crs(4326)
    town_lines = lines(Tw.assign(geometry=Tw.simplify(.0001))[["TOWNNAMEMC", "geometry"]].to_crs(C.CRS), ["TOWNNAMEMC"])  # ~10 m, for the map layer
    Tw["geometry"] = Tw.simplify(.0006)  # ~50 m, for the locator
    towns = [{"n": r.TOWNNAMEMC, "c": [round(r.geometry.representative_point().y, 4), round(r.geometry.representative_point().x, 4)],
              "g": [[[round(y, 4), round(x, 4)] for x, y in p.exterior.coords] for p in (r.geometry.geoms if r.geometry.geom_type == "MultiPolygon" else [r.geometry])]}
             for r in Tw.itertuples()]
    # villages and hamlets (places.json: VCGI geographic names, populated places), for the map's own place labels
    from pathlib import Path; plp = Path(__file__).with_name("places.json")
    places = [{"n": p["n"], "c": p["c"]} for p in json.load(open(plp, encoding="utf-8"))["places"]] if plp.exists() else []
    # water drawn at every zoom (Nic, 2026-12-07): VHD streams of order 2 and up and lakes over half a hectare, inside the county (plus 2 km),
    # merged per name, order and flow type and simplified, so the county view shows the river network the gorges were cut by.
    # VHD changes rarely; a rerun of `site` picks up a refetch.
    from shapely.ops import linemerge
    clip = cty.buffer(2000)
    St = vec("streams"); St = St[(St.STREAM_ORDER >= 2) & St.FTYPE.isin(["StreamRiver", "ArtificialPath"])]
    St = St[St.intersects(clip)].copy(); St["geometry"] = St.intersection(clip)
    St["n"] = St.GNIS_NAME.fillna("").str.strip(); St["i"] = (St.FCODE == 46003).astype(int)
    water = []
    for (o, n, i), grp in St.groupby(["STREAM_ORDER", "n", "i"]):
        m = linemerge([g for geom in grp.geometry for g in (geom.geoms if hasattr(geom, "geoms") else [geom]) if g.geom_type == "LineString"])
        m = gpd.GeoSeries([m], crs=C.CRS).simplify(12 if o < 4 else 8).to_crs(4326).iloc[0]
        parts = [p for p in (m.geoms if hasattr(m, "geoms") else [m]) if p.length > 0]
        water.append({"o": int(o), "n": n, "i": int(i), "g": [[[round(y, 5), round(x, 5)] for x, y in p.coords] for p in parts]})
    Wb = vec("waterbodies"); Wb = Wb[Wb.intersects(clip) & (Wb.area > 5000)].copy(); Wb["geometry"] = Wb.intersection(clip).simplify(8)
    Wb = Wb[~Wb.is_empty]; Wb["km2"] = Wb.area / 1e6; Wb = Wb.to_crs(4326)
    lakes = [{"n": (r.GNIS_NAME or "").strip(), "a": round(r.km2, 4), "g": rings_of(r.geometry)} for r in Wb.itertuples()]
    # peaks (Nic, 2026-12-07): GNIS summits from the VCGI geographic names inside the county, with height from the 10 m DEM
    # (highest cell within 150 m, since GNIS points sit near, not always on, the top)
    import rasterio
    Pk = vec("geonames"); Pk = Pk[(Pk.GNTYPE == "Summit") & Pk.intersects(cty.buffer(500))].to_crs(C.CRS)
    peaks = []
    with rasterio.open(C.WORK / "coarse_dem.tif") as src:
        z = src.read(1); nd = src.nodata
        for r in Pk.itertuples():
            row, col = src.index(r.geometry.x, r.geometry.y); k = int(round(150 / src.res[0]))
            w = z[max(0, row - k):row + k + 1, max(0, col - k):col + k + 1].astype(float)
            if nd is not None: w[w == nd] = np.nan
            e = float(np.nanmax(w)) if w.size and np.isfinite(w).any() else None
            ll = gpd.GeoSeries([r.geometry], crs=C.CRS).to_crs(4326).iloc[0]
            peaks.append({"n": r.GNAME.strip(), "c": [round(ll.y, 5), round(ll.x, 5)], "e": round(e * 3.28084) if e else None})
    peaks.sort(key=lambda p: -(p["e"] or 0))
    gbp = Path(__file__).with_name("guidebook_facts.json")
    GBF = json.load(open(gbp, encoding="utf-8")) if gbp.exists() else {}
    # bedrock photos (bedrock_photos.json, Wikimedia Commons, open licences): a formation's own photo if one exists, else one of the same rock type
    bpp = Path(__file__).with_name("bedrock_photos.json")
    BP = json.load(open(bpp, encoding="utf-8")) if bpp.exists() else {"photos": {}, "units": [], "types": []}
    for c, u in unitinfo.items():
        own = next((ids for pat, ids in BP["units"] if re.search(pat, u["name"])), None)
        t1 = u["types"].split(",")[0].strip().lower()
        u["ph"] = own or next((ids for pat, ids in BP["types"] if re.search(pat, t1)), [])
        u["phown"] = bool(own)
    ref = dict(
        unitinfo=unitinfo, unit_avg=ref_avg, rockph=BP["photos"],
        gauges=[dict(site=r.site, name=r.name, years=int(r.years), **{q: [float(f"{getattr(r, f'{q}_{m:02d}'):.3g}") for m in range(1, 13)] for q in ("p20", "p50", "p80")})
                for r in gauge_yields().itertuples()] if (C.WORK / "usgs" / "gauges.csv").exists() else [], towns=towns, town_lines=town_lines, places=places, water=water, lakes=lakes, peaks=peaks,
        # DEC reaches carry their report links and field notes so the map can show them on click
        sga_gorge=lines(L2[L2.InRockGorge == "Yes"].assign(**{k: L2.get(k) for k in ["BedMaterial", "StreamType", "Comments"] if k not in L2}),
                        ["RchID", "SegID", "ProjectName", "BedMaterial", "StreamType", "Comments", "URLPage1", "ReportList", "CorridorPlanA"]),
        sga_grade=lines(L1[L1.GradeControl.isin(["Ledge", "Waterfall", "Multiple"])],
                        ["RchID", "StreamName", "GradeControl", "ProjectName", "URL", "ReportList"]),
        units=units, prot=lines(prot[["NAME", "geometry"]], ["NAME"]), prot_all=prot_all,
        trails=lines(Tr, ["TRAILNAME", "TRAILSYSTE", "TRAILMANAG"]),
        # guidebook facts in our own words (guidebook_facts.json), keyed by the known_falls.csv name
        known=[] if K is None else [{"name": r.name, "how": r.how, "url": r.url, "lat": round(r.geometry.y, 6), "lon": round(r.geometry.x, 6), "f": GBF.get(r.name)}
                                     for r in K.to_crs(4326).itertuples() if r.geometry is not None and not r.geometry.is_empty],
        names=[{"n": r.GNAME, "t": r.GNTYPE, "lat": round(r.geometry.y, 6), "lon": round(r.geometry.x, 6)} for r in G.itertuples()],
        county=[[[round(y, 4), round(x, 4)] for x, y in p.exterior.coords] for p in (gpd.GeoSeries([cty], crs=C.CRS).to_crs(4326).iloc[0].geoms if cty.geom_type == "MultiPolygon" else [gpd.GeoSeries([cty], crs=C.CRS).to_crs(4326).iloc[0]])])
    json.dump(ref, open(C.SITE / "reference.json", "w"), separators=(",", ":"))
    log("site written to", C.SITE)


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step"); ap.add_argument("--only", nargs="*"); ap.add_argument("--keep-dem", action="store_true"); ap.add_argument("--region", choices=["rutland", "vermont"], default=None)
    a = ap.parse_args()
    log("region", C.REGION, "->", C.WORK.name, C.OUT.name, C.SITE.name)
    if a.step == "test" and C.STATE: sys.exit("test is the Gully Brook check and runs on the Rutland setup; drop --region vermont")
    if a.step == "test":
        # two tiles around Gully Brook: checks downloads, routing, detection and the review map end to end
        step_fetch()
        gully = box(448500, 118500, 449500, 122000)  # Gully Brook falls and gorge
        tids = [t for t, core in grid() if core.intersects(gully)][:2]
        log("test tiles", tids)
        step_coarse(bbox=box(*[t[1] for t in grid() if t[0] in tids][0].bounds).union(box(*[t[1] for t in grid() if t[0] in tids][-1].bounds)).buffer(3000).bounds)
        step_tiles(only=tids, keep_dem=a.keep_dem); step_merge(); step_notch(); step_score(); step_known(); step_site()
        sys.exit()
    steps = {"fetch": step_fetch, "coarse": step_coarse, "tiles": lambda: step_tiles(a.only, a.keep_dem), "merge": step_merge,
             "notch": step_notch, "notchfine": step_notchfine, "rivers": step_rivers, "score": step_score, "known": step_known, "site": step_site, "relief": step_relief}
    for s in (list(steps) if a.step == "all" else [a.step]):
        log("==", s); steps[s]()
