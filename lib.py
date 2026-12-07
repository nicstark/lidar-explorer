"""Core functions: downloads, flow routing, channel metrics, falls and gorge detection."""
import time
import numpy
if not hasattr(numpy, "in1d"):
    numpy.in1d = numpy.isin  # pysheds uses the removed numpy alias
import numpy as np, pandas as pd, geopandas as gpd, rasterio, requests
from concurrent.futures import ThreadPoolExecutor
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from scipy.ndimage import map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import MultiPoint
import config as C

S = requests.Session()


def _get(url, params, tries=5, post=False):
    for k in range(tries):
        try:
            r = S.post(url, data=params, timeout=300) if post else S.get(url, params=params, timeout=300)
            if r.ok:
                return r
        except requests.RequestException:
            pass
        time.sleep(2 * (k + 1))
    raise RuntimeError(f"failed: {url} {params}")


# ---------------------------------------------------------------- vectors
def fetch_layer(url, out, where="1=1", bbox=None, fields="*"):
    """Fetch every feature of an ArcGIS REST layer (by object-id chunks, works on servers without paging)."""
    p = dict(where=where, returnIdsOnly="true", f="json")
    if bbox is not None:
        p.update(geometry=",".join(map(str, bbox)), geometryType="esriGeometryEnvelope", inSR=C.CRS,
                 spatialRel="esriSpatialRelIntersects")
    ids = _get(url + "/query", p).json().get("objectIds") or []
    feats = []
    for i in range(0, len(ids), 400):
        q = dict(objectIds=",".join(map(str, ids[i:i + 400])), outFields=fields, outSR=C.CRS, f="geojson")
        j = _get(url + "/query", q, post=True).json()
        if "features" not in j and fields == "*":  # a few ANR layers choke on '*'
            raise RuntimeError(f"{url}: {j}")
        feats += j.get("features", [])
    g = gpd.GeoDataFrame.from_features(feats, crs=C.CRS) if feats else gpd.GeoDataFrame(geometry=[], crs=C.CRS)
    if bbox is not None and len(g):  # some servers ignore the spatial filter on id queries
        from shapely.geometry import box as _box
        g = g[g.intersects(_box(*map(float, bbox)))]
    g.to_file(out, driver="GPKG")
    return g


# ---------------------------------------------------------------- DEM
def fetch_dem(xmin, ymin, xmax, ymax, res, out, chunk=2000, threads=6):
    W = int(round((xmax - xmin) / res)); H = int(round((ymax - ymin) / res))
    arr = np.full((H, W), np.nan, np.float32)
    jobs = [(r, c) for r in range(0, H, chunk) for c in range(0, W, chunk)]

    def run(j):
        r0, c0 = j; h = min(chunk, H - r0); w = min(chunk, W - c0)
        y1 = ymax - r0 * res; x0 = xmin + c0 * res
        p = dict(bbox=f"{x0},{y1 - h * res},{x0 + w * res},{y1}", bboxSR=C.CRS, imageSR=C.CRS, size=f"{w},{h}",
                 format="tiff", pixelType="F32", interpolation="RSP_BilinearInterpolation", f="image")
        for k in range(5):
            r = _get(C.DEM_URL, p)
            if r.content[:2] in (b"II", b"MM"):
                with rasterio.MemoryFile(r.content) as m, m.open() as s:
                    return j, s.read(1)
            time.sleep(3 * (k + 1))
        raise RuntimeError(r.text[:300])

    with ThreadPoolExecutor(threads) as ex:
        for (r0, c0), a in ex.map(run, jobs):
            arr[r0:r0 + a.shape[0], c0:c0 + a.shape[1]] = a
    arr[(arr < -100) | (arr > 2000)] = np.nan
    with rasterio.open(out, "w", driver="GTiff", height=H, width=W, count=1, dtype="float32", crs=f"EPSG:{C.CRS}",
                       transform=from_origin(xmin, ymax, res, res), nodata=np.nan, compress="deflate", tiled=True) as d:
        d.write(arr, 1)


def flow_accum(z, transform):
    """D8 flow direction + accumulation with pysheds. Returns (fdir, acc cells)."""
    from pysheds.grid import Grid
    from pysheds.sview import Raster, ViewFinder
    nod = ~np.isfinite(z)
    zf = np.where(nod, np.nanmax(z) + 50, z).astype(np.float64)
    vf = ViewFinder(affine=transform, shape=z.shape, crs=f"EPSG:{C.CRS}", nodata=np.nan)
    g = Grid(viewfinder=vf)
    cond = g.resolve_flats(g.fill_depressions(g.fill_pits(Raster(zf, viewfinder=vf))))
    dm = (64, 128, 1, 2, 4, 8, 16, 32)
    fd = g.flowdir(cond, dirmap=dm)
    return np.asarray(fd), np.asarray(g.accumulation(fd, dirmap=dm))


# ---------------------------------------------------------------- channel metrics
def hydro(dem1_path, min_area=C.MIN_AREA_M2):
    """Flowlines on a 2 m resample, metrics from 1 m cross-sections. Returns (points gdf, rcv, step)."""
    with rasterio.open(dem1_path) as s:
        T1 = s.transform; z1 = s.read(1)
        z2 = s.read(1, out_shape=(s.height // 2, s.width // 2), resampling=Resampling.average)
        T2 = s.transform * s.transform.scale(2, 2)
    res = 2.0; H, W = z2.shape
    nod = ~np.isfinite(z2)
    fd, acc = flow_accum(z2, T2)
    area = acc * res * res
    dr = {64: (-1, 0), 128: (-1, 1), 1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1)}
    rr, cc = np.indices(z2.shape); rcv_r = rr.copy(); rcv_c = cc.copy(); step = np.zeros(z2.shape)
    for k, (a, b) in dr.items():
        m = fd == k; rcv_r[m] += a; rcv_c[m] += b; step[m] = res * (1.4142 if a and b else 1)
    ok = (rcv_r >= 0) & (rcv_r < H) & (rcv_c >= 0) & (rcv_c < W)
    rcv = np.where(ok, rcv_r.clip(0, H - 1) * W + rcv_c.clip(0, W - 1), rr * W + cc).ravel()
    step = np.where(ok, step, 0).ravel()
    sidx = np.flatnonzero(((area >= min_area) & ~nod).ravel())
    zr = np.where(nod, np.nan, z2).ravel()

    def walk(L):
        pos = sidx.copy(); d = np.zeros(len(sidx))
        for _ in range(int(L / res * 1.5) + 2):
            m = d < L
            if not m.any(): break
            st = step[pos[m]]; pos[m] = rcv[pos[m]]; d[m] += st
            if (st == 0).any(): d[np.flatnonzero(m)[st == 0]] = L
        return pos, d

    feat = {}
    for L in (10, 20, 50):
        pos, d = walk(L); feat[f"drop{L}"] = zr[sidx] - zr[pos]; feat[f"run{L}"] = d
    pos8, _ = walk(8)
    r0, c0 = np.divmod(sidx, W)
    x = T2.c + (c0 + .5) * res; y = T2.f - (r0 + .5) * res
    rd, cd = np.divmod(pos8, W)
    dx = (T2.c + (cd + .5) * res) - x; dy = (T2.f - (rd + .5) * res) - y
    n = np.hypot(dx, dy); n[n == 0] = 1; px, py = -dy / n, dx / n
    offs = np.arange(-60, 61, 1.0); mid = len(offs) // 2
    z1n = np.where(np.isfinite(z1), z1, -9999)
    prof = np.empty((len(sidx), len(offs)), np.float32)
    for a in range(0, len(sidx), 50_000):  # chunked to keep memory flat
        b = slice(a, a + 50_000)
        XS = x[b, None] + px[b, None] * offs; YS = y[b, None] + py[b, None] * offs
        cols = (XS - T1.c) / T1.a - .5; rows = (YS - T1.f) / T1.e - .5
        prof[b] = map_coordinates(z1n, [rows.ravel(), cols.ravel()], order=1, mode="nearest").reshape(XS.shape)
    prof[prof < -1000] = np.nan
    with np.errstate(all="ignore"):
        zc = np.nanmin(prof[:, mid - 3: mid + 4], axis=1)
        def bank(dist):
            Lb = np.nanmax(prof[:, mid - dist: mid - 2], axis=1); Rb = np.nanmax(prof[:, mid + 3: mid + dist + 1], axis=1)
            return np.minimum(Lb, Rb) - zc
        feat["inc5"] = bank(5); feat["inc10"] = bank(10); feat["inc25"] = bank(25); feat["inc60"] = bank(60)
        thr = zc + .75 * feat["inc25"]; above = prof >= thr[:, None]
        li = np.array([np.flatnonzero(a_[:mid][::-1])[0] if a_[:mid].any() else mid for a_ in above])
        ri = np.array([np.flatnonzero(a_[mid + 1:])[0] if a_[mid + 1:].any() else mid for a_ in above])
        feat["width75"] = (li + ri + 1).astype(float)
        g_ = np.abs(np.diff(prof, axis=1))
        feat["wall_deg"] = np.degrees(np.arctan(np.minimum(np.nanmax(g_[:, mid - 15: mid], axis=1), np.nanmax(g_[:, mid: mid + 15], axis=1))))
    P = gpd.GeoDataFrame({"cell": sidx, "area_km2": area.ravel()[sidx] / 1e6, "z": zr[sidx], **feat},
                         geometry=gpd.points_from_xy(x, y), crs=C.CRS)
    return P, rcv, step


# ---------------------------------------------------------------- detection
def detect(P, rcv, step, roads):
    """Group channel cells into falls / cascade reaches and gorge reaches."""
    cells = P.cell.values
    pos = pd.Series(np.arange(len(P)), index=cells)
    rpos = pos.reindex(rcv[cells]).values
    n = len(P)

    def components(mask):
        i = np.flatnonzero(mask & ~np.isnan(rpos)); j = rpos[i].astype(int); k = mask[j]; i, j = i[k], j[k]
        _, lab = connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)), directed=False)
        return np.where(mask, lab, -1)

    zl = pd.Series(P.z.values, index=cells)
    p_ = cells.copy(); d = np.zeros(n); zmax = np.full(n, -np.inf)
    for _ in range(50):
        m = d < 50
        if not m.any(): break
        st = step[p_[m]]; p_[m] = rcv[p_[m]]; d[m] += np.where(st == 0, 50, st)
        zmax[m] = np.fmax(zmax[m], zl.reindex(p_[m]).values)
    rise50 = zmax - P.z.values
    out = []
    A = P.area_km2.values

    # falls / cascades
    Fc = C.FALLS
    steep = ((P.drop10 / P.run10).values >= Fc["steep_join"]) & (A >= C.FEATURE_MIN_AREA_KM2)
    lab = components(steep)
    for k in np.unique(lab[lab >= 0]):
        idx = np.flatnonzero(lab == k); g = P.iloc[idx]
        height = g.z.max() - (g.z - g.drop10).min(); sharp = g.drop10.max()
        if sharp < Fc["min_sharp_10m"] or height < Fc["min_height"]: continue
        length = len(idx) * 2.0 + 10; pt = g.loc[g.drop10.idxmax()].geometry
        out.append(dict(kind="falls" if length <= Fc["cascade_len"] else "cascade reach", height_m=round(height, 1),
                        length_m=round(length), sharpest_10m=round(sharp, 1), area_km2=round(A[idx].max(), 2),
                        inc25=round(g.inc25.median(), 1), wall_deg=round(g.wall_deg.median()),
                        road_m=round(pt.distance(roads)), pit=bool((rise50[idx] > 2).any()), z_top=round(g.z.max(), 1),
                        line="", geometry=pt))

    # gorges: smooth along the channel, seed strict, grow loose
    Gc = C.GORGE
    down = np.where(np.isnan(rpos), np.arange(n), rpos).astype(int)
    up = np.arange(n); best = np.full(n, -1.0)
    for i_, j_ in enumerate(down):
        if j_ != i_ and A[i_] > best[j_]: best[j_] = A[i_]; up[j_] = i_
    idxs = [np.arange(n)]; a_ = np.arange(n); b_ = np.arange(n)
    for _ in range(Gc["smooth_cells"]):
        a_ = down[a_]; b_ = up[b_]; idxs += [a_, b_]
    NB = np.stack(idxs, 1)
    sm = {c: np.nanmedian(P[c].values[NB], axis=1) for c in ("inc10", "inc25", "wall_deg")}
    okA = A >= C.FEATURE_MIN_AREA_KM2
    seed = (sm["inc25"] >= Gc["seed_inc25"]) & (sm["wall_deg"] >= Gc["seed_wall"]) & okA
    grow = (sm["inc25"] >= Gc["grow_inc25"]) & (sm["wall_deg"] >= Gc["grow_wall"]) & okA
    lab = components(grow)
    for k in np.unique(lab[lab >= 0]):
        idx = np.flatnonzero(lab == k)
        if seed[idx].sum() * 2 < Gc["min_seed_m"] or len(idx) * 2 < Gc["min_len_m"]: continue
        g = P.iloc[idx]
        deep = g[sm["inc25"][idx] >= np.quantile(sm["inc25"][idx], .75)]
        pt = deep.geometry.iloc[int(np.argmax(deep.distance(roads).values))]
        slot = float((sm["inc10"][idx] >= Gc["slot_inc10"]).mean())
        out.append(dict(kind="gorge", height_m=round(float(np.quantile(sm["inc25"][idx], .9)), 1), length_m=round(len(idx) * 2),
                        sharpest_10m=round(g.drop10.max(), 1), area_km2=round(A[idx].max(), 2),
                        inc25=round(float(np.median(sm["inc25"][idx])), 1), inc10=round(float(np.median(sm["inc10"][idx])), 1),
                        width75=round(g.width75.median()), wall_deg=round(float(np.median(sm["wall_deg"][idx]))),
                        slot_frac=round(slot, 2), road_m=round(pt.distance(roads)), pit=bool((rise50[idx] > 2).mean() > .3),
                        z_top=round(g.z.max(), 1), line=MultiPoint(list(g.geometry)).wkt, geometry=pt))
    return gpd.GeoDataFrame(out, geometry="geometry", crs=C.CRS) if out else gpd.GeoDataFrame(geometry=[], crs=C.CRS)
