# Rutland County falls and gorge finder

Nic Stark's personal project (not RRPC work). Finds waterfalls, slot canyons, gorges and ravines in Rutland County, Vermont from the 2023 VCGI QL1 bare-earth lidar, then builds a review map. Thresholds were tuned in a pilot around Gully Brook / Bird Mountain (Castleton, Ira, Poultney) on 2026-11-28, where all 28 gorge reaches Nic checked were real.

## Running it

Python 3.10+ with the packages in `requirements.txt`. A plain venv works; ArcGIS Pro's Python is not needed (no ArcPy). On Windows, if `rasterio` or `geopandas` won't install with pip, use conda-forge.

```
python -m venv .venv && .venv\Scripts\activate      # or: source .venv/bin/activate
pip install -r requirements.txt
python run.py test        # 2 tiles around Gully Brook, ~10 min. Do this first.
python run.py all         # whole county, resumable; ~45 tiles
```

### Statewide run (laptop only)

Add `--region vermont` to any step (except `test`) to run all of Vermont. It writes to `work_vt/`, `out_vt/` and `site_vt/` (gitignored), so the Rutland results and the published map stay as they are. The coarse drainage grid is 20 m statewide (about 6 GB of memory; 10 m would need 20 GB or more). About 300 tiles; estimate 25 to 35 hours on the Surface Pro 6 (i7-8650U, 16 GB), so run it over a weekend (or two: it resumes), plugged in, with lid close and sleep set to "Do nothing". Resumable like the county run: rerun the same command after a crash or reboot. Run `fetch` then `coarse` alone first (1 to 2 hours) to check the drainage step fits in 16 GB; if it runs out of memory, raise `COARSE_RES` to 30 for Vermont in `config.py`.

```
python run.py all --region vermont > vt_run.log 2>&1
```

Still Rutland-only after a statewide run: the guidebook list (`known_falls.csv`), `places.json`, the gauges skipped as dam-regulated (`GAUGE_SKIP`), and the map template (title, county mask, labels). Thresholds were tuned on Rutland geology; expect more false hits elsewhere until reviews come in.

`run.py all` runs these steps in order; each can be run alone (`python run.py score`):

| step | what it does | output |
|---|---|---|
| fetch | county-wide reference layers from VCGI and ANR | `work/vec/*.gpkg` |
| coarse | 10 m county DEM, flow accumulation for true drainage area | `work/coarse_area_km2.tif` |
| tiles | per 10 km tile (+1 km buffer): 1 m DEM, flow routing, channel cross-sections, detection | `work/tiles/RR_CC/` |
| merge | combine tiles, drop duplicates at tile edges | `out/candidates_raw.gpkg` |
| notch | lidar cross-sections every 4 m along every candidate (falls and cascades along a channel traced on the lidar) measure the bottom notch; a tight run makes a slot canyon. About 15 min, resumable, from the VCGI DEM service | `work/notch.csv`, `work/notch_sections.csv` |
| notchfine | rescans every candidate with any tight notch at 2 m spacing (a couple of minutes). Slot canyon = narrowest 30 m has a median width of 6.3 m or less 3 m above the bed; the tighter, the bigger the score lift (`config.NOTCH`) | `work/notch.csv`, `work/notch_sections.csv` |
| rivers | bed-profile pass: lowest lidar point every 3 m along mapped streams of order 3 and up finds falls the tile detector misses: below dam pools (Sutherland, Carver, Center Rutland) and stepped falls it splits at pools (Upper Mill Brook). Drainage area from USGS gauges on the same river. About 30 min, resumable | `out/river_falls.gpkg`, `work/river_bed.csv` |
| score | classes, flags, flow, score, access, soils, bedrock, DEC SGA, Nic's reviews, rock-unit stats, GNIS check | `out/candidates.gpkg`, `.csv`, `rock_unit_stats.csv`, `named_features_check.csv` |
| known | place New England Waterfalls guidebook entries. Their card facts (height, walk, land, season, rating, Commons photos) live in `guidebook_facts.json`, keyed by the `known_falls.csv` name, written in our own words; `site` copies them into the map | `out/known_falls_check.csv` |
| relief | sky illumination relief for the map's Map view: the 10 m coarse DEM lit by an overcast CIE sky (vendored `vendor/trf`, CC0), cut into JPEG tiles at zoom 9 to 14. About 2 min; rerun only if the DEM changes | `site/relief/` |
| site | review map data. Bedrock photos for the card and unit popup come from `bedrock_photos.json` (Commons, open licences): a formation's own photo where one exists, else one of the same rock type, labelled as such | `site/` |

Tiles are resumable: a finished tile has a `done` file. Rerun `python run.py tiles` after a failure and it picks up where it stopped. DEMs are deleted after each tile unless `--keep-dem` (about 200 MB each). Run long jobs in the background and check the log rather than waiting on them.

## Network

Needs: `maps.vcgi.vermont.gov`, `services1.arcgis.com`, `anrmaps.vermont.gov`, and `waterservices.usgs.gov` once (gauge flow statistics for the flow estimates, cached in `work/usgs/gauges.csv`). The review map also loads `services.arcgisonline.com` (Esri World Imagery under the VCGI aerial to fill gaps; roads come from the VCGI E911 road centerlines and place names from `places.json`), `unpkg.com` and `cdnjs.cloudflare.com` in the browser (three.js for the 3D view comes from unpkg), `commons.wikimedia.org` for the guidebook and bedrock photos, and `services1.arcgis.com` for live parcel lines (VCGI parcels, geometry and SPAN only, at zoom 15+) and VHD streams and water polygons (zoom 13+, when that layer is on). Lidar profiles and the 3D view in the detail card sample the VCGI DEM ImageServer (`getSamples`) from the browser. The Slope layer requests VCGI's lidar slope ImageServer (`exportImage`, stretched to 8 bits) per map tile and colors it in the browser.

Known server quirks:
- The VCGI DEM image service fails on large requests; `fetch_dem` uses 2000 px chunks. Keep it that way.
- ANR's SGA Phase 2 segment layer (`.../MapServer/172`) returns "Failed to execute query" for `outFields=*` and for some fields (`IsNoGradeControl`). `fetch_sga_segments` pulls fields one at a time; don't change that to `*`.
- Some layers ignore the spatial filter on id queries; `fetch_layer` clips afterwards.

## Checks to do after `test` and after `all`

1. `test`: the merged candidates should include the Gully Brook gorge (the long one near 43.587, -73.136, about 1.1 km, roughly 19 m deep) and a falls near 43.578, -73.124 (Gully Brook lower falls, about 12 m). Both guidebook Gully Brook falls should show a rank in `out/known_falls_check.csv`.
2. `all`: read `out/named_features_check.csv`. Clarendon Gorge, Hubbardton Gulf and The Gulf (Tinmouth) should each have a candidate within a few hundred meters. Sutherland Falls (Proctor) and Center Rutland Falls are on Otter Creek and dammed, so they may show as flagged or missing; say which.
3. `out/known_falls_check.csv`: report how many of the guidebook falls were placed and how many sit on a detected candidate. For rows with a blank stream (Cascades Restaurant Cascade, Lake St. Catherine Cascade, Meade's Falls) or a wrong placement, read that row's guidebook page for the stream and town, fill in `known_falls.csv` (stream, town, or lat/lon if the page or Nic gives them), and rerun `python run.py known site`. If a page doesn't say, ask Nic.
4. `out/rock_unit_stats.csv`: report the top units by gorges per 10 km of stream. The pilot suggested Biddie Knob slate (CZbk) is about twice as gorge-prone as average and West Castleton (Cwc) has none; say whether the county numbers back that up.
5. Open `site/index.html` through a local server (`python -m http.server -d site 8000`), not as a file, so the JSON loads. Confirm the aerial basemap, the candidates, and the layer panel all appear.

## Reporting back to Nic

Keep it short: candidates by type, how many on public land, the named-feature and guidebook recall results, the rock-unit finding, and anything that failed. Mention the top 10 slot canyons and gorges by town. Don't paste tables he can open himself.

## Cloud sessions (Claude Code on the web)

The SessionStart hook in `.claude/settings.json` installs `requirements.txt` in cloud sessions (about 10 s from wheels; laptop sessions are skipped).

- `work/` and `out/` are gitignored, so a fresh clone has no pipeline results. `score`, `known` and `site` need `out/candidates.gpkg` and fail without it. Full county runs (`all`, `tiles`, `notch`, `rivers`) are laptop jobs: hours long, about 200 MB of DEM per tile, and the container is reclaimed when idle.
- Map changes: edit `site_template/index.html`, never `site/index.html`. Then run `python run.py site`: it copies the template into `site/index.html` (filling `WEXP`, `TIGHT`, `SHORT` from `config.py`) before it reads `out/`, so in the cloud the copy succeeds and the step then stops on the missing `out/candidates.gpkg`. That error is expected there.
- Pipeline steps need `maps.vcgi.vermont.gov`, `services1.arcgis.com`, `anrmaps.vermont.gov` and `waterservices.usgs.gov` in the environment's allowed domains. `python run.py test` can run in the cloud if they are.
- Checking the map in headless Chromium needs the browser hosts in Network above (unpkg, cdnjs, arcgisonline, wikimedia). Without them the page loads with no basemap or Leaflet.
- Cloud sessions can push only their own `claude/...` branch, so the `gh-pages` force push below won't work from there. Open a PR to `main`; Nic merges, and Pages updates from the laptop or from a Pages workflow.

## Reviews

Nic rates candidates in the map (Real / False / Unsure, a "what is it" type and a note) and copies them out as a pipe-separated table. Save each pasted batch as a new file in `reviews/` (e.g. `reviews/nic_reviews_2026-12-05.txt`) and rerun `python run.py score site`. Reviews are matched to features by location (within 25 m), so they survive reruns. Each candidate also has a stable ID (`work/ids.csv`, matched by location within 20 m) that stays put when ranks change. Use them to retune thresholds in `config.py` if a pattern shows up, and say what changed and why.

## Publishing

Source code and the built map live in the public repo `nicstark/lidar-explorer` (created 2026-12-07 so Nic can follow progress). Nic approved (2026-12-07): commit and push there after each finished piece of work, without asking. On the laptop, `gh` is the portable copy in `%LOCALAPPDATA%\gh-cli\bin\gh.exe`. `site/` is tracked and is the published map: https://nicstark.github.io/lidar-explorer/ (GitHub Pages from the `gh-pages` branch). Nic approved publishing all candidates and parcel owners there (2026-12-07). After `run.py site`, commit `site/` and update Pages with `git subtree split --prefix site -b gh-pages-new && git push -f origin gh-pages-new:gh-pages && git branch -D gh-pages-new`. `work/` and `out/` stay out of the repo.


On small streams in Vermont, private land isn't open just because there's a stream; the map's access badges say "unposted custom applies".

## Design

Any change to how the review map looks or moves follows `design/style_sheet.html` (open it in a browser): its colors, Manrope with Source Serif 4 names, light mode default, survey orange accent, components, hover and motion rules. The current to-do list is `design/WEEKEND_PLAN.md`.

## Writing style for anything Nic reads

No em dashes. Avoid "it's X, not Y" constructions.
