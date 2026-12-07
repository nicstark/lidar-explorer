# Weekend plan: look, feel and motion for the review map

Goal: bring `site_template/index.html` (the review map) in line with the design language in `design/style_sheet.html`. Open that page first and match it. It is the reference for every visual decision below; where this plan and the style sheet disagree, the style sheet wins.

Chosen settings (Nic, 2026-12-03): **Manrope** body, **light mode** default (dark still supported), **survey orange** accent (`#e2632b`). Feature names stay in Source Serif 4.

## How to use the style sheet

- Copy its tokens into the map's `:root` / `[data-mode]` blocks: paper, panel, tile, ink, mute, rule, water, terrain, the five kind colors, the verdict colors (`--v-real`, `--v-unsure`, `--v-false`), accent, radii, elevation (`--e1`, `--e2`) and the paper grain.
- Reuse its components as they are: pill switches (`.seg` / `.key`), buttons (`.btn`, `.btn.pri`), color-coded review buttons (`.vb`), round map buttons (`.fab`), toggles (`.tog`), slider, chips, stat tiles, bottom sheet (`.sheet`, `.grab`), markers.
- Copy the whole motion block (`/* motion for touchpoints */`) and the hover block (`/* hover and focus ... */`) including the `prefers-reduced-motion` and `@media (hover:hover)` guards.
- Charts follow its conventions: terrain fill on cross-sections, accent for the selection and drag measurement as an on-chart callout, lines draw in. Changed by Nic on 2026-12-03: profile lines are earth brown (blue means water, so only the flow chart is blue), all lengths read in feet (drainage area stays km²), and the 6 ft person sits on the bed with a "6 ft" label because it was too hard to see.

## Done on 2026-12-03 (evening)

- Steps 1, 2 and 5: pipeline rerun with rivers, notch rescan, merged features; style sheet tokens, Manrope, light default with a dark button, survey orange; names first in the list, card title, tooltips and DEC popups.
- Parts of 7 and 9: charts at the top of the card, drag-to-measure, reach start and end marks, 6 ft person on cross-sections, chart lines draw in once, hover and press motion on chips and buttons, card sections rise in.
- Also: Shortlist chip (on by default; keeps every guidebook falls), clickable DEC reaches with report links, slot canyons ranked by their narrowest 100 ft (ID 182, which Nic has visited, is the reference slot and now ranks #15).

## Done on 2026-12-06

- 13 3D view: built (card button "3D"). Not yet checked against real lidar: the VCGI DEM service was timing out all evening.
- 3 Calmer map: top 150 at zoom 10, 300 at 11, 600 at 12, all from 13. Droplets for falls and cascades, green ring for real, dashed amber for unsure, false fades, accent ring for the selection.
- 4 Spotlight: views are Spotlight, Lidar, Aerial, Mixed. V cycles, [ and ] size the lens, mode pill shows the change.
- 6 Card: stat tiles (drop or depth, steepest 33 ft or length, water) that count up, road chip, month bars with dry-to-wet lines, no best months.
- 7 Charts: feature span shaded on the bed profile, biggest step drawn and labeled, drag measurement as a pill on the chart.
- 11 Bedrock photos: every unit with candidates has one. Formation photos for Mettawee slate, West Castleton and Hatch Hill slate, Indian River slate, Dunham and Winooski dolostone, Shelburne marble and Monkton Quartzite (864 candidates); the rest show the same rock type from elsewhere, labelled so. Offline caching waits for the PWA (B).
- 12 Guidebook: a block on each matched card with height, getting there, land and swimming, the guide's season and rating, and a link. Openly licensed Commons photos for Thundering Brook, Clarendon Gorge (upper), Proctor and Meade's (old postcards for the last two), loaded from Commons with credit. Facts in `guidebook_facts.json`.
- 9 Motion: card parts rise in sequence, press ripple on solid buttons, marks fade in and grow on hover.

## Done on 2026-12-07

- Comment pass: all 19 notes from the comment copy. Switches for filters, water slider, search as a map button, help overlay (? key) for definitions and shortcuts, twirldowns for extra detail, photo galleries. Markers are circles again.
- Repo and live map: github.com/nicstark/lidar-explorer, map at nicstark.github.io/lidar-explorer.
- 10 Flow: built, then removed at Nic's request (unclear to read). The plain month bars stay. Code is in commit 378ce07 if it comes back.
- HUD (desktop, 1280 px and wider): picking a candidate docks the 3D view and the lidar profiles over the right of the map. The model turns slowly until you drag it; a cursor sweeps once down the stream profile, and the cross-section, the map dot and an orange line on the 3D model follow it. Hovering the profile drives the same marker. × or Esc closes it.

- Map restyle from the RRPC design kit: VCGI E911 roads and the map's own place labels (county only), merged public land, county mask, a light Map view as the default. Profile tool removed. Guidebook stars replaced by a gold ring; review and guidebook rings sit 1 px outside the dot. Every dot shows at every zoom in its type color.
- Water first: stored VHD rivers (order 2 and up) and lakes in the kit's water colors at every zoom, multiplied over the terrain and fading over lidar; italic river and lake names; gorge reaches at every zoom; falls a stronger blue. Water slider removed (every candidate shows).
- Views: Map, Spotlight, Lidar, Aerial (Mixed removed). Clicking Spotlight again swaps it to lidar with an aerial lens.
- HUD from 1200 px: titled profiles with twirldown notes that fit the panel, a looping walkthrough with play/pause and speed, the 3D camera following the scan around the block center. 3D vertical slider removed (true scale). Locator 2/3 size, bottom right. Parcel owners in a twirldown.
- Later the same day: 7 sky illumination relief replaces the Esri hillshade in the Map view (`run.py relief`); 9 Slope layer (20° yellow to 60° purple, zoom 12+); 10 How it works at the top of Help, with the score chart of the top gorge or falls as a worked example. Map dots zoom to the feature; back to the list zooms out to the county. Parcel records show in the side pane.
- Evening: How it works is a five-step tour on the first visit (dots and rings, what lidar is, how they were found with a figure per step, the score chart, getting around); Help reopens it. 3D blocks for river falls cover lip to pool. One type scale (10 11 12 13 14 16 19 22 26 px). On phones the county fits above the bottom sheet. 14 Bedrock 3D: one good local scan found, a CC0 marble specimen from Rutland, shown on marble units (60 candidates); nothing comparable for slate, quartzite or dolostone.
- Parked: guidebook photos (the site is public; would need Cloudflare Pages with Access first).

## Tasks, in order

1. **Rerun the pipeline first** (`python run.py rivers notch score known site`) so the merged features, order-3 falls and "tributary of" names are in the data being styled.
2. **Tokens and type.** Swap the map's colors, fonts, radii and shadows for the style sheet's. Light mode by default.
3. **Calmer map.** Top ~150 by score at county zoom, the rest fade in on zoom. Droplets for falls, lines for reaches, size = score, verdict rings as in the Markers section, accent ring for the selection.
4. **Spotlight (desktop).** Feathered hillshade lens over the aerial (no ring), S/M/L size. Cycle spotlight, lidar, aerial, mixed with a key (V) or long press; leave double-click as map zoom. Show the mode pill.
5. **Names first.** GNIS or guidebook name, else "tributary of X", in the list and the card header, with the ★ / GNIS icons.
6. **Card.** Stat tiles (drop, steepest 10 m, water), chips for access, flow and road, the "When to go" month bars from the flow estimates (best months in accent), then details folded below.
7. **Charts that tell the story.** Mark the feature span on the bed profile, label the biggest step, drag-to-measure as an on-chart callout, person for scale on cross-sections.
8. **Phone reviewing.** Bottom sheet with the color-coded Real / Unsure / False buttons (48 px), autosave reviews to local storage, a photo link and visit date.
9. **Motion and hover everywhere.** Every interactive element gets the style sheet's hover, press, focus and ripple; card rises, numbers count up, month bars grow, chart lines draw in.
10. **Polish.** "How it works" panel built around the spider chart, one type scale, a share or print view of a single feature.

Check each step in the browser at desktop and phone width (`resize_window` mobile preset), light and dark.

## Feature work (from the Motion task)

The notch rescore is done (2026-12-03), so these can start. All new UI follows the style sheet. Sky exposure (item 6) should use the 2 m notch stations where they exist.

Offline phone app and review sync:
1. PWA manifest and service worker so the map and its JSON load with no signal.
2. Precompute VHD streams, parcel lines and candidate lidar profiles into the site data.
3. "Save this area for offline" tile download, with a storage meter.
4. GPS dot and nearest-candidates list.
5. Reviews written to a file in a private GitHub repo (fine-grained token, stored on the device only), with an offline queue. `run.py score` reads that file.

Lighting and terrain (reuse the `trf` package from `Downloads\QGIS_trf-sky-preview\trf-sky-arcgis`, numpy/scipy only, no ArcPy):
6. Sky exposure along each candidate channel at the notch step's stations (2 m where rescanned, else 4 m) (COARSE sky first). Use as an enclosure metric in score; check against Nic's reviews.
7. Sky illumination (overcast CIE sky) relief rendered per tile as a basemap layer, included in the offline tile download.
8. Plan curvature along channels to find knickpoint lips, as a second check on the falls steepness rank.
9. Slope heatmap layer like onX: slope bands from lidar (e.g. 25-30, 30-35, 35-45, 45+ degrees), toggle in the layer panel, offline too.

Detail card extras:
10. Animated flow indicator: this candidate's monthly flow (q_p50 from flow_estimates) against the regional average for a stream of that size or the county median, e.g. flowing water lines whose speed and thickness scale with the ratio, plus a month slider. Respect prefers-reduced-motion.
11. Bedrock pictures: for each rock unit in the candidates, a photo and short description from openly licensed sources only (Wikimedia Commons, USGS / Vermont Geological Survey, Sketchfab CC-BY models). Store credit and licence per image; cache images for offline. 3D models online only.
12. Guidebook info for candidates matched in `known_falls_check.csv`: link to the New England Waterfalls page plus short facts in our own words (height, trail length, access, best season). Don't copy guidebook photos or text. Use openly licensed photos where they exist.

3D (Nic, 2026-12-03: include both this weekend):
13. 3D view of each candidate: lidar terrain around the feature (about 300 ft each way, 1 m DEM from the VCGI service), with the aerial draped on it, the channel line and the 6 ft person for scale. Opens from the card; orbit and zoom. Online only, built when opened (not part of the offline download).
14. Bedrock 3D models: the openly licensed Sketchfab (CC-BY) rock models from item 11 shown in an embedded viewer on the bedrock popup and card, with credit and licence. Online only.

## Decisions (Nic, 2026-12-06)

Order: start with the card extras (D), the 3D view first.

- 3 Calmer map: the top ~150 of the shortlist at county zoom.
- 4 Spotlight: follows the mouse; size changes with [ and ] like a Photoshop brush (no S/M/L buttons).
- 6 Card: no "best months" highlight; show the month bars and let the reader judge.
- 8 Phone reviewing: real photo upload (stored in the review repo).
- 10 Polish: no print or share view.
- Offline save: a square frame on screen; zoom and pan until it covers the area, then Save stores everything inside from that zoom down to full detail.
- GPS: the dot only, no nearest-candidates list.
- Review sync: a new private GitHub repo; photos go in the repo.
- 8 Knickpoint curvature: dropped (lidar noise at the lip scale).
- 9 Slope layer: a smooth linear ramp (about 20 to 60 degrees, clear below), no bands.
- 13 3D view: no vertical exaggeration by default, with a slider.
- 14 Bedrock 3D models: skip unless a good model exists for a unit; put the effort into good photos for every unit instead.
