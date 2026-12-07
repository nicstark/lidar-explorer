# Known waterfalls review (2026-12-03)

How the guidebook falls (New England Waterfalls), the GNIS falls and Nic's Carver points show up in the current run, and what to change. Lidar numbers come from a bed profile along the mapped VHD stream (lowest point within 15 m, every 3 m, 400 m each way). Full table: `out/known_review.csv`.

## What the lidar shows vs what we detect

| feature | lidar drop (20 / 60 / 150 m) | best candidate now |
|---|---|---|
| Sutherland Falls, Proctor (Otter Creek) | 9 / 18 / 29 m | none within 150 m |
| Carver Falls, West Haven (Poultney River) | 16 / 18 / 35 m | none (only a 0.2 km² side drop, #2869) |
| Center Rutland / Meade's Falls (Otter Creek) | 6 / 9 / 9 m | #3341, flagged "road crossing" |
| Clarendon Gorge (Mill River) | gorge | #4 and #56 as gorges; falls points not matched |
| Thundering Brook Falls, Killington | 13 / 24 / 44 m | #208 |
| Bully Brook Cascade | 15 / 19 / 39 m | #105 |
| Upper Mill Brook Falls, Danby | 5 / 9 / 14 m | #152 (gorge) |
| Lake St. Catherine Cascade | 20 / 33 / 42 m | #194 |
| Cascades Restaurant Cascade, Danby | 9 / 18 / 39 m | #305 |
| Gully Brook lower falls | 12 / 16 / 22 m | #331 |
| Branch Brook Falls, Mount Holly | 5 / 5 / 9 m | #868 |

## Findings

1. **Big rivers are a blind spot.** The three biggest falls in the county (Sutherland, Carver, Center Rutland) are all on order 5 to 6 rivers behind dams. The flat pool above each dam breaks D8 flow routing, so the tile detector sees a tiny drainage area or nothing. The bed profile along the mapped river finds them easily (Carver 35 m, Sutherland 29 m).
2. **No falls makes the top 50.** The top 50 are all gorges, ravines and slot canyons; the best falls is #73. Gorge scores grow with height^1.5 and wall steepness and reach 100, while falls top out near 24. The two families need a common scale.
3. **Water volume barely counts for falls.** Thundering Brook (24 m drop, 11 km²) ranks #208, behind many 1 to 2 km² seasonal drops. Impressiveness for a falls is mostly drop times water.
4. **The road flag hides mill-town falls.** Center Rutland has a bridge at the falls, which is common for historic falls; the ×0.3 "road crossing" penalty puts it at #3341. Culvert artifacts are small streams with a fill-shaped bump; a 9 m drop on a 147 km² river is no culvert.
5. **Guidebook placement is wrong for 5 of 15.** Snapping to "biggest detected drop on the named stream" fails where the real falls wasn't detected: Proctor Falls landed on an unnamed side stream (it is Sutherland Falls), Carver landed 1.4 km downstream on flat water, Cascades On The Poultney River and Fair Haven Falls landed on flat reaches, and the Clarendon points sit just outside the 75 m match radius.
6. **Small-stream falls are detected well.** Every guidebook falls on a small stream has a candidate within 30 m. The issue there is rank, not detection.

## Proposed changes

1. **Big-river pass.** Walk VHD streams of order 3 and up (ArtificialPath through ponds included) with the lowest-bed profile used above. Flag drops of 4 m or more within 20 m (or 8 m within 60 m), skip where a falls is already detected, and take drainage area from the coarse grid. Expected hits: Sutherland, Carver (upper and lower), Center Rutland, Fair Haven, Clarendon lower falls, the Poultney cascades.
2. **One impressiveness scale for every kind.** For falls: main drop (steepest 30 to 60 m) × a flow factor from mean flow (gauge estimate, capped), × a steepness bonus. Calibrate both families so the known great features (Sutherland, Carver, Thundering Brook, Clarendon Gorge, Bully Brook, Lake St. Catherine) land in the top 30.
3. **Road flag by shape, not proximity.** Keep the penalty for small streams where the drop looks like road fill; drop it when the drainage area is large or the drop is a real step on the bed profile.
4. **Fix guidebook placements** with coordinates: Proctor Falls = Sutherland Falls, Carver from Nic's points, and look up Cascades On The Poultney River and Fair Haven Falls on their guidebook pages. Widen the known-falls match to 150 m.
5. **Use the guidebook list as a test set.** After each rerun, report the rank of each known falls so ranking changes can be judged against places we know are worth visiting.

## Result after the changes (same day)

Built: big-river pass (`run.py rivers`, 537 km of river, 28 falls), the drop-and-water falls score on the gorge scale (`FALLS_K = 2.1`), the 10 m area buffer away from big rivers, no road or rail flag on falls with 20 km² or more, guidebook coordinates from the guidebook pages, and gorge matching by line.

Guidebook ranks now: Carver 3, Clarendon Gorge 5, Sutherland (Proctor Falls) 12, Bully Brook 17, Thundering Brook 63, Lake St. Catherine 104, Center Rutland (Meade's) 113, Gully Brook lower 362, Fair Haven 388. Top 100: 33 gorges, 32 cascades, 29 falls, 5 slot canyons, 1 ravine.

Still open: drainage area on Otter Creek is too low (the county-only 10 m routing misses everything from Bennington County; capped by the water factor anyway). The smaller guidebook falls (Gully Brook, Cascades Restaurant, Upper Mill Brook) rank 360 to 820, behind many tall seasonal cascades on 1 to 3 km² streams.

## Second round (same evening)

Bed-profile pass extended to order 3 streams (110 falls; catches stepped falls like Upper Mill Brook, 12 m in 3 m steps), USGS gauge drainage areas for gauged rivers, traced falls lines stop where they leave the channel, "slope or road embankment?" flag (inc25 under 1 m within 50 m of a road), up to 40% bonus for a falls inside a gorge, "tributary of X" names, water exponent 0.35, and one feature per stretch (916 overlapping features merged into the best one, listed on its card).

Guidebook ranks: Carver 8, Clarendon Gorge 9, Sutherland 11, Thundering Brook 19, Bully Brook 24, Center Rutland 80, Gully Brook lower 93, Upper Mill Brook 120, Lake St. Catherine 193, Fair Haven 272.
