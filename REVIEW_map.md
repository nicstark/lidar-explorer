# Review map: performance, usability, aesthetics

Measured 2026-12-03 on the local server, full county loaded (2,108 candidates in the list).

## What I measured

| | now |
|---|---|
| Data downloaded on open | 8.4 MB (candidates 4.2, reference 2.2, structures 1.6, owners 0.4) |
| Elements on the page | about 58,800 |
| SVG shapes in the candidate layer | 41,600 (gorge reaches are drawn as chains of small dots) |
| Zoom to county view | about 480 ms |
| Pan at county view | about 150 ms per move |
| Turning a filter chip off | about 760 ms |
| Clicking a list row | 4 ms |

The new DEC chips work: "DEC-assessed streams" leaves 283 candidates and adding "DEC noted gorge or ledge" leaves 20 (with road and pit flags hidden).

## Performance

The main cost is the 41,600 SVG dots. Every zoom, pan and filter change makes the browser re-lay them all. Everything else is small next to that.

1. **Draw gorge reaches as one line each.** A reach becomes one polyline (thick, rounded) instead of 20+ dots. Should cut the shape count to about 2,500 and make zoom, pan and filters three to five times faster. Clicks and hovers still work because it stays SVG.
2. **Only draw what is on screen.** Below zoom 12, show falls and gorge starts as single dots; draw the full reach lines from zoom 12 up.
3. **Shrink the JSON.** Round coordinates to 5 decimals, drop fields the map never shows, and send the reach geometry as encoded lines. Expect candidates.json to drop from 4.2 MB to about 1.5 MB. Structures can go to a compact array (about 0.6 MB).
4. **Glow layer.** Redraw it only on moveend and skip structures off screen. Cheap fix.
5. **List.** Build only the first 200 rows and add the rest as you scroll. The filter change will feel instant.

## Usability

1. **Layer panel** is always open and covers a third of the map on a laptop screen. Collapse it to a button, with the most-used layers (structures, parcels, public land) as quick toggles.
2. **Filters** are now three rows of chips with no counts. Show the count on each chip ("Gorge 412") and a "Reset filters" link. Group them under small headings: Type, Water, Access, DEC.
3. **Popups** run off the top of the screen for long entries. Cap the height and scroll inside, or move details into the sidebar when a candidate is selected (the list row expands into a detail card). The sidebar card is the better fix and also works on phones.
4. **Search box.** Type a town, stream or rank number and jump there.
5. **Flagged candidates** are hidden by default with no hint that they exist. Show a count such as "N hidden by road and pit flags" under the chip.
6. **Mobile.** Below 900 px the sidebar should become a bottom sheet you pull up; right now it squeezes the map.
7. **Keyboard.** Up and down arrows to move through the list, Enter to zoom. Helps a lot when reviewing in batches.

## Aesthetics

1. **Glow** (done 2026-12-03): now off below zoom 15 (the parcel-line zoom), so it only shows around one gorge. Still to consider: one warm color at lower opacity.
2. **Candidate colors** compete with the aerial. Give every dot a thin dark outline so it reads on both bright fields and dark forest, and use one color family per kind (blues for water flow, warm for rock features).
3. **Layer and legend boxes** use different styles. One panel style (same background, radius, font size) for layer panel, legend, locator and base switch.
4. **Locator map** is large for what it does. Make it about 60% of the current size and drop the town lines at that scale.
5. **Typography.** Title and list rows are tight; bump list line height a little and use a tabular font for heights and ranks so the columns line up.
6. **Gray squares** in the aerial at mid zooms look like aerial tiles that did not load (not yet checked). If that holds, fall back to Esri World Imagery under it so gaps show imagery.

## Suggested order

1. Reach lines plus zoom-based detail (biggest speed gain, about an hour).
2. Collapsible layer panel, chip counts, reset link, hidden-flag hint.
3. Sidebar detail card instead of tall popups.
4. Glow restyle and dot outlines.
5. JSON slimming, lazy list.
6. Search box, keyboard, mobile bottom sheet.

## Done (2026-12-03)

All six steps are in. Measured after, same machine:
- candidates.json 4.2 MB to 1.6 MB (only the fields the map shows; gorge reaches as ordered, simplified lines). structures.json now loads only the first time you zoom in close.
- Page elements 58,800 to about 4,300. Zoom to county 480 to 210 ms, pan 150 to 40 ms, filter off 760 to 60 ms.
- Layer panel collapses to a button. Chips show counts; a reset link and a "hidden by road and pit flags" count sit under them.
- Clicking a dot or list row opens a detail card in the sidebar (arrows step through, Esc goes back); popups now only for parcels, buildings and guidebook stars.
- Locator: town lines kept, labels dropped; the town under the map center is shaded and named under it. Shows on any screen except phones.
- Search box (rank, town, stream or guidebook name), keyboard keys, phone bottom sheet.
- Esri World Imagery sits under the VCGI aerial for gaps.
