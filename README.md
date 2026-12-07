# Rutland County falls and gorge finder

Finds waterfalls, slot canyons, gorges and ravines in the 2023 VCGI lidar and builds a review map. The method comes from the Gully Brook pilot (Nov 2026).

## Quick start with Claude Code

1. Unzip this folder somewhere on your laptop and open Claude Code in it.
2. Tell it: "Read CLAUDE.md, set up the environment, run the test, and if it passes run the whole county in the background."
3. When it's done, open `site/` through a local server to review, or ask Claude Code to publish it.

CLAUDE.md has the steps, the checks to run after each stage, the known server quirks, and how to load new reviews.

## What's included

- `run.py`: the pipeline (`test`, `all`, or single steps)
- `lib.py`: downloads, flow routing, channel metrics, detection
- `config.py`: thresholds and data sources
- `known_falls.csv`: New England Waterfalls guidebook entries for Rutland County, with stream and town hints
- `reviews/`: your pilot reviews (33 so far). They carry over by location.
- `site_template/`: the review map

## Tested here

I ran a two-tile test around Gully Brook, with these results:
- It reproduces the pilot: Gully Brook's gorge comes out at #1 (1.1 km long, about 19 m deep).
- Your reviews carry over.
- The map loads with VCGI imagery.

Each tile took about 3 minutes on a 2-core cloud machine. The Precision should be faster. The county has about 45 tiles.
