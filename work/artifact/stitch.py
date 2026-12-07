"""Stitch the zoom-13 hillshade tiles into one JPEG plus its lat/lon bounds, so the artifact needs one image file."""
import math, json
from pathlib import Path
from PIL import Image
H = Path(__file__).parent; T = H / "tiles" / "13"
ys = sorted(int(p.name) for p in T.iterdir()); xs = sorted({int(f.stem) for y in ys for f in (T / str(y)).iterdir()})
W = Image.new("RGB", ((xs[-1] - xs[0] + 1) * 256, (ys[-1] - ys[0] + 1) * 256), (235, 235, 235))
for y in ys:
    for f in (T / str(y)).iterdir():
        im = Image.open(f).convert("RGBA"); bg = Image.new("RGBA", im.size, (235, 235, 235, 255)); bg.alpha_composite(im)
        W.paste(bg.convert("RGB"), ((int(f.stem) - xs[0]) * 256, (y - ys[0]) * 256))
W.save(H / "hillshade.jpg", quality=78, optimize=True, progressive=True)
n = 2 ** 13; lon = lambda x: x / n * 360 - 180; lat = lambda y: math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
b = [[round(lat(ys[-1] + 1), 6), round(lon(xs[0]), 6)], [round(lat(ys[0]), 6), round(lon(xs[-1] + 1), 6)]]
json.dump(b, open(H / "hillshade_bounds.json", "w")); print(W.size, b, (H / "hillshade.jpg").stat().st_size // 1024, "KB")
