"""Build the comment copy of the review map for a Claude artifact: site/ + local hillshade tiles (zoom 9-13).
Artifacts block outside images and fetches, so aerial, labels, lidar charts, 3D, photos and live parcels don't load there."""
import shutil
from pathlib import Path
H = Path(__file__).parent; S = H.parents[1] / "site"
s = (S / "index.html").read_text(encoding="utf-8")
def rep(a, b):
    global s
    assert a in s, a
    s = s.replace(a, b)
import json, re
B = json.load(open(H / "hillshade_bounds.json"))
# one stitched zoom-13 hillshade image (stitch.py) stands in for the VCGI hillshade tiles
s, k = re.subn(r"const hill=L\.tileLayer\([^;]*\);", f"const hill=L.imageOverlay('hillshade.jpg',{B},{{zIndex:2,attribution:'Lidar hillshade: VCGI'}});", s); assert k == 1
s, k = re.subn(r"const hillTop=L\.tileLayer\([^;]*\);", f"const hillTop=L.imageOverlay('hillshade.jpg',{B},{{pane:'spot',className:'leaflet-layer'}});", s); assert k == 1
rep("setBase(base0||'spot');", "setBase('hill');")
# storage may be blocked in the artifact frame: fall back to memory
rep("<head>", """<head><script>try{localStorage.getItem('x')}catch(e){const m={};Object.defineProperty(window,'localStorage',{configurable:true,value:{getItem:k=>k in m?m[k]:null,setItem:(k,v)=>{m[k]=String(v)},removeItem:k=>{delete m[k]}}})}</script>""")
rep("<body>", """<body><div id="cnote" style="position:fixed;z-index:3000;left:50%;bottom:10px;transform:translateX(-50%);max-width:min(560px,92vw);font:12.5px/1.4 Manrope,system-ui,sans-serif;background:#fff8ec;color:#5a3a12;border:1px solid #e9c99a;border-radius:10px;padding:7px 30px 7px 11px;box-shadow:0 4px 14px rgba(0,0,0,.12)"><b>Comment copy.</b> Lidar hillshade only, sharp to about zoom 13. Aerial, labels, lidar charts, 3D, photos and live parcels and streams don't load in an artifact.<button onclick="this.parentNode.remove()" aria-label="Close" style="position:absolute;right:6px;top:4px;border:0;background:none;font-size:16px;cursor:pointer;color:inherit">×</button></div>""")
(H / "index.html").write_text(s, encoding="utf-8")
for f in ("candidates.json", "lines.json", "owners.json", "reference.json", "structures.json"):
    shutil.copy(S / f, H / f)
print("built", H / "index.html")
