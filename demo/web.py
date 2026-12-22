"""Web demo: take or upload a photo, tick the trip list, see what is missing.

    python demo/web.py --checkpoint results/checkpoints/cnn_s0.pt

then open http://localhost:8000. To use a phone on the same Wi-Fi, add
``--host 0.0.0.0`` and open http://<this computer's address>:8000 on the phone.
Uses only the standard library and the project's own packages.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from travel_helper.dataset import CLASS_NAMES
from travel_helper.detector import ClothingDetector

MAX_UPLOAD = 25 * 1024 * 1024
LABELS = {name: name.replace("_", "-") for name in CLASS_NAMES}


def analyse(detector: ClothingDetector, photo: bytes, packing_list: list[str]) -> dict:
    """Run the detector on one photo and compare with the trip list."""
    with Image.open(io.BytesIO(photo)) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    size = detector.image_size
    pixels = np.asarray(image.resize((size, size), Image.BILINEAR), dtype=np.uint8)
    start = time.perf_counter()
    scores = detector.predict_proba(pixels[None])[0]
    elapsed = 1000 * (time.perf_counter() - start)
    items = []
    for name, score, threshold in zip(CLASS_NAMES, scores, detector.thresholds):
        items.append(
            {
                "item": LABELS[name],
                "on_list": name in packing_list,
                "found": bool(score >= threshold),
                "score": round(float(score), 2),
                "threshold": round(float(threshold), 2),
            }
        )
    missing = [entry["item"] for entry in items if entry["on_list"] and not entry["found"]]
    return {"items": items, "missing": missing, "milliseconds": round(elapsed)}


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Travel Helper</title>
<style>
:root{--ink:#191919;--muted:#666;--line:#e4e4e4;--blue:#257de0;--red:#c22f30;--green:#0a7d1c}
*{box-sizing:border-box}
body{font:16px/1.45 system-ui,sans-serif;color:var(--ink);margin:0;background:#f9f9f9}
main{max-width:960px;margin:0 auto;padding:24px 16px}
h1{font-size:26px;margin:0 0 4px}
.sub{color:var(--muted);margin:0 0 20px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media(max-width:720px){.grid{grid-template-columns:1fr}}
.card{background:#fff;border:1px solid var(--line);border-radius:12px;padding:16px}
h2{font-size:15px;margin:0 0 10px;color:var(--muted);font-weight:600}
label.item{display:flex;align-items:center;gap:8px;padding:5px 0}
input[type=checkbox]{width:18px;height:18px}
.drop{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:8px;
 min-height:220px;border:2px dashed var(--line);border-radius:10px;cursor:pointer;text-align:center;padding:12px}
.drop img{max-width:100%;max-height:340px;border-radius:8px}
button{font:inherit;font-weight:600;background:var(--blue);color:#fff;border:0;border-radius:8px;
 padding:12px 18px;width:100%;margin-top:12px;cursor:pointer}
button:disabled{opacity:.5;cursor:default}
.answer{font-size:20px;font-weight:700;margin:4px 0 12px}
.answer.ok{color:var(--green)} .answer.bad{color:var(--red)}
table{width:100%;border-collapse:collapse;font-size:14px}
td,th{text-align:left;padding:6px 4px;border-bottom:1px solid var(--line)}
th{color:var(--muted);font-weight:600}
.num{text-align:right;font-variant-numeric:tabular-nums}
.missing{color:var(--red);font-weight:600} .off{color:var(--muted)}
.note{color:var(--muted);font-size:13px;margin-top:10px}
</style></head><body><main>
<h1>Travel Helper</h1>
<p class="sub">Take or upload a photo of your packed clothes. It tells you what is missing from your list.</p>
<div class="grid">
 <section class="card">
  <h2>1. Photo</h2>
  <label class="drop" id="drop"><input id="file" type="file" accept="image/*" capture="environment" hidden>
   <span id="hint">Tap to take a photo or choose one</span><img id="preview" alt="" hidden></label>
  <h2 style="margin-top:16px">2. Trip list</h2>
  <div id="list"></div>
  <button id="go" disabled>Check my bag</button>
 </section>
 <section class="card" aria-live="polite">
  <h2>3. Result</h2>
  <div id="result" class="off">No photo checked yet.</div>
 </section>
</div>
<p class="note">Model: __MODEL__. A score at or above the needed value counts as packed.</p>
</main>
<script>
const items=__ITEMS__;
const list=document.getElementById('list'), file=document.getElementById('file'),
 go=document.getElementById('go'), result=document.getElementById('result'),
 preview=document.getElementById('preview'), hint=document.getElementById('hint');
for(const [key,label] of items){
 list.insertAdjacentHTML('beforeend',`<label class="item"><input type="checkbox" value="${key}" checked> ${label}</label>`);
}
file.addEventListener('change',()=>{
 const f=file.files[0]; if(!f) return;
 preview.src=URL.createObjectURL(f); preview.hidden=false; hint.hidden=true; go.disabled=false;
});
go.addEventListener('click',async()=>{
 const chosen=[...list.querySelectorAll('input:checked')].map(b=>b.value);
 go.disabled=true; result.className='off'; result.textContent='Checking...';
 try{
  const r=await fetch('/predict?items='+encodeURIComponent(chosen.join(',')),{method:'POST',body:file.files[0]});
  const d=await r.json(); if(!r.ok) throw new Error(d.error||r.statusText);
  const head=d.missing.length?`<p class="answer bad">Missing: ${d.missing.join(', ')}</p>`
   :'<p class="answer ok">Everything on your list is packed.</p>';
  const rows=d.items.map(i=>`<tr class="${i.on_list?'':'off'}"><td>${i.item}</td>
   <td class="${i.on_list&&!i.found?'missing':''}">${!i.on_list?'not on list':i.found?'packed':'MISSING'}</td>
   <td class="num">${i.score.toFixed(2)}</td><td class="num">${i.threshold.toFixed(2)}</td></tr>`).join('');
  result.className=''; result.innerHTML=head+`<table><tr><th>Item</th><th>Result</th>
   <th class="num">Score</th><th class="num">Needed</th></tr>${rows}</table>
   <p class="note">Checked in ${d.milliseconds} ms.</p>`;
 }catch(e){result.className='missing'; result.textContent='Error: '+e.message;}
 go.disabled=false;
});
</script></body></html>"""


def make_handler(detector: ClothingDetector, model_name: str):
    page = (
        PAGE.replace("__ITEMS__", json.dumps(list(LABELS.items())))
        .replace("__MODEL__", model_name)
        .encode("utf-8")
    )

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data: dict) -> None:
            self._send(status, json.dumps(data).encode("utf-8"), "application/json")

        def do_GET(self) -> None:
            if urlparse(self.path).path == "/":
                self._send(200, page, "text/html; charset=utf-8")
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            url = urlparse(self.path)
            if url.path != "/predict":
                return self._json(404, {"error": "not found"})
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_UPLOAD:
                return self._json(400, {"error": "send one photo of at most 25 MB"})
            requested = parse_qs(url.query).get("items", [""])[0].split(",")
            packing_list = [name for name in CLASS_NAMES if name in requested]
            try:
                self._json(200, analyse(detector, self.rfile.read(length), packing_list))
            except Exception as error:  # an unreadable file is the user's, not a crash
                self._json(400, {"error": f"could not read this photo ({type(error).__name__})"})

        def log_message(self, *args) -> None:  # keep the console quiet
            pass

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Travel Helper web demo.")
    parser.add_argument("--checkpoint", required=True, help="path to a saved detector")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to allow phones on the Wi-Fi")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default=None, help="'cpu' or 'cuda' (default: auto)")
    args = parser.parse_args(argv)

    detector = ClothingDetector.load(args.checkpoint, device=args.device)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(detector, Path(args.checkpoint).name))
    print(f"Travel Helper demo on http://localhost:{args.port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
