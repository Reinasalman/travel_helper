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
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#0b4f6c">
<title>Travel Helper · Pack with confidence</title>
<style>
:root{
 --ocean:#0b4f6c;--ocean-deep:#073449;--lagoon:#1b98a8;--sand:#f7efe2;--sand-deep:#eadcc4;
 --sunset:#f26b3a;--sunset-dark:#c8501f;--ink:#1d2a33;--muted:#5d6b75;--line:#e6dccb;
 --card:#fffdf8;--good:#1f8a5b;--good-bg:#e5f4ec;--bad:#c2412b;--bad-bg:#fde9e2;
 --radius:18px;--shadow:0 10px 30px rgba(7,52,73,.12)}
*{box-sizing:border-box}
html,body{margin:0}
body{font:16px/1.5 "Segoe UI",system-ui,-apple-system,sans-serif;color:var(--ink);background:var(--sand)}
a{color:inherit}
/* header */
.top{display:flex;align-items:center;justify-content:space-between;gap:12px;
 max-width:1080px;margin:0 auto;padding:16px 20px;color:#fff}
.brand{display:flex;align-items:center;gap:10px;font-weight:800;font-size:19px;letter-spacing:.2px}
.brand svg{width:30px;height:30px}
.top nav{display:flex;gap:18px;font-size:14px;opacity:.9}
.top nav span{white-space:nowrap}
@media(max-width:640px){.top nav{display:none}}
/* hero */
.hero{position:relative;overflow:hidden;color:#fff;padding-bottom:96px;
 background:linear-gradient(160deg,var(--ocean-deep) 0%,var(--ocean) 45%,var(--lagoon) 100%)}
.hero::after{content:"";position:absolute;left:0;right:0;bottom:-1px;height:70px;background:var(--sand);
 clip-path:path("M0,40 C240,80 480,0 720,30 C960,60 1200,10 1440,40 L1440,80 L0,80 Z");
 -webkit-clip-path:ellipse(75% 100% at 50% 100%);clip-path:ellipse(75% 100% at 50% 100%)}
.sun{position:absolute;right:8%;top:58px;width:120px;height:120px;border-radius:50%;
 background:radial-gradient(circle,#ffd29a 0%,#f8a35d 55%,rgba(242,107,58,0) 72%);opacity:.85}
.hero-inner{position:relative;z-index:1;max-width:1080px;margin:0 auto;padding:28px 20px 0}
.kicker{display:inline-block;background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.25);
 padding:5px 12px;border-radius:999px;font-size:13px;letter-spacing:.3px}
h1{font-size:clamp(30px,6vw,50px);line-height:1.08;margin:14px 0 12px;font-weight:800;max-width:640px}
.lead{font-size:clamp(16px,2.4vw,19px);max-width:560px;margin:0;opacity:.92}
.steps{display:flex;flex-wrap:wrap;gap:10px;margin-top:22px;font-size:14px}
.steps span{background:rgba(255,255,255,.12);padding:7px 12px;border-radius:10px}
.steps b{color:#ffd29a}
/* layout */
main{position:relative;z-index:2;max-width:1080px;margin:-70px auto 0;padding:0 16px 40px;
 display:grid;grid-template-columns:1.05fr .95fr;gap:20px;align-items:start}
@media(max-width:820px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:var(--radius);
 box-shadow:var(--shadow);padding:22px}
.card h2{display:flex;align-items:center;gap:10px;font-size:18px;margin:0 0 14px}
.num{display:inline-grid;place-items:center;width:28px;height:28px;border-radius:50%;
 background:var(--ocean);color:#fff;font-size:14px;font-weight:700;flex:none}
/* photo */
.drop{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;
 min-height:230px;border:2px dashed var(--sand-deep);border-radius:14px;background:#fbf6ec;
 cursor:pointer;text-align:center;padding:16px;transition:border-color .15s,background .15s}
.drop:hover,.drop:focus-within{border-color:var(--lagoon);background:#f3fafb}
.drop svg{width:46px;height:46px;color:var(--lagoon)}
.drop strong{font-size:16px}
.drop small{color:var(--muted)}
.drop img{max-width:100%;max-height:360px;border-radius:12px;display:block}
.drop img[hidden]{display:none}
main>*{min-width:0}
.change{display:none;margin:12px 0 4px;font-size:14px;color:var(--ocean);text-decoration:underline;cursor:pointer;
 background:none;border:0;padding:0;width:auto}
/* trip list */
.card h2.section-gap{margin-top:24px}
.chips{display:flex;flex-wrap:wrap;gap:8px}
.chip{position:relative}
.chip input{position:absolute;opacity:0;pointer-events:none}
.chip span{display:inline-flex;align-items:center;gap:6px;padding:9px 14px;border-radius:999px;
 border:1.5px solid var(--sand-deep);background:#fff;font-size:15px;cursor:pointer;user-select:none;
 transition:all .12s}
.chip span::before{content:"";width:8px;height:8px;border-radius:50%;background:var(--sand-deep)}
.chip input:checked+span{background:var(--ocean);border-color:var(--ocean);color:#fff}
.chip input:checked+span::before{background:#ffd29a}
.chip input:focus-visible+span{outline:3px solid var(--lagoon);outline-offset:2px}
.list-tools{display:flex;gap:14px;margin-top:10px;font-size:14px}
.list-tools button{background:none;border:0;color:var(--ocean);text-decoration:underline;padding:0;cursor:pointer;font:inherit;width:auto;margin:0}
/* button */
.go{display:flex;align-items:center;justify-content:center;gap:8px;width:100%;margin-top:22px;
 font:inherit;font-size:17px;font-weight:700;color:#fff;background:var(--sunset);border:0;border-radius:14px;
 padding:15px 18px;cursor:pointer;box-shadow:0 6px 16px rgba(242,107,58,.35);transition:background .15s,transform .05s}
.go:hover{background:var(--sunset-dark)}
.go:active{transform:translateY(1px)}
.go:disabled{background:#e9b7a2;box-shadow:none;cursor:default}
/* result */
.result-card{position:sticky;top:16px}
.empty{display:flex;flex-direction:column;align-items:center;text-align:center;gap:8px;color:var(--muted);padding:30px 10px}
.empty svg{width:64px;height:64px;color:var(--sand-deep)}
.verdict{border-radius:14px;padding:16px 18px;margin-bottom:16px}
.verdict.ok{background:var(--good-bg);color:var(--good)}
.verdict.bad{background:var(--bad-bg);color:var(--bad)}
.verdict b{display:block;font-size:20px;margin-bottom:2px}
.verdict p{margin:0;color:var(--ink)}
.rows{list-style:none;margin:0;padding:0}
.rows li{display:grid;grid-template-columns:1fr auto;align-items:center;gap:4px 12px;
 padding:10px 0;border-bottom:1px solid var(--line)}
.rows li:last-child{border-bottom:0}
.name{font-weight:600}
.tag{font-size:13px;font-weight:700;padding:3px 10px;border-radius:999px}
.tag.ok{background:var(--good-bg);color:var(--good)}
.tag.bad{background:var(--bad-bg);color:var(--bad)}
.tag.off{background:#f1ece2;color:var(--muted)}
.meter{grid-column:1/-1;position:relative;height:6px;border-radius:6px;background:#efe7d9}
.meter i{position:absolute;left:0;top:0;bottom:0;border-radius:6px;background:var(--lagoon)}
.meter u{position:absolute;top:-3px;width:2px;height:12px;background:var(--ink);opacity:.55}
.rows li.off .name{color:var(--muted);font-weight:500}
.rows li.off .meter i{background:#cfc5b4}
.legend{font-size:13px;color:var(--muted);margin-top:12px}
.spinner{width:34px;height:34px;border-radius:50%;border:4px solid var(--sand-deep);border-top-color:var(--sunset);
 animation:spin .8s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.error{background:var(--bad-bg);color:var(--bad);border-radius:12px;padding:14px}
footer{max-width:1080px;margin:0 auto;padding:6px 20px 30px;color:var(--muted);font-size:13px;
 display:flex;flex-wrap:wrap;gap:6px 18px;justify-content:space-between}
@media(max-width:640px){.card{padding:18px}.drop{min-height:190px}.result-card{position:static}}
@media(prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important}}
</style></head><body>
<header class="hero">
 <div class="sun" aria-hidden="true"></div>
 <div class="top">
  <div class="brand">
   <svg viewBox="0 0 32 32" aria-hidden="true"><rect x="5" y="9" width="22" height="18" rx="4" fill="#f26b3a"/>
    <path d="M12 9V6.5A2.5 2.5 0 0 1 14.5 4h3A2.5 2.5 0 0 1 20 6.5V9" fill="none" stroke="#ffd29a" stroke-width="2.2"/>
    <path d="M5 16h22" stroke="#ffd29a" stroke-width="2"/></svg>
   Travel Helper</div>
  <nav aria-label="How it works"><span>📷 Snap</span><span>🧳 Check</span><span>✈️ Go</span></nav>
 </div>
 <div class="hero-inner">
  <span class="kicker">Your packing check before every trip</span>
  <h1>Leave with everything you planned to pack.</h1>
  <p class="lead">Take one photo of your open suitcase. We compare it with your trip list and tell you what is still missing.</p>
  <div class="steps"><span><b>1</b> Photo of your bag</span><span><b>2</b> Pick your trip list</span><span><b>3</b> See what's missing</span></div>
 </div>
</header>

<main>
 <section class="card" aria-labelledby="pack">
  <h2 id="pack"><span class="num">1</span>Your suitcase</h2>
  <label class="drop" id="drop">
   <input id="file" type="file" accept="image/*" hidden>
   <svg id="camera" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true">
    <path d="M4 8h3l2-3h6l2 3h3a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1z"/><circle cx="12" cy="13.5" r="3.8"/></svg>
   <strong id="hint">Take a photo or choose one</strong>
   <small id="sub">Open bag, clothes in view, good light</small>
   <img id="preview" alt="Your photo" hidden>
  </label>
  <button class="change" id="change" type="button">Use another photo</button>

  <h2 class="section-gap"><span class="num">2</span>Your trip list</h2>
  <div class="chips" id="list" role="group" aria-label="Items you plan to pack"></div>
  <div class="list-tools"><button type="button" id="all">Select all</button><button type="button" id="none">Clear</button></div>

  <button class="go" id="go" disabled>
   <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true"><path d="M20 6 9 17l-5-5"/></svg>
   Check my bag</button>
 </section>

 <section class="card result-card" aria-labelledby="res">
  <h2 id="res"><span class="num">3</span>Your packing check</h2>
  <div id="result" aria-live="polite">
   <div class="empty">
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
     <rect x="4" y="7" width="16" height="13" rx="3"/><path d="M9 7V5.5A1.5 1.5 0 0 1 10.5 4h3A1.5 1.5 0 0 1 15 5.5V7M4 12h16"/></svg>
    <div>Add a photo and press <b>Check my bag</b>.<br>Your result appears here.</div>
   </div>
  </div>
 </section>
</main>

<footer><span>Travel Helper · course project demo</span><span>Model: __MODEL__</span></footer>

<script>
const items=__ITEMS__;
const $=id=>document.getElementById(id);
const list=$('list'),file=$('file'),go=$('go'),result=$('result'),preview=$('preview');
for(const [key,label] of items){
 list.insertAdjacentHTML('beforeend',`<label class="chip"><input type="checkbox" value="${key}" checked><span>${label}</span></label>`);
}
const boxes=()=>[...list.querySelectorAll('input')];
const refresh=()=>{go.disabled=!file.files[0]||!boxes().some(b=>b.checked)};
list.addEventListener('change',refresh);
$('all').onclick=()=>{boxes().forEach(b=>b.checked=true);refresh()};
$('none').onclick=()=>{boxes().forEach(b=>b.checked=false);refresh()};
$('change').onclick=()=>file.click();
file.addEventListener('change',()=>{
 const f=file.files[0]; if(!f) return;
 preview.src=URL.createObjectURL(f); preview.hidden=false;
 ['camera','hint','sub'].forEach(id=>$(id).style.display='none');
 $('change').style.display='inline-block'; refresh();
});
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
go.addEventListener('click',async()=>{
 const chosen=boxes().filter(b=>b.checked).map(b=>b.value);
 go.disabled=true;
 result.innerHTML='<div class="empty"><div class="spinner"></div><div>Checking your bag…</div></div>';
 if(window.innerWidth<820) $('res').scrollIntoView({behavior:'smooth'});
 try{
  const r=await fetch('/predict?items='+encodeURIComponent(chosen.join(',')),{method:'POST',body:file.files[0]});
  const d=await r.json(); if(!r.ok) throw new Error(d.error||r.statusText);
  const n=d.missing.length;
  const head=n?`<div class="verdict bad"><b>${n} item${n>1?'s':''} missing</b><p>Don't forget: ${d.missing.map(esc).join(', ')}.</p></div>`
   :'<div class="verdict ok"><b>All packed!</b><p>Everything on your list is in the photo. Bon voyage.</p></div>';
  const order=[...d.items].sort((a,b)=>(b.on_list-a.on_list)||((a.on_list&&!a.found)?-1:0)-((b.on_list&&!b.found)?-1:0));
  const rows=order.map(i=>{
   const state=!i.on_list?['off','not on list']:i.found?['ok','packed']:['bad','missing'];
   return `<li class="${i.on_list?'':'off'}"><span class="name">${esc(i.item)}</span><span class="tag ${state[0]}">${state[1]}</span>
    <span class="meter" title="score ${i.score.toFixed(2)}, needed ${i.threshold.toFixed(2)}"><i style="width:${Math.round(i.score*100)}%"></i><u style="left:${Math.round(i.threshold*100)}%"></u></span></li>`;
  }).join('');
  result.innerHTML=head+`<ul class="rows">${rows}</ul>
   <p class="legend">Bar: how sure the model is that the item is in the photo. Line: the level it needs to count as packed. Checked in ${d.milliseconds} ms.</p>`;
 }catch(e){result.innerHTML=`<div class="error">Sorry, that didn't work: ${esc(e.message)}</div>`}
 refresh();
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
