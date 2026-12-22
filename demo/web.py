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
 --ocean:#0b4f6c;--ocean-deep:#062f42;--lagoon:#178a99;--sky:#7cc4cf;--sand:#f7efe2;--sand-deep:#e4d4b8;
 --sunset:#b8481b;--sunset-hover:#9a3a13;--gold:#ffd29a;--ink:#1b2730;--muted:#4b5862;--line:#e3d7c3;
 --card:#fffdf8;--good:#17704a;--good-bg:#e3f3ea;--bad:#a8321f;--bad-bg:#fde8e0;--warn:#874200;--warn-bg:#fff0d4;
 --radius:20px;--shadow:0 14px 34px rgba(6,47,66,.14)}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
html,body{margin:0}
body{font:16px/1.5 "Segoe UI",system-ui,-apple-system,sans-serif;color:var(--ink);background:var(--sand)}
button{font:inherit}
:focus-visible{outline:3px solid var(--lagoon);outline-offset:3px;border-radius:8px}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}

/* ---------- hero ---------- */
.hero{position:relative;color:#fff;overflow:hidden;
 background:linear-gradient(175deg,var(--ocean-deep) 0%,var(--ocean) 48%,#1a7f8f 100%)}
.top{position:relative;z-index:2;display:flex;align-items:center;justify-content:space-between;
 max-width:1120px;margin:0 auto;padding:18px 20px}
.brand{display:flex;align-items:center;gap:10px;font-weight:800;font-size:19px;color:#fff;text-decoration:none}
.brand svg{width:32px;height:32px}
.cta-link{color:#fff;text-decoration:none;font-weight:600;font-size:15px;border:1.5px solid rgba(255,255,255,.55);
 padding:8px 16px;border-radius:999px;min-height:44px;display:inline-flex;align-items:center}
.cta-link:hover{background:rgba(255,255,255,.12)}
.hero-grid{position:relative;z-index:2;max-width:1120px;margin:0 auto;padding:0 20px 96px;
 display:grid;grid-template-columns:1.05fr .95fr;gap:24px;align-items:center}
.kicker{display:inline-flex;align-items:center;gap:8px;background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.28);
 padding:6px 12px;border-radius:999px;font-size:14px}
h1{font-size:clamp(32px,5vw,48px);line-height:1.05;margin:12px 0 10px;font-weight:800;letter-spacing:-.5px}
h1 em{font-style:normal;color:var(--gold)}
.lead{font-size:clamp(16px,2.2vw,19px);margin:0;max-width:520px;color:#e7f3f5}
.trust{display:flex;flex-wrap:wrap;gap:8px 18px;margin-top:16px;font-size:14px;color:#d6ecef}
.trust span{display:inline-flex;align-items:center;gap:6px}
.trust svg{width:18px;height:18px;color:var(--gold)}
.scene{width:100%;height:auto;max-height:230px}
.plane{animation:fly 7s ease-in-out infinite}
.cloud{animation:drift 14s ease-in-out infinite alternate}
@keyframes fly{0%,100%{transform:translate(0,0)}50%{transform:translate(10px,-8px)}}
@keyframes drift{to{transform:translateX(24px)}}
.wave{position:absolute;left:0;right:0;bottom:-1px;width:100%;height:90px;display:block;z-index:1}
@media(max-width:820px){
 .hero-grid{grid-template-columns:1fr;padding-bottom:110px}
 .scene{max-height:120px;order:-1;margin-bottom:-8px}
 .kicker,.trust{display:none}
 h1{font-size:30px;margin:6px 0 8px}
 .cta-link{display:none}}

/* ---------- layout ---------- */
main{position:relative;z-index:3;max-width:1120px;margin:-76px auto 0;padding:0 16px 32px;
 display:grid;grid-template-columns:1fr 1fr;gap:22px;align-items:start}
main>*{min-width:0}
@media(max-width:820px){main{grid-template-columns:1fr;margin-top:-90px;padding-bottom:90px}}
.card{background:var(--card);border:1px solid var(--line);border-radius:var(--radius);box-shadow:var(--shadow);padding:22px}
.card h2{display:flex;align-items:center;gap:10px;font-size:19px;margin:0 0 14px}
.card h2.gap{margin-top:26px}
.num{display:inline-grid;place-items:center;width:30px;height:30px;border-radius:50%;
 background:var(--ocean);color:#fff;font-size:15px;font-weight:700;flex:none}

/* ---------- photo ---------- */
.photo{position:relative;width:100%;border-radius:16px;overflow:hidden;background:#fbf6ec;border:2px dashed var(--sand-deep);
 aspect-ratio:4/3;display:grid;place-items:center;text-align:center;cursor:pointer;font:inherit;color:inherit;padding:0;
 transition:border-color .15s,background .15s}
.photo:hover{border-color:var(--lagoon);background:#f1f8f9}
.photo.has{cursor:default}
.photo.drag{border-color:var(--lagoon);background:#e6f4f6}
@media(min-width:821px){.photo{aspect-ratio:16/9;max-height:250px}}
.change{position:absolute;right:10px;bottom:10px;display:none;align-items:center;gap:6px;min-height:40px;padding:6px 14px;
 border-radius:999px;border:0;background:rgba(6,47,66,.82);color:#fff;font-weight:600;cursor:pointer}
.photo-wrap{position:relative}
.photo-wrap.has .change{display:inline-flex}
.photo.has{border:0;background:#22323b}
.photo img{width:100%;height:100%;object-fit:cover;display:block}
.photo img[hidden],.empty-photo[hidden]{display:none}
.empty-photo{padding:18px;display:flex;flex-direction:column;align-items:center;gap:6px}
.empty-photo svg{width:52px;height:52px;color:var(--lagoon)}
.empty-photo strong{font-size:17px}
.empty-photo small{color:var(--muted);font-size:14px}
.scan{position:absolute;left:0;right:0;height:3px;top:0;background:linear-gradient(90deg,transparent,var(--gold),transparent);
 box-shadow:0 0 18px 6px rgba(255,210,154,.55);display:none}
.checking .scan{display:block;animation:scan 1.4s ease-in-out infinite alternate}
@keyframes scan{to{top:calc(100% - 3px)}}
.photo-actions{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:12px}
.btn-soft{white-space:nowrap;display:inline-flex;align-items:center;justify-content:center;gap:8px;min-height:48px;padding:10px 14px;
 border-radius:12px;border:1.5px solid var(--ocean);background:#fff;color:var(--ocean);font-weight:600;cursor:pointer}
.btn-soft:hover{background:#eef7f8}
.btn-soft svg{width:20px;height:20px}

/* ---------- trip list ---------- */
.chips{display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:8px}
.chip{position:relative}
.chip input{position:absolute;opacity:0;pointer-events:none}
.chip input+span{display:flex;align-items:center;gap:8px;min-height:48px;padding:8px 12px;border-radius:12px;
 border:1.5px solid var(--sand-deep);background:#fff;cursor:pointer;user-select:none;transition:background .12s,border-color .12s}
.chip .ico{width:24px;height:24px;flex:none;color:var(--ocean)}
.chip .tick{margin-left:auto;width:20px;height:20px;border-radius:6px;border:2px solid #9c8c72;display:grid;place-items:center}
.chip .tick svg{width:14px;height:14px;opacity:0}
.chip input:checked+span{background:#e8f3f5;border-color:var(--ocean)}
.chip input:checked+span .tick{background:var(--ocean);border-color:var(--ocean);color:#fff}
.chip input:checked+span .tick svg{opacity:1}
.chip input:focus-visible+span{outline:3px solid var(--lagoon);outline-offset:2px}
.trips{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 12px}
.trip{min-height:44px;padding:8px 14px;border-radius:999px;border:1.5px solid var(--sand-deep);background:#fff;color:var(--ink);
 font-weight:600;cursor:pointer}
.trip[aria-pressed="true"]{background:var(--ocean);border-color:var(--ocean);color:#fff}
.list-bar{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-top:10px;flex-wrap:wrap}
.count{color:var(--muted);font-size:15px}
.links{display:flex;gap:6px}
.link{min-height:44px;padding:0 12px;border:0;background:none;color:var(--ocean);font-weight:600;text-decoration:underline;cursor:pointer;border-radius:8px}

/* ---------- main action ---------- */
.go{display:flex;align-items:center;justify-content:center;gap:10px;width:100%;margin-top:22px;min-height:56px;
 font-size:18px;font-weight:700;color:#fff;background:var(--sunset);border:0;border-radius:14px;cursor:pointer;
 box-shadow:0 8px 18px rgba(184,72,27,.3);transition:background .15s,transform .05s}
.go:hover{background:var(--sunset-hover)}
.go:active{transform:translateY(1px)}
.go:disabled{background:#e6d8c5;color:#5c4f40;box-shadow:none;cursor:not-allowed}
.go svg{width:22px;height:22px}
@media(max-width:820px){.go{position:sticky;bottom:calc(12px + env(safe-area-inset-bottom));z-index:5;box-shadow:0 10px 24px rgba(6,47,66,.28)}}
.hint{margin:10px 0 0;text-align:center;color:var(--muted);font-size:15px}

/* ---------- result: boarding pass ---------- */
.pass{position:sticky;top:16px;padding:0;overflow:hidden}
@media(max-width:820px){.pass{position:static}}
.pass-head{scroll-margin-top:12px;display:flex;align-items:center;justify-content:space-between;gap:12px;padding:18px 22px;
 background:var(--ocean);color:#fff}
.pass-head h2{margin:0;color:#fff;font-size:19px}
.pass.idle .pass-head{background:#557887}
.pass.idle .pass-body{opacity:.92}
.pass.bad .pass-head{background:#8a4a12}
.pass.ok .pass-head{background:var(--good)}
.pass-head .num{background:var(--gold);color:var(--ocean-deep)}
.pass-code{font:700 13px/1 ui-monospace,Consolas,monospace;letter-spacing:2px;opacity:.85}
.perf{position:relative;height:0;border-top:2px dashed var(--line);margin:0 22px}
.perf::before,.perf::after{content:"";position:absolute;top:-13px;width:24px;height:24px;border-radius:50%;background:var(--sand)}
.perf::before{left:-35px}.perf::after{right:-35px}
.pass-body{padding:22px}
.waiting{display:flex;flex-direction:column;align-items:center;text-align:center;gap:10px;color:var(--muted);padding:8px 0 4px}
.sample{width:100%;border:1.5px dashed var(--sand-deep);border-radius:14px;padding:14px;text-align:left;color:var(--muted);background:#fbf6ec}
.sample b{color:var(--muted)}
.sample small{display:block;color:var(--muted);font-size:13px;font-weight:700;letter-spacing:.6px;text-transform:uppercase;margin-bottom:4px}

.thumb{width:64px;height:64px;border-radius:12px;object-fit:cover;border:3px solid #fff;box-shadow:0 4px 12px rgba(6,47,66,.2)}
.conf{font-size:13px;font-weight:700;padding:3px 9px;border-radius:999px;text-align:center}
.conf.hi{background:var(--good-bg);color:var(--good)}.conf.lo{background:#fff1d6;color:#7a4a05}
.summary{display:grid;grid-template-columns:auto 1fr;gap:18px;align-items:center;margin-bottom:18px}
.ring{width:96px;height:96px}
.ring circle{fill:none;stroke-width:10}
.ring .track{stroke:#efe5d4}
.pass.bad .ring .fill{stroke:#c77a1c}
.ring .fill{stroke:var(--good);stroke-linecap:round;transform:rotate(-90deg);transform-origin:50% 50%;
 transition:stroke-dashoffset .9s ease}
.ring text{font:800 22px "Segoe UI",system-ui,sans-serif;fill:var(--ink)}
.ring .small{font:600 11px "Segoe UI",system-ui,sans-serif;fill:var(--muted)}
.verdict{font-size:clamp(22px,3vw,28px);font-weight:800;margin:0 0 4px;line-height:1.2}
.verdict.bad{color:var(--warn)}.verdict.ok{color:var(--good)}
.verdict-sub{margin:0;color:var(--muted)}
.answer{margin:6px 0 0;font-size:17px;font-weight:700;color:var(--ink)}
.group-title svg{width:18px;height:18px}
.group-title{display:flex;align-items:center;gap:8px;font-size:15px;font-weight:700;margin:16px 0 8px;color:var(--muted);text-transform:uppercase;letter-spacing:.6px}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(158px,1fr));gap:8px;list-style:none;margin:0;padding:0}
.tile{display:flex;align-items:center;gap:8px;padding:12px;border-radius:12px;font-weight:700;
 opacity:0;transform:translateY(8px);animation:up .35s ease forwards}
.tile svg{width:26px;height:26px;flex:none}
button.tile{width:100%;border:0;font:inherit;font-weight:700;text-align:left;cursor:pointer}
button.tile:hover{filter:brightness(.97)}
.fix-hint{font-size:14px;color:var(--muted);margin:6px 0 0}
.tile.bad{background:var(--warn-bg);color:var(--warn)}
.tile.ok{background:var(--good-bg);color:var(--good)}
@keyframes up{to{opacity:1;transform:none}}
.stamp{display:inline-block;margin:6px 0 2px;padding:6px 14px;border:3px solid var(--good);border-radius:10px;color:var(--good);
 font-weight:900;letter-spacing:2px;transform:rotate(-6deg);animation:stamp .45s cubic-bezier(.2,1.6,.4,1) both}
@keyframes stamp{from{transform:rotate(-6deg) scale(1.8);opacity:0}}
details{margin-top:18px;border-top:1px solid var(--line);padding-top:12px}
summary{cursor:pointer;font-weight:600;color:var(--ocean);min-height:44px;display:flex;align-items:center}
.bars{list-style:none;margin:6px 0 0;padding:0}
.bars li{display:grid;grid-template-columns:100px 1fr 84px;gap:10px;align-items:center;padding:6px 0;font-size:15px}
.meter{position:relative;height:8px;border-radius:8px;background:#efe5d4}
.meter i{position:absolute;left:0;top:0;bottom:0;border-radius:8px;background:var(--lagoon)}
.meter u{position:absolute;top:-4px;width:2px;height:16px;background:var(--ink)}
.bars .val{font-variant-numeric:tabular-nums;color:var(--muted);font-size:14px}
.note{color:var(--muted);font-size:14px;margin:8px 0 0}
.actions{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:18px}
.actions .btn-soft{width:100%}
.btn-main{background:var(--ocean);color:#fff;border-color:var(--ocean)}
.btn-main:hover{background:var(--ocean-deep)}
.caveat{margin:14px 0 0;font-size:14px;color:var(--muted)}
.stub{display:flex;align-items:center;justify-content:space-between;gap:14px;margin-top:18px;padding-top:14px;
 border-top:2px dashed var(--line);font:700 12px/1.3 ui-monospace,Consolas,monospace;letter-spacing:1.5px;color:var(--muted)}
.barcode{width:132px;height:34px;flex:none;background:repeating-linear-gradient(90deg,var(--ink) 0 2px,transparent 2px 4px,
 var(--ink) 4px 5px,transparent 5px 8px,var(--ink) 8px 11px,transparent 11px 13px)}
.gate{display:inline-block;padding:3px 10px;border-radius:999px;font-weight:800;letter-spacing:1px}
.gate.ok{background:var(--good-bg);color:var(--good)}.gate.bad{background:var(--warn-bg);color:var(--warn)}
.unsure{margin-left:auto;white-space:nowrap;font-size:13px;font-weight:800;padding:2px 9px;border-radius:999px;background:#fff;border:1.5px solid currentColor}
.error{background:var(--bad-bg);color:var(--bad);border-radius:12px;padding:14px;font-weight:600}
footer{max-width:1120px;margin:0 auto;padding:8px 20px 34px;color:var(--muted);font-size:14px;text-align:center}
@media(max-width:600px){.card{padding:18px}.pass-body{padding:18px}.pass-head{padding:16px 18px}
 .summary{grid-template-columns:1fr;justify-items:center;text-align:center}}
.card.pass{padding:0}
@media(max-width:600px){.pass-code{display:none}.sample{display:none}.bars li{grid-template-columns:1fr auto}.bars .meter{grid-column:1/-1;order:3}
.chip input+span{padding:8px 10px;gap:6px}.btn-soft{padding:10px 8px;font-size:15px}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}.tile{opacity:1;transform:none}html{scroll-behavior:auto}}
</style></head><body>

<svg width="0" height="0" style="position:absolute" aria-hidden="true">
 <symbol id="i-t_shirt" viewBox="0 0 24 24"><path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" d="M8.5 3.5 4 6.5l2 3.5 2-1v11.5h8V9l2 1 2-3.5-4.5-3c-.8 1.4-2 2-3.5 2s-2.7-.6-3.5-2z"/></symbol>
 <symbol id="i-trousers" viewBox="0 0 24 24"><path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" d="M7 3h10l1.2 18h-4.4L12 9.5 10.2 21H5.8zM7 6h10"/></symbol>
 <symbol id="i-shorts" viewBox="0 0 24 24"><path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" d="M5.5 5h13l1.2 11h-5.4L12 10.5 9.7 16H4.3zM5.5 8h13"/></symbol>
 <symbol id="i-sweater" viewBox="0 0 24 24"><path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" d="M9 3.5c.6 1.3 1.7 2 3 2s2.4-.7 3-2l4.5 2.5L21 17h-3v3.5H6V17H3l1.5-11zM6 17V9m12 8V9M6 18h12"/></symbol>
 <symbol id="i-jacket" viewBox="0 0 24 24"><path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" d="M8.5 3 12 6l3.5-3L20 6.5 18 10v11H6V10L4 6.5zM12 6v15m-3-7h1.5m3 0H15"/></symbol>
 <symbol id="i-socks" viewBox="0 0 24 24"><path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" d="M9 3h5.5v9l3.8 3.6a2.9 2.9 0 0 1-4.1 4.2L9 14.8zM9 6.5h5.5"/></symbol>
 <symbol id="i-underwear" viewBox="0 0 24 24"><path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" d="M3.5 7h17v3c-3.4.3-5.6 3-6.4 7H9.9C9.1 13 6.9 10.3 3.5 10zM3.5 9.5h17"/></symbol>
 <symbol id="i-shoes" viewBox="0 0 24 24"><path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" d="M3 15.5 4.5 8l4 .8c.8 2 2.6 3.3 5.5 3.6l5 .6c1.4.2 2 1.4 2 2.6V17H3zM3 17h18"/></symbol>
 <symbol id="i-check" viewBox="0 0 24 24"><path fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" d="m5 12.5 4.5 4.5L19 7.5"/></symbol>
 <symbol id="i-camera" viewBox="0 0 24 24"><path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" d="M4 8h3l2-3h6l2 3h3a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1z"/><circle cx="12" cy="13.5" r="3.8" fill="none" stroke="currentColor" stroke-width="1.8"/></symbol>
 <symbol id="i-image" viewBox="0 0 24 24"><rect x="3" y="4.5" width="18" height="15" rx="2" fill="none" stroke="currentColor" stroke-width="1.8"/><path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" d="m3 16 5-5 4 4 3-3 6 6"/><circle cx="15.5" cy="8.5" r="1.5" fill="currentColor"/></symbol>
</svg>

<header class="hero">
 <div class="top">
  <a class="brand" href="#">
   <svg viewBox="0 0 32 32" aria-hidden="true"><rect x="5" y="9" width="22" height="18" rx="4" fill="#e0703f"/>
    <path d="M12 9V6.5A2.5 2.5 0 0 1 14.5 4h3A2.5 2.5 0 0 1 20 6.5V9" fill="none" stroke="#ffd29a" stroke-width="2.2"/>
    <path d="M5 16h22" stroke="#ffd29a" stroke-width="2"/></svg>
   Travel Helper</a>
  <a class="cta-link" href="#suitcase">Start packing check</a>
 </div>
 <div class="hero-grid">
  <div>
   <span class="kicker">Your last check before the airport</span>
   <h1>Pack once. <em>Forget nothing.</em></h1>
   <p class="lead">Snap your open suitcase, tick your trip list, and see in seconds what's still missing.</p>
   <div class="trust">
    <span><svg><use href="#i-check"/></svg>One photo</span>
    <span><svg><use href="#i-check"/></svg><span><span id="n-items">8</span> essentials checked</span></span>
    <span><svg><use href="#i-check"/></svg>Photos never stored</span>
   </div>
  </div>
  <svg class="scene" viewBox="0 0 520 330" role="img" aria-label="Plane flying over mountains and the sea at sunset">
   <defs>
    <radialGradient id="sun" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#fff1d6"/><stop offset=".55" stop-color="#ffc27a"/><stop offset="1" stop-color="#f08a4b" stop-opacity="0"/></radialGradient>
    <linearGradient id="sea" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#2aa3b2"/><stop offset="1" stop-color="#0d5f76"/></linearGradient>
   </defs>
   <circle cx="360" cy="150" r="110" fill="url(#sun)"/>
   <g class="cloud" fill="#ffffff" opacity=".85"><ellipse cx="110" cy="70" rx="46" ry="14"/><ellipse cx="135" cy="58" rx="28" ry="14"/></g>
   <g class="cloud" fill="#ffffff" opacity=".6" style="animation-duration:18s"><ellipse cx="430" cy="48" rx="38" ry="11"/><ellipse cx="450" cy="39" rx="20" ry="10"/></g>
   <path d="M40 120 C140 40 280 60 420 95" fill="none" stroke="#ffd29a" stroke-width="2.5" stroke-dasharray="2 10" stroke-linecap="round" opacity=".9"/>
   <g class="plane"><g transform="translate(410 82) rotate(12)">
    <path d="M0 8 L40 4 Q50 3 52 8 Q50 13 40 12 L0 9z" fill="#fff"/>
    <path d="M22 8 L10 -8 L16 -8 L32 7z M22 9 L12 22 L18 22 L32 10z M2 8 L-4 0 L1 0 L8 7z" fill="#fff"/></g></g>
   <path d="M0 250 L80 170 L130 210 L200 130 L270 205 L330 160 L410 230 L470 185 L520 220 L520 330 L0 330z" fill="#0f6a7d" opacity=".9"/>
   <path d="M200 130 l-22 25 l12 -4 l10 10 l10 -10 l12 4z" fill="#fff" opacity=".9"/>
   <path d="M0 270 L60 225 L120 255 L190 205 L260 250 L330 215 L400 262 L470 230 L520 250 L520 330 L0 330z" fill="#0a5266"/>
   <rect x="0" y="282" width="520" height="48" fill="url(#sea)"/>
   <path d="M30 300 h40 M120 312 h60 M250 298 h50 M380 310 h70" stroke="#bfe7ec" stroke-width="3" stroke-linecap="round" opacity=".7"/>
   <g fill="#06384a"><path d="M455 282 q3-40 -6-62 q10 20 8 62z"/><path d="M449 222 q-22 -6 -34 6 q18 -2 34 -4z M449 222 q20 -10 34 0 q-18 0 -34 2z M449 222 q-8 -18 -26 -20 q14 8 24 22z M449 222 q12 -16 30 -14 q-16 4 -28 16z"/></g>
  </svg>
 </div>
 <svg class="wave" viewBox="0 0 1440 90" preserveAspectRatio="none" aria-hidden="true">
  <path d="M0 50 C240 95 480 10 720 40 C960 70 1200 15 1440 45 L1440 90 L0 90z" fill="#f7efe2"/></svg>
</header>

<main>
 <section class="card" id="suitcase" aria-labelledby="h-photo">
  <h2 id="h-photo"><span class="num">1</span>Photo of your open suitcase</h2>
  <div class="photo-wrap" id="photo-wrap">
  <div class="photo" id="photo" role="button" tabindex="0" aria-label="Add a photo of your bag">
   <div class="empty-photo" id="empty-photo">
    <svg aria-hidden="true"><use href="#i-camera"/></svg>
    <strong>Tap to add a photo of your bag</strong>
    <small>Clothes in view, good light, from above</small>
   </div>
   <img id="preview" alt="Your suitcase photo" hidden>
   <div class="scan" aria-hidden="true"></div>
  </div>
  <button class="change" type="button" id="change"><svg width="16" height="16" aria-hidden="true"><use href="#i-image"/></svg>Change photo</button>
  </div>
  <div class="photo-actions">
   <button class="btn-soft" type="button" id="take"><svg aria-hidden="true"><use href="#i-camera"/></svg>Take photo</button>
   <button class="btn-soft" type="button" id="pick"><svg aria-hidden="true"><use href="#i-image"/></svg>Choose photo</button>
  </div>
  <input id="file-camera" type="file" accept="image/*" capture="environment" hidden>
  <input id="file-pick" type="file" accept="image/*" hidden>

  <h2 class="gap" id="h-list"><span class="num">2</span>Your trip list</h2>
  <div class="trips" role="group" aria-label="Trip type">
   <button class="trip" type="button" data-trip="all" aria-pressed="true">Everything</button>
   <button class="trip" type="button" data-trip="beach" aria-pressed="false">Beach</button>
   <button class="trip" type="button" data-trip="city" aria-pressed="false">City break</button>
   <button class="trip" type="button" data-trip="ski" aria-pressed="false">Ski</button>
   <button class="trip" type="button" data-trip="business" aria-pressed="false">Business</button>
  </div>
  <div class="chips" id="list" role="group" aria-labelledby="h-list"></div>
  <div class="list-bar">
   <span class="count" id="count" aria-live="polite"></span>
   <span class="links"><button class="link" type="button" id="all">Select all</button><button class="link" type="button" id="none">Clear</button></span>
  </div>

  <button class="go" id="go" disabled><svg aria-hidden="true"><use href="#i-check"/></svg>Check my bag</button>
  <p class="hint" id="hint">Add a photo to continue.</p>
 </section>

 <section class="card pass idle" id="pass" aria-labelledby="h-result">
  <div class="pass-head"><h2 id="h-result" tabindex="-1"><span class="num">3</span>Your packing pass</h2><span class="pass-code" id="pass-code" aria-hidden="true">TRV · 8 ITEMS</span></div>
  <div class="perf" aria-hidden="true"></div>
  <p class="sr" id="status" role="status"></p>
  <div class="pass-body" id="result">
   <div class="waiting">
    <div>Your result appears here: what's packed, and what you still need to add.</div>
    <div class="sample" aria-hidden="true"><small>Preview · not a real result</small><b>Still to pack: socks, shoes</b><br>6 of 8 packed</div>
   </div>
  </div>
 </section>
</main>

<footer>Travel Helper · a course project demo · your photo is checked by the demo laptop and never stored</footer>

<script>
const items=__ITEMS__;
const $=id=>document.getElementById(id);
const list=$('list'),go=$('go'),result=$('result'),preview=$('preview'),photo=$('photo');
let chosenFile=null;
const icon=(key,cls='')=>`<svg class="${cls}" aria-hidden="true"><use href="#i-${key}"/></svg>`;
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const label=Object.fromEntries(items);
for(const [key,name] of items){
 list.insertAdjacentHTML('beforeend',`<label class="chip"><input type="checkbox" value="${key}" checked>
  <span>${icon(key,'ico')}${name}<span class="tick">${icon('check')}</span></span></label>`);
}
const boxes=()=>[...list.querySelectorAll('input')];
$('n-items').textContent=items.length;
function refresh(){
 const n=boxes().filter(b=>b.checked).length;
 $('pass-code').textContent=`TRV · ${n} ITEM${n===1?'':'S'}`;
 $('count').textContent=`${n} of ${items.length} on your list`;
 go.disabled=!chosenFile||!n;
 $('hint').textContent=!chosenFile?'Add a photo to continue.':!n?'Pick at least one item.':'Ready when you are.';
}
list.addEventListener('change',()=>{trip='custom';document.querySelectorAll('.trip').forEach(x=>x.setAttribute('aria-pressed','false'));refresh()});
$('all').onclick=()=>{boxes().forEach(b=>b.checked=true);document.querySelector('[data-trip=all]').click()};
$('none').onclick=()=>{boxes().forEach(b=>b.checked=false);trip='custom';document.querySelectorAll('.trip').forEach(x=>x.setAttribute('aria-pressed','false'));refresh()};
$('take').onclick=()=>$('file-camera').click();
const openPicker=()=>{if(!chosenFile) $('file-pick').click()};
photo.addEventListener('click',openPicker);
photo.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();chosenFile?$('file-pick').click():openPicker()}});
$('change').onclick=e=>{e.stopPropagation();$('file-pick').click()};
['dragenter','dragover'].forEach(ev=>photo.addEventListener(ev,e=>{e.preventDefault();photo.classList.add('drag')}));
['dragleave','drop'].forEach(ev=>photo.addEventListener(ev,e=>{e.preventDefault();photo.classList.remove('drag')}));
photo.addEventListener('drop',e=>{const f=e.dataTransfer.files[0]; if(f&&f.type.startsWith('image/')) usePhoto(f)});
function usePhoto(f){
 chosenFile=f; preview.src=URL.createObjectURL(f); preview.hidden=false;
 $('empty-photo').hidden=true; photo.classList.add('has'); $('photo-wrap').classList.add('has'); photo.setAttribute('aria-label','Your suitcase photo'); refresh();
}
const TRIPS={all:items.map(i=>i[0]),beach:['t_shirt','shorts','underwear','shoes'],
 city:['t_shirt','trousers','sweater','socks','underwear','shoes'],
 ski:['trousers','sweater','jacket','socks','underwear','shoes'],
 business:['t_shirt','trousers','jacket','socks','underwear','shoes']};
const TRIP_NAMES={all:'Everything',beach:'Beach',city:'City break',ski:'Ski',business:'Business',custom:'Custom'};
let trip='all';
document.querySelectorAll('.trip').forEach(b=>b.onclick=()=>{
 trip=b.dataset.trip;
 document.querySelectorAll('.trip').forEach(x=>x.setAttribute('aria-pressed',x===b));
 boxes().forEach(x=>x.checked=TRIPS[trip].includes(x.value)); refresh();
});
const EMPTY=result.innerHTML;
function reset(){
 chosenFile=null; preview.hidden=true; preview.removeAttribute('src'); $('empty-photo').hidden=false;
 photo.classList.remove('has'); $('photo-wrap').classList.remove('has'); for(const i of [$('file-camera'),$('file-pick')]) i.value='';
 result.innerHTML=EMPTY; $('pass').className='card pass idle'; refresh(); $('suitcase').scrollIntoView({behavior:'smooth'}); photo.focus({preventScroll:true});
}
$('pick').onclick=()=>$('file-pick').click();
for(const input of [$('file-camera'),$('file-pick')]){
 input.addEventListener('change',()=>{
  const f=input.files[0]; if(f) usePhoto(f);
 });
}
let lastResult=null, overrides=new Set();
function render(){
 const d=lastResult;
 const onList=d.items.filter(i=>i.on_list);
 const isPacked=i=>i.found||overrides.has(i.item);
 const packed=onList.filter(isPacked), missing=onList.filter(i=>!isPacked(i));
 const unsure=i=>Math.abs(i.score-i.threshold)<0.15?'<span class="unsure" title="Close call">check?</span>':'';
 const tiles=(arr,cls,first)=>`<ul class="tiles">${arr.map((i,n)=>{
   const mine=overrides.has(i.item)?' <span class="unsure">you</span>':unsure(i);
   const body=`${icon(keyOf(i.item))}${esc(i.item)}${mine}`;
   const tip=cls==='bad'?'Mark '+esc(i.item)+' as packed':'Mark '+esc(i.item)+' as missing';
   return (cls==='bad'||overrides.has(i.item))
    ?`<li><button type="button" class="tile ${cls}" data-item="${esc(i.item)}" aria-label="${tip}" style="animation-delay:${first?n*70:0}ms">${body}</button></li>`
    :`<li class="tile ${cls}" style="animation-delay:${first?n*70:0}ms">${body}</li>`}).join('')}</ul>`;
 const head=missing.length
  ?`<p class="verdict bad">${missing.length<=2?'Almost ready: ':''}${missing.length} thing${missing.length>1?'s':''} to grab</p><p class="answer">Still to pack: ${missing.map(i=>esc(i.item)).join(', ')}</p><p class="verdict-sub">Found ${packed.length} of the ${onList.length} items on your list.</p>`
  :`<span class="stamp">BON VOYAGE</span><p class="verdict ok">Everything is packed</p><p class="verdict-sub">All ${onList.length} items on your list are accounted for.</p>`;
 const sure=i=>Math.abs(i.score-i.threshold)<0.15?'<span class="conf lo">Not sure</span>':i.found?'<span class="conf hi">Seen</span>':'<span class="conf hi">Not seen</span>';
 const bars=d.items.map(i=>`<li><span>${esc(i.item)}${i.on_list?'':' <small>(not on list)</small>'}</span>
   <span class="meter" role="img" aria-label="${esc(i.item)}: score ${i.score.toFixed(2)}, needs ${i.threshold.toFixed(2)}"><i style="width:${Math.round(i.score*100)}%"></i><u style="left:${Math.round(i.threshold*100)}%"></u></span>
   ${sure(i)}</li>`).join('');
 const stub=`<div class="stub"><span>TRIP · ${esc(TRIP_NAMES[trip].toUpperCase())}<br>GATE <span class="gate ${missing.length?'bad':'ok'}">${missing.length?'HOLD':'READY'}</span></span><span class="barcode" aria-hidden="true"></span></div>`;
 const missingText=missing.length?'Still to pack: '+missing.map(i=>i.item).join(', '):'Everything is packed.';
 const first=!result.querySelector('.summary');
 $('status').textContent=missing.length?`${missing.length} still to pack: ${missing.map(i=>i.item).join(', ')}`:'Everything is packed';
 $('pass').className='card pass '+(missing.length?'bad':'ok');
 result.innerHTML=`<div class="summary">${ring(packed.length,onList.length)}<div>${head}</div></div>`
  +`<div class="actions"><button class="btn-soft btn-main" type="button" id="copy">${missing.length?"Copy what's missing":"Copy result"}</button><button class="btn-soft" type="button" id="again">New check</button></div>`
  +`<div style="display:flex;align-items:center;gap:12px;margin:16px 0 4px"><img class="thumb" src="${preview.src}" alt="The photo that was checked"><span class="verdict-sub">Checked from this photo</span></div>`
  +(missing.length?`<div class="group-title" style="color:var(--warn)"><svg aria-hidden="true" viewBox="0 0 24 24"><path fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" d="M6 6l12 12M18 6 6 18"/></svg>Still to pack</div>${tiles(missing,'bad',first)}<p class="fix-hint">Already packed one of these? Tap it to move it to Packed.</p>`:'')
  +(packed.length?`<div class="group-title" style="color:var(--good)">${icon('check')}Packed</div>${tiles(packed,'ok',first)}`:'')
  +`<details><summary>How sure are we?</summary><ul class="bars">${bars}</ul>
    <p class="note">The bar shows how sure the model is that the item is in your photo; past the line counts as packed. "Not sure" means it was close.</p></details>
    <p class="caveat">Based on one photo: anything marked "check?" was a close call, so look for it yourself.</p>${stub}`;
 requestAnimationFrame(()=>requestAnimationFrame(()=>{const f=result.querySelector('.ring .fill'); if(f) f.style.strokeDashoffset=f.dataset.off;}));
 result.querySelectorAll('button.tile').forEach(b=>b.onclick=()=>{
  const name=b.dataset.item; overrides.has(name)?overrides.delete(name):overrides.add(name); render();
  const again=result.querySelector(`button.tile[data-item="${CSS.escape(name)}"]`); if(again) again.focus();
 });
 $('again').onclick=reset;
 $('copy').onclick=async()=>{const b=$('copy');
  try{await navigator.clipboard.writeText(missingText)}
  catch(_){const a=document.createElement('textarea');a.value=missingText;document.body.appendChild(a);a.select();document.execCommand('copy');a.remove()}
  const was=b.textContent;b.textContent='Copied ✓';setTimeout(()=>b.textContent=was,1800)};
}
function ring(packed,total){
 const r=40,c=2*Math.PI*r,off=c*(1-(total?packed/total:0));
 return `<svg class="ring" viewBox="0 0 100 100" role="img" aria-label="${packed} of ${total} packed">
  <circle class="track" cx="50" cy="50" r="${r}"/><circle class="fill" cx="50" cy="50" r="${r}"
   stroke-dasharray="${c.toFixed(1)}" stroke-dashoffset="${c.toFixed(1)}" data-off="${off.toFixed(1)}"/>
  <text x="50" y="52" text-anchor="middle">${packed}/${total}</text><text class="small" x="50" y="68" text-anchor="middle">packed</text></svg>`;
}
const keyOf=name=>items.find(([k,n])=>n===name)[0];
go.addEventListener('click',async()=>{
 const chosen=boxes().filter(b=>b.checked).map(b=>b.value);
 go.disabled=true; photo.classList.add('checking'); const goLabel=go.innerHTML; let tick=0;
 const names=chosen.map(k=>label[k]); go.innerHTML='Scanning your suitcase…';
 const ticker=setInterval(()=>{go.textContent=`Looking for ${names[tick++%names.length]}…`},450);
 result.innerHTML='<div class="waiting"><div>Scanning your suitcase…</div></div>';
 try{
  const r=await fetch('/predict?items='+encodeURIComponent(chosen.join(',')),{method:'POST',body:chosenFile});
  const d=await r.json(); if(!r.ok) throw new Error(d.error||r.statusText);
  lastResult=d; overrides=new Set(); render();
  $('h-result').focus({preventScroll:true});
  $('h-result').scrollIntoView({behavior:'smooth',block:'start'});
 }catch(e){
  $('pass').className='card pass bad';
  result.innerHTML=`<div class="error" role="alert">Couldn't check the photo: ${esc(e.message)}. Check that this device is on the same Wi-Fi, then press Check my bag again.</div>`;
 }
 clearInterval(ticker); photo.classList.remove('checking'); go.innerHTML=goLabel; refresh();
});
refresh();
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
