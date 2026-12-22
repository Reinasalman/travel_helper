"""A page for checking and correcting photo labels, on a laptop or a phone.

    python -m travel_helper.labeler --manifest data/photos/index.csv --host 0.0.0.0

Every photo listed in the manifest is shown with one tick box per item and its
arrangement. Saving writes the manifest back; nothing else is changed.
"""

from __future__ import annotations

import argparse
import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import pandas as pd

from .dataset import CLASS_NAMES, load_manifest

ARRANGEMENTS = ("flat", "overlap")


def render_page(frame: pd.DataFrame, hidden: tuple[str, ...] = ()) -> str:
    """The checking page: one card per photo; ``hidden`` items get no tick box."""
    cards = []
    for index, row in frame.iterrows():
        name = html.escape(str(row["image_path"]))
        boxes = "".join(
            f"<label><input type='checkbox' name='{item}' {'checked' if row[item] else ''}>"
            f"{item.replace('_', '-')}</label>"
            for item in CLASS_NAMES
            if item not in hidden
        )
        options = "".join(
            f"<option {'selected' if row.get('arrangement') == value else ''}>{value}</option>"
            for value in ARRANGEMENTS
        )
        cards.append(
            f"<section class='card' data-row='{index}'><img loading='lazy' src='/photo/{name}' alt='{name}'>"
            f"<div><b>#{index + 1}</b> {name} · {html.escape(str(row.get('kit_id', '')))}</div>"
            f"<div class='boxes'>{boxes}</div>"
            f"<label>arrangement <select name='arrangement'>{options}</select></label></section>"
        )
    return f"""<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>Check the labels</title>
<style>body{{font:16px system-ui,sans-serif;margin:0;background:#f7efe2;color:#1b2730}}
header{{position:sticky;top:0;background:#0b4f6c;color:#fff;padding:12px 16px;display:flex;gap:12px;align-items:center;z-index:2}}
header button{{margin-left:auto;font:inherit;font-weight:700;padding:10px 18px;border:0;border-radius:10px;background:#ffd29a;color:#062f42}}
main{{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:14px;padding:14px}}
.card{{background:#fff;border-radius:14px;padding:10px;box-shadow:0 4px 14px rgba(0,0,0,.08)}}
.card img{{width:100%;border-radius:10px;display:block;margin-bottom:6px}}
.boxes{{display:grid;grid-template-columns:1fr 1fr;gap:4px;margin:8px 0}}
.boxes label{{display:flex;gap:8px;align-items:center;padding:6px;border-radius:8px;background:#f2ece1;min-height:40px}}
input[type=checkbox]{{width:22px;height:22px}}</style>
<header><b>Tick every item you can see in each photo</b><span id='msg'></span><button id='save'>Save labels</button></header>
<main>{''.join(cards)}</main>
<script>
document.getElementById('save').onclick=async()=>{{
 const rows=[...document.querySelectorAll('.card')].map(c=>{{const r={{row:+c.dataset.row,arrangement:c.querySelector('select').value}};
  c.querySelectorAll('input[type=checkbox]').forEach(b=>r[b.name]=b.checked?1:0);return r}});
 const res=await fetch('/save',{{method:'POST',body:JSON.stringify(rows)}});
 document.getElementById('msg').textContent=res.ok?'Saved '+new Date().toLocaleTimeString():'Not saved: '+(await res.text());
}};
</script>"""


def apply_labels(frame: pd.DataFrame, rows: list[dict]) -> pd.DataFrame:
    """Write submitted ticks into a copy of the manifest."""
    updated = frame.copy()
    for entry in rows:
        index = int(entry["row"])
        if index not in updated.index:
            raise ValueError(f"unknown row {index}")
        for item in CLASS_NAMES:
            if item in entry:  # items without a tick box keep their value
                updated.loc[index, item] = 1 if int(entry[item]) else 0
        if entry.get("arrangement") in ARRANGEMENTS:
            updated.loc[index, "arrangement"] = entry["arrangement"]
    return updated


def make_handler(manifest: Path, hidden: tuple[str, ...] = ()):
    folder = manifest.parent

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = unquote(urlparse(self.path).path)
            if path == "/":
                return self._send(200, render_page(load_manifest(manifest), hidden).encode(), "text/html; charset=utf-8")
            if path.startswith("/photo/"):
                target = (folder / path[len("/photo/"):]).resolve()
                if target.parent == folder.resolve() and target.is_file():
                    return self._send(200, target.read_bytes(), "image/jpeg")
            self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/save":
                return self._send(404, b"not found", "text/plain")
            try:
                rows = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                apply_labels(load_manifest(manifest), rows).to_csv(manifest, index=False)
            except (ValueError, KeyError, TypeError) as error:
                return self._send(400, str(error).encode(), "text/plain")
            self._send(200, b"ok", "text/plain")

        def log_message(self, *args) -> None:
            pass

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=Path("data/photos/index.csv"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--hide", nargs="*", default=[], choices=CLASS_NAMES, help="items to leave off the page")
    args = parser.parse_args(argv)
    ThreadingHTTPServer((args.host, args.port), make_handler(args.manifest, tuple(args.hide))).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
