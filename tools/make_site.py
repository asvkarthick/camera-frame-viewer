#!/usr/bin/env python3
"""
make_site.py - build the deployable static site for the Camera Frame Viewer.

    python3 tools/make_site.py            # writes ./site

Creates:
  site/index.html                 the viewer (frame_viewer.html) + manifest link, service-worker
                                  registration and a Content-Security-Policy meta tag
  site/samples/*                  the sample frames
  site/manifest.webmanifest       PWA manifest (installable app)
  site/sw.js                      service worker (offline use)
  site/icons/icon-192.png, -512   app icons
  site/404.html                   not-found page
  site/_headers                   security headers (Cloudflare Pages / Netlify)
  site/.nojekyll                  tells GitHub Pages to serve files as-is
  site/robots.txt, sitemap.txt    search-engine helpers (edit the domain)

The docs/ folder is NOT published; it stays in the repository only.
Re-run after every change to frame_viewer.html, then deploy the site/ folder.
"""
import hashlib
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "site")
SITE_URL = os.environ.get("SITE_URL", "https://example.github.io/camera-frame-viewer")

CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
       "img-src 'self' data: blob:; connect-src 'self'; worker-src 'self'; manifest-src 'self'; "
       "object-src 'none'; base-uri 'none'; form-action 'none'")

HEAD_EXTRA = f'''<meta http-equiv="Content-Security-Policy" content="{CSP}">
<meta name="description" content="Open raw camera frames in your browser: Bayer, MIPI RAW8/RAW10, YUV (NV12, I420, YUYV, 444), RGB888. Demosaic, crop, downscale, test patterns. Nothing is uploaded.">
<meta name="theme-color" content="#14161a">
<link rel="manifest" href="manifest.webmanifest">
<link rel="icon" href="icons/icon-192.png">
<link rel="apple-touch-icon" href="icons/icon-192.png">
'''

SW_REGISTER = '''
<script>
// Offline support: register the service worker when served over http(s)
if ('serviceWorker' in navigator && location.protocol.startsWith('http')) {
  window.addEventListener('load', () => navigator.serviceWorker.register('sw.js').catch(() => {}));
}
</script>
'''


def make_icons(dst):
    os.makedirs(dst, exist_ok=True)
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("Pillow not installed: skipping icons (manifest will still work, without icons)")
        return []
    out = []
    for size in (192, 512):
        im = Image.new("RGB", (size, size), (20, 22, 26))
        d = ImageDraw.Draw(im)
        cell = size // 8
        colors = {(0, 0): (220, 60, 60), (0, 1): (70, 190, 90), (1, 0): (70, 190, 90),
                  (1, 1): (70, 120, 230)}                       # RGGB tile motif
        m = size // 8
        for r in range(6):
            for c in range(6):
                x0, y0 = m + c * cell, m + r * cell
                d.rectangle([x0 + 2, y0 + 2, x0 + cell - 3, y0 + cell - 3],
                            fill=colors[(r % 2, c % 2)])
        d.rounded_rectangle([m // 2, m // 2, size - m // 2, size - m // 2],
                            radius=size // 10, outline=(242, 165, 65), width=max(2, size // 48))
        name = f"icon-{size}.png"
        im.save(os.path.join(dst, name))
        out.append("icons/" + name)
    return out


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)

    html = open(os.path.join(ROOT, "frame_viewer.html"), encoding="utf-8").read()
    html = html.replace("<title>", HEAD_EXTRA + "<title>", 1)
    html = html.replace("</body>", SW_REGISTER + "</body>", 1)
    open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(html)

    shutil.copytree(os.path.join(ROOT, "samples"), os.path.join(OUT, "samples"))
    icons = make_icons(os.path.join(OUT, "icons"))

    open(os.path.join(OUT, "manifest.webmanifest"), "w").write('''{
  "name": "Camera Frame Viewer",
  "short_name": "FrameViewer",
  "description": "View raw Bayer, RAW8/RAW10, YUV and RGB888 camera frames offline in your browser.",
  "start_url": "./",
  "scope": "./",
  "display": "standalone",
  "background_color": "#14161a",
  "theme_color": "#14161a",
  "icons": [
    {"src": "icons/icon-192.png", "sizes": "192x192", "type": "image/png"},
    {"src": "icons/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"}
  ]
}
''')

    # Precache list: app shell only (samples are cached on first use, not upfront)
    shell = ["./", "index.html", "manifest.webmanifest", "404.html"] + icons
    digest = hashlib.sha256(html.encode()).hexdigest()[:10]      # new version on every change
    sw = f'''// Service worker: cache-first for the app shell so the viewer works offline.
const CACHE = 'cfv-{digest}';
const SHELL = {shell!r};
self.addEventListener('install', e => {{
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL)).then(() => self.skipWaiting()));
}});
self.addEventListener('activate', e => {{
  e.waitUntil(caches.keys().then(keys => Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
}});
self.addEventListener('fetch', e => {{
  if (e.request.method !== 'GET' || new URL(e.request.url).origin !== location.origin) return;
  e.respondWith(caches.match(e.request).then(hit => hit || fetch(e.request).then(res => {{
    if (res.ok) {{ const copy = res.clone(); caches.open(CACHE).then(c => c.put(e.request, copy)); }}
    return res;
  }}).catch(() => caches.match('index.html'))));
}});
'''
    open(os.path.join(OUT, "sw.js"), "w").write(sw)

    open(os.path.join(OUT, "404.html"), "w").write('''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Not found - Camera Frame Viewer</title>
<style>body{font:16px system-ui,sans-serif;background:#14161a;color:#e4e6ea;display:grid;place-items:center;height:100vh;margin:0}a{color:#f2a541}</style>
</head><body><div><h1>Page not found</h1><p><a href="./">Open the Camera Frame Viewer</a></p></div></body></html>
''')

    open(os.path.join(OUT, "_headers"), "w").write(f'''# Security headers - used by Cloudflare Pages and Netlify (GitHub Pages ignores this file)
/*
  Content-Security-Policy: {CSP}; frame-ancestors 'none'
  X-Content-Type-Options: nosniff
  Referrer-Policy: no-referrer
  Permissions-Policy: camera=(), microphone=(), geolocation=(), interest-cohort=()
  Cross-Origin-Opener-Policy: same-origin

/sw.js
  Cache-Control: no-cache

/samples/*
  Content-Type: application/octet-stream
''')
    open(os.path.join(OUT, ".nojekyll"), "w").write("")
    open(os.path.join(OUT, "robots.txt"), "w").write(f"User-agent: *\nAllow: /\nSitemap: {SITE_URL}/sitemap.txt\n")
    open(os.path.join(OUT, "sitemap.txt"), "w").write(f"{SITE_URL}/\n")

    total = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(OUT) for f in fs)
    print(f"Site written to {OUT}  ({total / 1e6:.1f} MB, viewer page {len(html.encode()) / 1e3:.0f} KB)")
    print(f"SITE_URL used for robots/sitemap: {SITE_URL}  (set SITE_URL=... to change)")


if __name__ == "__main__":
    sys.exit(main())
