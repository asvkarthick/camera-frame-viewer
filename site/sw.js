// Service worker: cache-first for the app shell so the viewer works offline.
const CACHE = 'cfv-9b2c21f907';
const SHELL = ['./', 'index.html', 'manifest.webmanifest', '404.html', 'icons/icon-192.png', 'icons/icon-512.png', 'docs/Camera_Frame_Viewer_Guide.html', 'docs/Hosting_Guide_and_Costs.html', 'docs/Hosting_Roadmap_Market_Study.html', 'docs/Test_Pattern_Generator_Guide.html'];
self.addEventListener('install', e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', e => {
  e.waitUntil(caches.keys().then(keys => Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener('fetch', e => {
  if (e.request.method !== 'GET' || new URL(e.request.url).origin !== location.origin) return;
  e.respondWith(caches.match(e.request).then(hit => hit || fetch(e.request).then(res => {
    if (res.ok) { const copy = res.clone(); caches.open(CACHE).then(c => c.put(e.request, copy)); }
    return res;
  }).catch(() => caches.match('index.html'))));
});
