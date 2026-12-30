/* Service worker — giúp Thư Phòng chạy offline */
const VER = 'thuphong15-v9';
const SHELL = ['./', 'index.html', 'jszip.min.js', 'style.css', 'fonts.css', 'fonts/quicksand-vietnamese-500-normal.woff2', 'fonts/quicksand-latin-ext-500-normal.woff2', 'fonts/quicksand-latin-500-normal.woff2', 'fonts/quicksand-vietnamese-700-normal.woff2', 'fonts/quicksand-latin-ext-700-normal.woff2', 'fonts/quicksand-latin-700-normal.woff2', 'fonts/lora-vietnamese-400-normal.woff2', 'fonts/lora-latin-ext-400-normal.woff2', 'fonts/lora-latin-400-normal.woff2', 'fonts/lora-vietnamese-700-normal.woff2', 'fonts/lora-latin-ext-700-normal.woff2', 'fonts/lora-latin-700-normal.woff2', 'fonts/ibm-plex-mono-vietnamese-400-normal.woff2', 'fonts/ibm-plex-mono-latin-ext-400-normal.woff2', 'fonts/ibm-plex-mono-latin-400-normal.woff2', 'fonts/ibm-plex-mono-vietnamese-600-normal.woff2', 'fonts/ibm-plex-mono-latin-ext-600-normal.woff2', 'fonts/ibm-plex-mono-latin-600-normal.woff2', 'fonts/roboto-condensed-vietnamese-400-normal.woff2', 'fonts/roboto-condensed-latin-ext-400-normal.woff2', 'fonts/roboto-condensed-latin-400-normal.woff2', 'fonts/roboto-condensed-vietnamese-700-normal.woff2', 'fonts/roboto-condensed-latin-ext-700-normal.woff2', 'fonts/roboto-condensed-latin-700-normal.woff2', 'fonts/caveat-latin-ext-500-normal.woff2', 'fonts/caveat-latin-500-normal.woff2', 'fonts/patrick-hand-vietnamese-400-normal.woff2', 'fonts/patrick-hand-latin-ext-400-normal.woff2', 'fonts/patrick-hand-latin-400-normal.woff2', 'app.js', 'jszip.min.js', 'trada-app.js', 'trada/worker.js', 'trada/fft-istft.js', 'trada/tts.js', 'trada/vi_fix.js', 'trada/vi_normalize.js', 'trada/wgpu_engine.js', 'trada/istft.js', 'trada/voices.json', 'time.js', 'recap.js', 'art/hero.webp', 'art/reader.webp', 'fonts/sedgwick-ave-vietnamese-400-normal.woff2', 'fonts/sedgwick-ave-latin-ext-400-normal.woff2', 'fonts/sedgwick-ave-latin-400-normal.woff2', 'manifest.webmanifest',
  'icons/icon-192.png', 'icons/icon-512.png', 'icons/apple-touch-icon.png', 'icons/maskable-512.png'];
const LIBS = [
  'https://cdn.jsdelivr.net/npm/jszip@3.10.1/dist/jszip.min.js',
  'https://cdn.jsdelivr.net/npm/epubjs@0.3.93/dist/epub.min.js',
  'https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.min.js',
  'https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js'
];
const CDN_HOSTS = ['cdnjs.cloudflare.com', 'cdn.jsdelivr.net', 'unpkg.com'];

self.addEventListener('install', e => {
  e.waitUntil((async () => {
    const c = await caches.open(VER);
    await Promise.all(SHELL.map(u => c.add(new Request(u, { cache: 'reload' })).catch(() => { })));
    await Promise.all(LIBS.map(u => c.add(new Request(u, { mode: 'cors' })).catch(() => { })));
    self.skipWaiting();
  })());
});

self.addEventListener('activate', e => {
  e.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter(k => k !== VER && k !== 'thuphong11-model' && /^thuphong1[1-5]-/.test(k)).map(k => caches.delete(k)));
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);

  // thư viện trên CDN: ưu tiên bản đã lưu
  if (CDN_HOSTS.includes(url.hostname)) {
    e.respondWith((async () => {
      const c = await caches.open(VER);
      const hit = await c.match(req.url);
      if (hit) return hit;
      const res = await fetch(req);
      if (res.ok) c.put(req.url, res.clone());
      return res;
    })());
    return;
  }

  // file của app: hiện bản đã lưu ngay, đồng thời cập nhật ngầm
  if (url.origin === location.origin) {
    e.respondWith((async () => {
      const c = await caches.open(VER);
      const hit = await c.match(req, { ignoreSearch: true });
      const net = fetch(req).then(res => { if (res.ok) c.put(req, res.clone()); return res; }).catch(() => null);
      if (hit) { e.waitUntil(net); return hit; }
      const res = await net;
      if (res) return res;
      if (req.mode === 'navigate') return (await c.match('index.html')) || Response.error();
      return Response.error();
    })());
  }
});
