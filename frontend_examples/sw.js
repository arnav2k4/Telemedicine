/**
 * Service worker for the Symptoms Checker.
 * Stores the page, the offline engine and both models on the phone the first
 * time the page is opened online, so the app keeps working without internet.
 *
 * After changing any offline file, raise CACHE_VERSION so phones download
 * the new copies.
 */

const CACHE_VERSION = 'v1';
const CACHE_NAME = `symptoms-checker-${CACHE_VERSION}`;

const PRECACHE_URLS = [
    '/app',
    '/manifest.json',
    '/offline/engine.js',
    '/offline/text_model.json',
    '/offline/image_model.json',
    '/offline/image_model.onnx',
    '/offline/ort/ort.wasm.min.js',
    '/offline/ort/ort-wasm-simd-threaded.mjs',
    '/offline/ort/ort-wasm-simd-threaded.wasm',
    '/offline/icons/icon-192.png',
    '/offline/icons/icon-512.png'
];

self.addEventListener('install', event => {
    event.waitUntil(
        caches.open(CACHE_NAME)
            .then(cache => cache.addAll(PRECACHE_URLS))
            .then(() => self.skipWaiting())
    );
});

self.addEventListener('activate', event => {
    // Remove caches from older versions
    event.waitUntil(
        caches.keys()
            .then(names => Promise.all(
                names
                    .filter(name => name.startsWith('symptoms-checker-') && name !== CACHE_NAME)
                    .map(name => caches.delete(name))
            ))
            .then(() => self.clients.claim())
    );
});

self.addEventListener('fetch', event => {
    const request = event.request;
    const url = new URL(request.url);

    // Only handle page and file downloads from this server; predictions
    // (POST) and health checks always go to the network
    if (request.method !== 'GET' || url.origin !== self.location.origin || url.pathname === '/health') {
        return;
    }

    if (url.pathname === '/app' || url.pathname === '/') {
        // Page: try the network first so updates show up, fall back to the stored copy
        event.respondWith(
            fetch(request)
                .then(response => {
                    if (response.ok && url.pathname === '/app') {
                        const copy = response.clone();
                        caches.open(CACHE_NAME).then(cache => cache.put('/app', copy));
                    }
                    return response;
                })
                .catch(() => caches.match('/app'))
        );
        return;
    }

    // Models and scripts: use the stored copy, download if missing.
    // ignoreVary: the server sends "Vary: Origin", and module imports carry an
    // Origin header that the stored copies were fetched without.
    event.respondWith(
        caches.match(request, { ignoreSearch: true, ignoreVary: true })
            .then(cached => cached || fetch(request))
    );
});
