/* Offline shell and push notifications. Prices and API answers are never cached here. */
const CACHE = "iq-v4.0.4";
const SHELL = ["./", "manifest.webmanifest", "icon-192.png"];
self.addEventListener("install", e => e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL)).then(() => self.skipWaiting())));
self.addEventListener("activate", e => e.waitUntil(caches.keys().then(k => Promise.all(k.filter(x => x !== CACHE).map(x => caches.delete(x)))).then(() => self.clients.claim())));
self.addEventListener("fetch", e => {
    const u = new URL(e.request.url);
    if (e.request.method !== "GET" || u.pathname.startsWith("/api/") || u.pathname.startsWith("/ws/")) return;
    const own = u.origin === location.origin, lib = u.hostname === "cdn.jsdelivr.net" || u.hostname.endsWith("gstatic.com") || u.hostname === "fonts.googleapis.com";
    if (!own && !lib) return;
    const page = e.request.mode === "navigate", key = page ? "./" : e.request;
    const save = r => { if (r.ok || r.type === "opaque") { const c = r.clone(); e.waitUntil(caches.open(CACHE).then(x => x.put(key, c))); } return r; };
    e.respondWith(lib ? caches.match(key).then(h => h || fetch(e.request).then(save)) : fetch(e.request).then(save).catch(() => caches.match(key).then(h => h || Response.error())));
});
self.addEventListener("push", e => {
    let d = {}; try { d = e.data.json(); } catch (x) { }
    e.waitUntil(self.registration.showNotification(d.title || "Inertia Quant", { body: d.body || "", icon: "icon-192.png", badge: "icon-192.png", data: { url: d.url || "/" } }));
});
self.addEventListener("notificationclick", e => {
    e.notification.close();
    const u = new URL(e.notification.data.url, location.origin); if (u.origin !== location.origin) return;
    e.waitUntil(self.clients.matchAll({ type: "window" }).then(w => w.length ? w[0].focus().then(c => c.navigate(u.href)) : self.clients.openWindow(u.href)));
});
