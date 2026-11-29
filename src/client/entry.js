// Runs in the head before the first rendering opportunity, including bfcache restores.
(() => {
  const html = document.documentElement;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const key = "jagger-article-entry";
  let pendingLink = "";
  let incoming;
  try {
    const theme = localStorage.getItem("jagger-appearance");
    if (theme === "dark" || theme === "light") html.style.colorScheme = theme;
    const previous = JSON.parse(sessionStorage.getItem(key));
    sessionStorage.removeItem(key);
    if (previous?.url === location.href && previous.expires > Date.now()
        && performance.getEntriesByType("navigation")[0]?.type === "navigate") {
      incoming = previous;
    }
  } catch { /* Storage can be unavailable even when ordinary navigation is allowed. */ }

  const limit = (value, max) => Math.max(0, Math.min(value, max));
  function applyOrigin() {
    const width = html.clientWidth || innerWidth, height = html.clientHeight || innerHeight;
    const x = limit(incoming.x, width), y = limit(incoming.y, height);
    html.style.setProperty("--jg-press-x", x + "px");
    html.style.setProperty("--jg-press-y", y + "px");
    const radius = Math.hypot(Math.max(x, width-x), Math.max(y, height-y));
    html.style.setProperty("--jg-unfold-radius", Math.ceil(radius) + 1 + "px");
  }
  function clear() {
    delete html.dataset.jgArticleOpen;
    delete html.dataset.jgEntryFallback;
    for (const name of ["--jg-press-x", "--jg-press-y", "--jg-unfold-radius"]) html.style.removeProperty(name);
    pendingLink = "";
    incoming = null;
  }
  // A fast second navigation can cancel a transition before its first paint.
  function observeTransition(transition) {
    if (!transition) return;
    transition.ready.catch(() => {});
    transition.finished.catch(() => {});
  }
  document.addEventListener("click", event => {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const link = event.target.closest?.("a[href]");
    if (!link || link.hasAttribute("download") || (link.target && link.target !== "_self")) return;
    const destination = new URL(link.href);
    if (reduced.matches || destination.origin !== location.origin || destination.pathname === location.pathname
        || !/\/articles\/[^/]+\/?$/.test(destination.pathname)) return;
    const box = (link.closest("[data-card],[data-row]") || link).getBoundingClientRect();
    const pointer = event.detail > 0 || !!event.pointerType;
    const point = {
      url: destination.href, expires: Date.now()+30000,
      x: pointer ? event.clientX : box.left+box.width/2,
      y: pointer ? event.clientY : box.top+box.height/2
    };
    try {
      sessionStorage.setItem(key, JSON.stringify(point));
      pendingLink = point.url;
    } catch { /* Keep the native link available. */ }
  }, true);
  window.addEventListener("pageswap", event => {
    observeTransition(event.viewTransition);
    if (event.activation?.entry?.url !== pendingLink || reduced.matches) event.viewTransition?.skipTransition();
    pendingLink = "";
  });
  if (incoming && !reduced.matches) {
    applyOrigin();
    html.dataset.jgEntryFallback = "";
  }
  window.addEventListener("pagereveal", event => {
    observeTransition(event.viewTransition);
    if (!incoming || reduced.matches) {
      event.viewTransition?.skipTransition();
      clear();
      return;
    }
    if (event.viewTransition) {
      delete html.dataset.jgEntryFallback;
      applyOrigin();
      html.dataset.jgArticleOpen = "";
      event.viewTransition.finished.then(clear, clear);
    }
  });
  window.addEventListener("pageshow", event => {
    if (event.persisted || reduced.matches) clear();
    else if (incoming) setTimeout(clear, 750);
  });
  reduced.addEventListener("change", () => { if (reduced.matches) clear(); });
})();
