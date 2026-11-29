/** Build a URL below the site's mount point (root site or a Pages project). */
export function sitePath(path = '') {
  const base = import.meta.env.BASE_URL.replace(/\/$/, '');
  return base + '/' + path.replace(/^\/+/, '');
}
