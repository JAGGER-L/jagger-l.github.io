import { sitePath } from '../lib/paths.js';

export function GET({ site }) {
  const policy = import.meta.env.DEV ? 'Disallow: /' : 'Allow: /\nSitemap: ' + new URL(sitePath('sitemap.xml'), site).href;
  return new Response('User-agent: *\n' + policy + '\n', { headers: { 'Content-Type': 'text/plain; charset=utf-8' } });
}
