import { sitePath } from '../lib/paths.js';

export function GET({ site }) {
  const review = import.meta.env.DEV || process.env.JAGGER_INCLUDE_SAMPLES === '1';
  const policy = review ? 'Disallow: /' : 'Allow: /\nSitemap: ' + new URL(sitePath('sitemap.xml'), site).href;
  return new Response('User-agent: *\n' + policy + '\n', { headers: { 'Content-Type': 'text/plain; charset=utf-8' } });
}
