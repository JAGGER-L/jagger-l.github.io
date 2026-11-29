import { getArticles } from '../lib/articles.js';
import { sitePath } from '../lib/paths.js';

export function GET({ site }) {
  const urls = [sitePath(), sitePath('categories/'), ...getArticles().map(article => article.url)];
  const entries = urls.map(path => '<url><loc>' + new URL(path, site).href.replaceAll('&', '&amp;') + '</loc></url>');
  return new Response('<?xml version="1.0" encoding="UTF-8"?>\n' +
    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' + entries.join('\n') + '\n</urlset>\n',
    { headers: { 'Content-Type': 'application/xml; charset=utf-8' } });
}
