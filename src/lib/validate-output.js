import {readFileSync, readdirSync} from 'node:fs';
import {join, relative} from 'node:path';
import {parseHTML} from 'linkedom';

// Inspect the complete output so layout controls, generated citations and links
// to other articles are checked against the same targets the browser will see.
export function validateOutput(dir, site, base) {
  const mount = new URL(base.replace(/\/?$/, '/'), site);
  const files = new Set(readdirSync(dir, {recursive: true, withFileTypes: true})
    .filter(entry => entry.isFile()).map(entry => relative(dir, join(entry.parentPath, entry.name)).replaceAll('\\', '/')));
  const pages = new Map();
  const problems = [];
  for (const file of files) {
    if (!file.endsWith('.html')) continue;
    const {document} = parseHTML(readFileSync(join(dir, file), 'utf8'));
    const ids = new Set();
    for (const {id} of document.querySelectorAll('[id]')) {
      if (ids.has(id)) problems.push(file + ' 重复 ID #' + id);
      ids.add(id);
    }
    const links = [...document.querySelectorAll('a[href],use[href],img[src],script[src],link[rel="stylesheet"]')]
      .map(el => el.getAttribute('href') ?? el.getAttribute('src'));
    const routes = file === 'index.html' && document.getElementById('jg-fragment-routes');
    if (routes) {
      // The home page redirects old bookmarks. Verify their real destinations too.
      ids.add('jg-categories');
      for (const [bookmark, destination] of Object.entries(JSON.parse(routes.textContent))) {
        ids.add(bookmark);
        links.push(destination);
      }
    }
    pages.set(file, {ids, links: new Set(links)});
  }
  for (const [file, {links}] of pages) {
    const from = new URL(file.replace(/(^|\/)index\.html$/, '$1'), mount);
    for (const link of links) {
      try {
        const url = new URL(link, from);
        if (url.origin !== mount.origin || !url.pathname.startsWith(mount.pathname)) continue;
        const path = decodeURIComponent(url.pathname.slice(mount.pathname.length));
        const index = (path ? path.replace(/\/?$/, '/') : '') + 'index.html';
        const target = pages.has(index) ? index : path;
        const id = decodeURIComponent(url.hash.slice(1).split(':~:')[0]);
        if (target === 'index.html' && id.startsWith('jg-categories?')) continue;
        if (!files.has(target)) problems.push(file + ' 找不到站内目标 ' + link);
        else if (id && id.toLowerCase() !== 'top' && pages.has(target) && !pages.get(target).ids.has(id)) {
          problems.push(file + ' 找不到锚点 ' + decodeURI(link));
        }
      } catch {
        problems.push(file + ' 链接编码无效 ' + link);
      }
    }
  }
  if (problems.length) throw new Error('站内页面检查失败\n' + problems.join('\n'));
}
