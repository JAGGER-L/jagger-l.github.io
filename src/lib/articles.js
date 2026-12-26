import {createHash} from 'node:crypto';
import {readFileSync, realpathSync} from 'node:fs';
import path from 'node:path';
import MarkdownIt from 'markdown-it';
import {parseHTML} from 'linkedom';
import {parse as parseYaml} from 'yaml';
import {sitePath} from './paths.js';
import {mathPlugin, typeset} from './math.js';

const manuscripts = import.meta.glob('../../content/articles/**/*.{md,markdown}', {
  eager: true, query: '?raw', import: 'default',
});
const sourceRoot = path.resolve('content/articles');
const markdown = new MarkdownIt({html: false, linkify: true});
const mathMarkdown = new MarkdownIt({html: false, linkify: true}).use(mathPlugin);
const mediaTypes = {
  '.svg': 'image/svg+xml', '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
  '.gif': 'image/gif', '.webp': 'image/webp', '.avif': 'image/avif', '.bmp': 'image/bmp',
  '.pdf': 'application/pdf', '.mp4': 'video/mp4', '.webm': 'video/webm', '.mp3': 'audio/mpeg',
};

function fail(file, message) {
  throw new Error(`[文章 ${file}] ${message}`);
}

function frontmatter(file, raw) {
  const text = raw.replace(/^\uFEFF/, '').replace(/\r\n?/g, '\n');
  if (!/^---[ \t]*\n/.test(text)) return {meta: {}, body: text};
  const match = /^---[ \t]*\n([\s\S]*?)\n---[ \t]*(?:\n|$)/.exec(text);
  if (!match) fail(file, '开头的 YAML 缺少结束行 ---。');
  let meta;
  try { meta = parseYaml(match[1]) ?? {}; }
  catch (error) { fail(file, error.message); }
  if (typeof meta !== 'object' || Array.isArray(meta)) fail(file, '文章信息应为 YAML 字段。');
  for (const key of ['draft', 'sample', 'featured', 'math']) {
    if (meta[key] !== undefined && typeof meta[key] !== 'boolean') fail(file, `${key} 必须为 true 或 false。`);
  }
  return {meta, body: text.slice(match[0].length)};
}

function stringField(meta, key, file) {
  if (meta[key] == null) return '';
  if (typeof meta[key] !== 'string') fail(file, `${key} 必须为文本。`);
  return meta[key].trim();
}

function tagList(meta, file) {
  const input = meta.tags ?? (meta.topic ? [meta.topic === 'tech' ? '推理系统' : meta.topic] : []);
  const items = typeof input === 'string' ? input.split(/[,，]/u) : input;
  if (!Array.isArray(items) || items.some(item => typeof item !== 'string')) fail(file, 'tags 必须是文本标签列表。');
  const tags = new Map();
  for (const value of items) {
    const label = value.normalize('NFKC').trim();
    if (label && !tags.has(label.toLowerCase())) tags.set(label.toLowerCase(), label);
  }
  return [...tags.values()];
}

function draftArticle(file, meta, body) {
  const filename = path.posix.basename(file).replace(/\.(?:md|markdown)$/i, '');
  const fallback = filename === 'index' ? path.posix.basename(path.posix.dirname(file)) : filename;
  const slug = (stringField(meta, 'slug', file) || fallback).normalize('NFC');
  if (!/^[\p{L}\p{N}][\p{L}\p{N}._-]*$/u.test(slug)) fail(file, 'slug 只能由文字、数字、点、下划线、短横线组成。');
  const date = stringField(meta, 'date', file);
  const iso = new Date(date + 'T00:00:00.000Z');
  if (!/^\d{4}-\d{2}-\d{2}$/.test(date) || !Number.isFinite(+iso) || !iso.toISOString().startsWith(date + 'T')) {
    fail(file, '请用 date: YYYY-MM-DD 填写有效的发布日期。');
  }

  const {document} = parseHTML('<html><body><article></article></body></html>');
  const prose = document.querySelector('article');
  const equations = [];
  try { prose.innerHTML = (meta.math ? mathMarkdown : markdown).render(body, {equations}); }
  catch (error) { fail(file, error.message); }
  const firstH1 = prose.querySelector('h1');
  const title = stringField(meta, 'title', file) || firstH1?.textContent.trim();
  if (!title) fail(file, '请提供 Markdown 一级标题或 title 字段。');
  if (firstH1?.textContent.trim() === title) firstH1.remove();
  const paragraphs = [...prose.querySelectorAll('p')];
  const opening = paragraphs.find(p => p.textContent.trim() && !p.closest('table,figure') &&
    !(p.firstElementChild?.matches('code,math') && p.firstElementChild.textContent.trim() === p.textContent.trim()));
  const openingText = opening?.textContent.trim() || '';
  const letters = [...openingText];
  const excerpt = letters.length > 100 ? letters.slice(0, 99).join('').trimEnd() + '…' : openingText;
  const description = stringField(meta, 'summary', file) || stringField(meta, 'description', file);
  const lead = stringField(meta, 'lead', file) || description;
  const article = {
    slug, url: sitePath('articles/' + encodeURIComponent(slug) + '/'), title, date,
    tags: tagList(meta, file), summary: description || excerpt, excerpt, lead: lead === openingText ? '' : lead,
    author: stringField(meta, 'author', file) || 'Jagger', version: stringField(meta, 'version', file),
    featured: meta.featured === true,
    math: meta.math === true, glossary: stringField(meta, 'glossary', file),
    cover: '', coverAlt: '', coverCaption: '', related: null, text: '', html: '',
  };
  return {file, meta, article, prose, document, equations, anchors: new Map()};
}

function localMedia(source, relativeName, registry, image) {
  let actual;
  try { actual = realpathSync(path.resolve(sourceRoot, path.dirname(source), relativeName)); }
  catch { fail(source, `找不到配图或附件 ${relativeName}。`); }
  const within = path.relative(sourceRoot, actual);
  if (within === '..' || within.startsWith('..' + path.sep) || path.isAbsolute(within)) fail(source, '附件应放在 content/articles 中。');
  const ext = path.extname(actual).toLowerCase();
  if (!mediaTypes[ext]) fail(source, `不支持的附件格式 ${relativeName}。`);
  if (!registry.has(actual)) {
    const bytes = readFileSync(actual);
    const hash = createHash('sha256').update(bytes).digest('hex').slice(0, 20);
    const asset = {name: hash + ext, path: actual, mime: mediaTypes[ext]};
    if (ext === '.svg') {
      // A reserved aspect ratio keeps deep links stable before lazy diagrams load.
      const svg = bytes.toString('utf8', 0, 1024).match(/<svg\b[^>]+>/i)?.[0];
      asset.width = svg?.match(/\bwidth=["'](\d+)["']/i)?.[1];
      asset.height = svg?.match(/\bheight=["'](\d+)["']/i)?.[1];
    }
    registry.set(actual, asset);
  }
  const asset = registry.get(actual);
  if (image && asset.width && asset.height) {
    image.setAttribute('width', asset.width);
    image.setAttribute('height', asset.height);
  }
  return sitePath('media/' + asset.name);
}

function decode(value, source) {
  try { return decodeURIComponent(value); }
  catch { fail(source, `链接编码无效 ${value}。`); }
}

function imageURL(value, source, assets, image) {
  if (/^https?:\/\//i.test(value)) return value;
  if (!value || /^(?:[a-z][\w+.-]*:|[\\/])/i.test(value)) fail(source, `图片请用相对文件路径或 https URL：${value}`);
  const [, name, suffix] = /^([^?#]*)([?#].*)?$/.exec(value);
  return localMedia(source, decode(name, source), assets, image) + (suffix || '');
}

function renderBlocks(record, assets) {
  const {article, prose, document, file, meta, anchors} = record;
  const headings = [...prose.querySelectorAll('h1,h2,h3,h4,h5,h6')];
  const topLevel = Math.min(...headings.map(el => Number(el.tagName.slice(1))));
  for (const [index, heading] of headings.entries()) {
    const tail = heading.lastChild;
    const explicit = tail?.nodeType === 3 && /\s+\{#([\p{L}\p{N}_][\p{L}\p{N}._-]*)\}\s*$/u.exec(tail.textContent);
    if (explicit) {
      tail.textContent = tail.textContent.slice(0, explicit.index);
      heading.dataset.markdownAnchor = explicit[1];
    }
    const text = heading.textContent.trim();
    const label = text.normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{N}]+/gu, '-').replace(/^-|-$/g, '') || 'section';
    const idBase = explicit ? explicit[1] : 'jg-' + article.slug + '-' + label;
    let id = idBase;
    let suffix = 2;
    while (anchors.has(id)) id = idBase + '-' + suffix++;
    for (const alias of [text, label, id]) if (!anchors.has(alias)) anchors.set(alias, id);
    heading.id = id;
    heading.dataset.chapter = '';
    const depth = Number(heading.tagName.slice(1)) - topLevel;
    heading.dataset.chapterTier = depth === 0 ? 'main' : depth === 1 ? 'sub' : 'minor';
    if (index === 0) heading.setAttribute('data-chapter-first', '');
    heading.setAttribute('tabindex', '-1');
  }

  for (const img of prose.querySelectorAll('img')) {
    img.setAttribute('src', imageURL(img.getAttribute('src'), file, assets, img));
    img.setAttribute('loading', 'lazy');
    img.setAttribute('decoding', 'async');
    const caption = img.getAttribute('title') || '';
    const paragraph = img.parentElement;
    if (caption && paragraph?.matches('p') && paragraph.childNodes.length === 1) {
      const figure = document.createElement('figure'), label = document.createElement('figcaption');
      figure.className = 'md-figure'; label.textContent = caption;
      paragraph.replaceWith(figure); img.removeAttribute('title'); figure.append(img, label);
    }
    if (!article.cover) {
      article.cover = img.getAttribute('src'); article.coverAlt = img.getAttribute('alt') || ''; article.coverCaption = caption;
    }
  }
  const cover = stringField(meta, 'cover', file);
  if (cover) {
    article.cover = imageURL(cover, file, assets);
    article.coverAlt = stringField(meta, 'coverAlt', file);
    article.coverCaption = stringField(meta, 'coverCaption', file);
  }

  for (const [index, pre] of [...prose.querySelectorAll('pre')].entries()) {
    const code = pre.querySelector('code');
    if (!code) continue;
    const prev = pre.previousElementSibling;
    const link = prev?.matches('p') && prev.childNodes.length === 1 && prev.firstElementChild?.matches('a') && prev.firstElementChild;
    const cited = link && /^https?:\/\/.+?#L\d+(?:-L\d+)?$/i.test(link.getAttribute('href'));
    const figure = document.createElement('figure'), caption = document.createElement('figcaption');
    const label = cited ? link : document.createElement('span');
    if (cited) prev.remove();
    else label.textContent = [...code.classList].find(c => c.startsWith('language-'))?.slice(9) || '代码';
    label.className = 'source'; figure.className = 'code-frame'; caption.className = 'code-heading';
    figure.id = 'jg-' + article.slug + '-code' + (index ? '-' + (index + 1) : '');
    anchors.set('code-' + (index + 1), figure.id);
    figure.setAttribute('aria-label', label.textContent);
    figure.setAttribute('tabindex', '-1');
    const copy = document.createElement('button');
    copy.setAttribute('type', 'button'); copy.dataset.copyCode = ''; copy.textContent = '复制代码';
    pre.replaceWith(figure); caption.append(label, copy); figure.append(caption, pre);
  }
  for (const table of prose.querySelectorAll('table')) {
    const wrapper = document.createElement('div');
    wrapper.className = 'md-table'; wrapper.setAttribute('role', 'region');
    wrapper.setAttribute('aria-label', '文章表格，可水平滚动'); wrapper.setAttribute('tabindex', '0');
    table.replaceWith(wrapper); wrapper.append(table);
  }
  for (const item of prose.querySelectorAll('li')) {
    const first = item.firstChild?.nodeName === 'P' ? item.firstChild.firstChild : item.firstChild;
    const match = first?.nodeType === 3 && /^\[([ xX])\]\s+/.exec(first.textContent);
    if (match) {
      const checkbox = document.createElement('input');
      checkbox.setAttribute('type', 'checkbox'); checkbox.setAttribute('disabled', '');
      if (match[1].trim()) checkbox.setAttribute('checked', '');
      first.textContent = ' ' + first.textContent.slice(match[0].length);
      first.before(checkbox);
    }
  }
}

function indexTechnicalNotes({file, meta, article, prose, document}) {
  if (article.glossary) {
    const start = document.getElementById(article.glossary);
    if (!start) fail(file, '找不到符号表所在章节 ' + article.glossary);
    for (let el = start.nextElementSibling; el && el.tagName !== start.tagName; el = el.nextElementSibling) {
      if (!el.classList.contains('md-table')) continue;
      for (const row of el.querySelectorAll('tbody tr')) {
        if (row.children.length !== 4 || !row.lastElementChild.querySelector('a[href^="#"]')) {
          fail(file, '符号表需要四列，末列应链接到正文。');
        }
      }
      el.classList.add('symbol-table');
    }
    if (!prose.querySelector('.symbol-table tbody tr')) fail(file, '符号表缺少条目。');
  }
  const references = stringField(meta, 'references', file);
  if (references) {
    const list = document.getElementById(references)?.nextElementSibling;
    if (!list?.matches('ol')) fail(file, '参考文献标题后需要有序列表。');
    list.classList.add('bibliography');
    [...list.children].forEach((entry, i) => { entry.id = 'ref-' + (i + 1); });
    // Give each occurrence a stable return address, including repeated citations.
    const counts = new Map(), inSection = new Map();
    for (const cite of prose.querySelectorAll('a[href^="#ref-"]')) {
      const id = cite.getAttribute('href').slice(1);
      const entry = document.getElementById(id);
      if (!entry || entry.parentNode !== list) fail(file, '缺少参考文献 ' + id);
      const occurrence = (counts.get(id) || 0) + 1;
      counts.set(id, occurrence);
      cite.className = 'bib-ref';
      cite.id = 'cite-' + id.slice(4) + '-' + occurrence;
      cite.title = entry.querySelector('a')?.textContent || id;
      cite.setAttribute('aria-label', '文献 ' + id.slice(4) + '，' + cite.title);
      const back = document.createElement('a');
      back.className = 'bib-return';
      back.href = '#' + cite.id;
      let section = cite.closest('article > *');
      while (section && !section.hasAttribute('data-chapter')) section = section.previousElementSibling;
      const location = section?.textContent.trim() || '正文';
      back.setAttribute('aria-label', '返回“' + location + '”，文献 ' + id.slice(4) + ' 的第 ' + occurrence + ' 处引用');
      back.title = back.getAttribute('aria-label');
      const key = id + ':' + location;
      const local = (inSection.get(key) || 0) + 1;
      inSection.set(key,local);
      back.textContent = '↩' + (location.match(/^(?:[A-D]|\d+)\.\d+/)?.[0] || location) + (local > 1 ? '·' + local : '');
      entry.append(' ', back);
    }
  }
  const ids = new Set();
  for (const el of prose.querySelectorAll('[id]')) {
    if (ids.has(el.id)) fail(file, '重复锚点 #' + el.id);
    ids.add(el.id);
  }
  return ids;
}

function finishArticle(record, files, slugs, assets) {
  const {file, article, prose, meta, document} = record;
  const related = stringField(meta, 'related', file);
  if (related) {
    const match = /^\[([^\]]+)\]\(#jg-([\p{L}\p{N}._-]+)\)$/u.exec(related);
    if (!match) fail(file, 'related 格式举例："[继续阅读](#jg-note)"。');
    const next = slugs.get(match[2].toLowerCase());
    // A later article in a series can still be a draft when its predecessor goes live.
    if (next) article.related = {title: match[1], url: next.article.url};
  }
  const noteIds = (article.math || article.glossary || meta.references) && indexTechnicalNotes(record);
  for (const link of prose.querySelectorAll('a[href]')) {
    const raw = link.getAttribute('href');
    if (/^(?:[a-z][\w+.-]*:|\/\/)/i.test(raw)) {
      if (/^https?:/i.test(raw) && link.textContent.trimEnd().endsWith('↗')) {
        link.classList.add('source'); link.setAttribute('target', '_blank'); link.setAttribute('rel', 'noopener noreferrer');
      }
      continue;
    }
    const [, name, query = '', hash = ''] = /^([^?#]*)(\?[^#]*)?(?:#(.*))?$/.exec(raw);
    const fragment = decode(hash, file);
    const legacy = !name && fragment.startsWith('jg-') && slugs.get(fragment.slice(3).toLowerCase());
    if (legacy) { link.setAttribute('href', legacy.article.url); continue; }
    const refFile = path.posix.normalize(path.posix.join(path.posix.dirname(file), decode(name, file)));
    const target = name ? files.get(refFile) : record;
    if (name.startsWith('/')) { link.setAttribute('href', sitePath(raw)); continue; }
    if (!target) {
      if (/\.(?:md|markdown)$/i.test(name)) fail(file, `链接指向缺失或未公开的文章 ${raw}。`);
      if (mediaTypes[path.extname(name).toLowerCase()]) {
        link.setAttribute('href', localMedia(file, decode(name, file), assets) + query + (hash ? '#' + hash : ''));
      }
      continue;
    }
    const id = target.anchors.get(fragment) || fragment;
    if (noteIds && !name && id && !noteIds.has(id)) fail(file, '找不到文内锚点 #' + id);
    const anchor = id ? '#' + encodeURIComponent(id) : '';
    link.setAttribute('href', (name || query || !anchor ? target.article.url : '') + query + anchor);
    if (!name && /^code-\d+$/.test(fragment) && target.anchors.has(fragment)) {
      link.classList.add('code-ref');
      const frame = document.getElementById(id);
      if (frame && !frame.dataset.reference) {
        link.id = id.replace(/-code(?=-\d+$|$)/, '-ref'); frame.dataset.reference = link.id;
      }
    }
  }
  article.explicitAnchors = [...prose.querySelectorAll('[data-markdown-anchor]')].map(heading => heading.id);
  try { article.html = article.math ? typeset(prose.innerHTML, record.equations) : prose.innerHTML; }
  catch (error) { fail(file, error.message); }
  for (const link of prose.querySelectorAll('.bib-return,.bib-ref')) link.remove();
  const passages = [...prose.querySelectorAll('h1,h2,h3,h4,h5,h6,p,li,blockquote,pre,th,td,figcaption,img[alt]')]
    .map(el => (el.matches('img') ? el.getAttribute('alt') : el.textContent).trim());
  article.text = [...new Set([article.lead, ...passages].filter(Boolean))].join('\n');
}

let built;
function catalog() {
  if (!import.meta.env.DEV && built) return built;
  const files = new Map(), slugs = new Map(), assets = new Map();
  const includeSamples = import.meta.env.DEV || process.env.JAGGER_INCLUDE_SAMPLES === '1';
  for (const [key, raw] of Object.entries(manuscripts)) {
    const file = key.slice('../../content/articles/'.length);
    const {meta, body} = frontmatter(file, raw);
    if (meta.draft || (meta.sample && !includeSamples)) continue;
    const record = draftArticle(file, meta, body);
    const id = record.article.slug.toLowerCase();
    if (slugs.has(id)) fail(file, `slug 与 ${slugs.get(id).file} 重复。`);
    slugs.set(id, record); files.set(file, record);
    renderBlocks(record, assets);
  }
  for (const record of files.values()) finishArticle(record, files, slugs, assets);
  const articles = [...files.values()].map(record => record.article)
    .sort((a, b) => b.date.localeCompare(a.date) || a.slug.localeCompare(b.slug));
  const result = {articles, assets: [...new Map([...assets.values()].map(asset => [asset.name, asset])).values()]};
  if (!import.meta.env.DEV) built = result;
  return result;
}

export function getArticles() { return catalog().articles; }
export function getArticleAssets() { return catalog().assets; }
