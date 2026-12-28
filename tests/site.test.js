import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {after, before, test} from 'node:test';
import {preview} from 'astro';
import {chromium} from 'playwright';

const records = JSON.parse(readFileSync('dist/search-index.json', 'utf8'));
const mla = records.find(article => article.slug === 'mla');
const blocks = records.find(article => article.slug === 'demo-kv-blocks');
const mount = (process.env.SITE_BASE || '/').replace(/\/?$/, '/');
let browser, server;
before(async () => {
  server = await preview({server: {host: '127.0.0.1', port: 0}, logLevel: 'silent'});
  browser = await chromium.launch();
});
after(async () => {
  await browser?.close();
  await server?.stop();
});

async function open(t, path, options = {}) {
  const page = await browser.newPage({viewport: {width: 390, height: 844}, reducedMotion: 'reduce', ...options});
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  t.after(async () => {
    await page.close();
    assert.deepEqual(errors, []);
  });
  assert.equal((await page.goto('http://127.0.0.1:' + server.port + path)).status(), 200);
  await page.evaluate(() => document.fonts.ready);
  return page;
}

test('全文包含公式和代码，不包含复制按钮', () => {
  if (mla) assert.ok(mla.corpus.includes('1280-n'));
  if (blocks) {
    assert.ok(blocks.corpus.includes('locate(position)'));
    assert.ok(!blocks.corpus.includes('复制代码'));
  }
});

test('带代码的文章仍可复制完整代码', {skip: !blocks}, async t => {
  const page = await open(t, blocks.url);
  const frame = page.locator('.code-frame').first();
  await page.evaluate(() => {
    Object.defineProperty(navigator, 'clipboard', {value: {writeText: async text => { window.copied = text; }}});
  });
  const button = frame.locator('[data-copy-code]');
  await button.click();
  assert.equal(await button.textContent(), '已复制');
  assert.equal(await page.evaluate(() => window.copied), await frame.locator('pre').textContent());
});

test('异常索引可以重试，恢复后显示真实搜索结果', async t => {
  const page = await open(t, mount);
  const responses = [{}, null, [{title: '缺少字段'}], records];
  let requests = 0;
  await page.route('**/search-index.json', route => route.fulfill({
    contentType: 'application/json', body: JSON.stringify(responses[requests++]),
  }));
  for (let i = 0; i < responses.length; i++) {
    await page.click('#jg-open-search');
    const expected = i < responses.length - 1 ? '重试' : (records.length ? '最近文章' : '没有匹配');
    await page.locator('.search-status').filter({hasText: expected}).waitFor();
    await page.click('.search-close');
  }
  assert.equal(requests, responses.length);
});

test('合法空索引不会当成加载失败', async t => {
  const page = await open(t, mount);
  await page.route('**/search-index.json', route => route.fulfill({json: []}));
  await page.click('#jg-open-search');
  await page.locator('.search-status').filter({hasText: '没有匹配'}).waitFor();
  assert.equal(await page.locator('.search-result').count(), 0);
});

test('没有 JavaScript 时保留文章入口并隐藏未启用的操作', async t => {
  const page = await open(t, mount + 'categories/', {javaScriptEnabled: false});
  assert.equal(await page.locator('[data-card]:visible').count(), records.length);
  assert.equal(await page.locator('.nav-tools button:visible,.catalog-tools:visible').count(), 0);
});

test('数学长文无需等待外部样式就能排版，普通文章仍使用缓存样式表', {skip: !mla}, async t => {
  const page = await open(t, mla.url, {javaScriptEnabled: false});
  const sheets = page.locator('link[rel="stylesheet"]:not([media="print"])');
  assert.equal(await sheets.count(), 0);
  assert.match(await page.locator('.prose .katex').first().evaluate(el => getComputedStyle(el).fontFamily), /KaTeX_Main/);
  assert.ok(await page.locator('#jagger-prototype').evaluate(el => getComputedStyle(el).getPropertyValue('--paper')));
  if (blocks) {
    await page.goto(new URL(blocks.url, page.url()).href);
    assert.ok(await sheets.count() > 0);
  }
});

test('脚本不可用时仍能直接定位文献并往返正文引用', {skip: !mla}, async t => {
  const page = await open(t, mla.url + '#ref-12', {javaScriptEnabled: false});
  assert.ok(await page.locator('.prose .katex').evaluateAll(formulas => formulas.length > 0 &&
    formulas.every(el => el.querySelector('math annotation')?.textContent && el.querySelector('.katex-html'))));
  // Check the entry before clicking. Playwright would scroll a misplaced link into view.
  const entry = await page.locator('#ref-12').boundingBox();
  assert.ok(entry && entry.y >= 0 && entry.y < page.viewportSize().height);
  const back = page.locator('#ref-12 .bib-return').first();
  const target = await back.getAttribute('href');
  await back.click();
  await page.waitForURL('**/' + target);
  // Check the native anchor position before Playwright can scroll the link into view.
  const point = await page.locator(target).evaluate(el => {
    const box = el.getBoundingClientRect();
    const x = box.left + box.width / 2, y = box.top + box.height / 2;
    return {x, y, hit: document.elementFromPoint(x, y)?.closest('a') === el};
  });
  assert.ok(point.hit);
  await page.mouse.click(point.x, point.y);
  await page.waitForURL('**/#ref-12');
});

test('文献跳转后退保留原段落，调整视口后不再跳走', {skip: !mla}, async t => {
  for (const hash of ['', '#mla-1']) {
    const page = await open(t, mla.url + hash);
    await page.locator('.reading-rail .symbol-toggle').waitFor();
    const references = page.locator('.bib-ref[href="#ref-1"]');
    const cite = hash ? references.last() : references.first();
    await page.locator('.progress-seek').press('Home');
    await page.waitForFunction(() => scrollY === 0);
    await cite.evaluate(async el => {
      // Reveal a deferred passage before centering it at its measured size.
      el.scrollIntoView({block: 'center'});
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      el.scrollIntoView({block: 'center'});
    });
    await cite.click();
    await page.waitForURL('**/#ref-1');
    await page.waitForFunction(() => document.querySelector('#ref-1').getBoundingClientRect().top < innerHeight);
    await page.goBack();
    if (!hash) await page.setViewportSize({width: 415, height: 844});
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    assert.equal(new URL(page.url()).hash, hash);
    const position = await cite.evaluate(el => ({
      id: el.id, top: el.getBoundingClientRect().top, height: innerHeight, scrollY, state: history.state,
      toolbar: document.querySelector('.reading-rail').getBoundingClientRect().bottom,
    }));
    assert.ok(position.top > position.toolbar && position.top < position.height, JSON.stringify(position));
  }
});

test('子目录的前进和后退定位到正文标题', {skip: !mla}, async t => {
  const page = await open(t, mla.url + '#mla-3-1');
  const atHeading = id => page.waitForFunction(id => {
    const heading = document.getElementById(id);
    const y = heading.getBoundingClientRect().top;
    const matches = selector => {
      const links = document.querySelectorAll(selector + ' [aria-current="location"]');
      return links.length === 1 && links[0].dataset.jump === id;
    };
    return location.hash === '#' + id && heading.hasAttribute('data-reading-current') &&
      matches('.toc') && matches('.mobile-toc') &&
      y >= document.querySelector('.reading-rail').getBoundingClientRect().bottom && y < innerHeight / 2;
  }, id);
  await atHeading('mla-3-1');
  await page.click('.mobile-toc summary');
  await page.click('.mobile-toc [data-jump="mla-3-5"]');
  await atHeading('mla-3-5');
  await page.goBack();
  await atHeading('mla-3-1');
  await page.goForward();
  await atHeading('mla-3-5');
});

test('触屏目录标题换行或切换到宽屏后，章节落点跟随实际工具栏高度', {skip: !mla}, async t => {
  const page = await open(t, mla.url + '#mla-9', {hasTouch: true, viewport: {width: 320, height: 844}});
  for (const width of [320, 1440, 390]) {
    await page.setViewportSize({width, height: 844});
    await page.waitForFunction(() => {
      const heading = document.getElementById('mla-9');
      const top = heading.getBoundingClientRect().top;
      const edge = Math.max(...['.reading-rail', '.reading-progress'].map(selector =>
        document.querySelector(selector).getBoundingClientRect().bottom));
      return heading.hasAttribute('data-reading-current') && top >= edge && top - edge <= 24 &&
        Math.abs(top - parseFloat(getComputedStyle(heading).scrollMarginTop)) <= 1;
    });
  }
});

test('直达附录后，分组加载和切换到宽屏都让当前章节留在侧栏可见区', {skip: !mla}, async t => {
  const page = await open(t, mla.url + '#mla-d', {viewport: {width: 1440, height: 900}});
  const currentInView = () => page.waitForFunction(() => {
    const side = document.querySelector('.toc');
    const current = side.querySelector('[aria-current="location"]');
    if (current?.dataset.jump !== 'mla-d') return false;
    const rect = current.getBoundingClientRect();
    return rect.height > 0 && rect.top >= side.querySelector('.toc-title').getBoundingClientRect().bottom &&
      rect.bottom <= side.getBoundingClientRect().bottom + 1 && document.activeElement.id === 'mla-d';
  }, null, {timeout: 5000});
  await page.locator('.toc .outline-part').first().waitFor();
  await currentInView();
  await page.setViewportSize({width: 390, height: 844});
  await page.locator('.mobile-toc summary').waitFor();
  await page.setViewportSize({width: 1440, height: 670});
  await currentInView();
});

test('按 Escape 打断目录远跳不会提交历史记录或残留临时排版状态', {skip: !mla}, async t => {
  const page = await open(t, mla.url, {reducedMotion: 'no-preference'});
  const length = await page.evaluate(() => history.length);
  await page.click('.reading-rail .mobile-toc summary');
  await page.click('.mobile-toc [data-jump="mla-9"]');
  await page.waitForFunction(() => document.querySelector('[data-jump-ready]') !== null);
  await page.keyboard.press('Escape');
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.equal(await page.locator('[data-jump-ready]').count(), 0);
  assert.equal(await page.evaluate(() => history.length), length);
  assert.equal(new URL(page.url()).hash, '');
});

test('目录远跳到符号附录后显示正文，打印时保留完整公式和表格', {skip: !mla}, async t => {
  const page = await open(t, mla.url, {reducedMotion: 'no-preference'});
  await page.click('.reading-rail .mobile-toc summary');
  await page.click('.mobile-toc [data-jump="mla-d"]');
  await page.waitForURL('**/#mla-d');
  assert.equal(await page.locator('[data-jump-ready]').count(), 0);
  // A translated hover bar can keep the collapsed list taller on reopening.
  assert.ok(await page.locator('.mobile-toc nav').evaluate(nav =>
    !nav.hasAttribute('data-hover-chapter') && !nav.style.getPropertyValue('--toc-hover-top')));
  await page.waitForFunction(() => {
    const heading = document.getElementById('mla-d');
    const top = heading.getBoundingClientRect().top;
    const edge = document.querySelector('.reading-rail').getBoundingClientRect().bottom;
    const row = document.querySelector('.symbol-table tbody tr');
    return document.activeElement === heading && heading.hasAttribute('data-reading-current') &&
      top >= edge && top < innerHeight / 2 && row.getBoundingClientRect().top < innerHeight &&
      row.querySelector('.katex-html').getBoundingClientRect().width > 0;
  });
  const formula = page.locator('.symbol-table tbody .katex').first();
  for (const media of ['screen', 'print']) {
    await page.emulateMedia({media});
    assert.ok(await formula.evaluate(el => {
      const math = el.querySelector('math');
      const html = el.querySelector('.katex-html');
      return math.querySelector('annotation').textContent && !math.closest('[aria-hidden="true"]') &&
        math.getBoundingClientRect().width > 0 && html.getBoundingClientRect().height > 10;
    }));
  }
  assert.equal(await page.locator('.prose > *, .symbol-table tbody tr, .md-figure > figcaption')
    .evaluateAll(nodes => nodes.filter(el => getComputedStyle(el).contentVisibility !== 'visible').length), 0);
});

test('窄屏可用键盘横滚宽公式，宽屏不增加停靠点', {skip: !mla}, async t => {
  const page = await open(t, mla.url + '#eq-8-2', {viewport: {width: 320, height: 568}});
  const scroller = page.locator('#eq-8-2 .math-scroll');
  await page.locator('#eq-8-2 .math-scroll[tabindex="0"]').waitFor();
  await page.locator('#eq-8-2 .eq-number').focus();
  await page.keyboard.press('Shift+Tab');
  assert.ok(await scroller.evaluate(el => el === document.activeElement));
  await page.keyboard.press('ArrowRight');
  await page.waitForFunction(() => document.querySelector('#eq-8-2 .math-scroll').scrollLeft > 0);
  // Check both sides of the one-pixel tolerance against native scrolling.
  for (const width of [392, 391]) {
    await page.setViewportSize({width, height: 568});
    await scroller.scrollIntoViewIfNeeded();
    await page.waitForFunction(() => {
      const el = document.querySelector('#eq-8-2 .math-scroll');
      return el.hasAttribute('tabindex') === (el.scrollWidth > el.clientWidth + 1);
    });
  }
  await page.setViewportSize({width: 1440, height: 900});
  await scroller.scrollIntoViewIfNeeded();
  await page.locator('#eq-8-2 .math-scroll:not([tabindex])').waitFor();
});

test('公式列头从 MathML 和相邻文字获得名称，保留上下标、撇号和单位', {skip: !mla}, async t => {
  const page = await open(t, mla.url);
  const headers = page.locator('thead th:has(math)');
  const invalid = await headers.evaluateAll(cells => cells.filter(cell =>
    cell.scope !== 'col' || [...cell.querySelectorAll('math')].some(math =>
      !math.getAttribute('aria-label')?.trim() || !math.querySelector('semantics > annotation') ||
      math.closest('[aria-hidden="true"]'))
  ).map(cell => cell.outerHTML.slice(0, 140)));
  assert.deepEqual(invalid, []);
  const tables = page.locator('.md-table:has(th math)');
  for (const name of [/^d 下标 c$/, /^d 下标 c 撇$/, /^C 下标 E − C 下标 A\s*（百万 MAC）$/]) {
    assert.equal(await tables.getByRole('columnheader', {name}).count(), 1, String(name));
  }
});

test('符号查询重开后首项可见，Tab 不在只溢出几像素的公式内停留', {skip: !mla}, async t => {
  const page = await open(t, mla.url, {viewport: {width: 320, height: 668}});
  await page.click('.reading-rail .symbol-toggle');
  const input = page.locator('.symbol-lookup input');
  assert.ok(await input.evaluate(el => el === document.activeElement));
  const list = page.locator('.symbol-results');
  await list.evaluate(el => { el.scrollTop = el.scrollHeight });
  assert.ok(await list.evaluate(el => el.scrollTop > 0));
  await input.press('Escape');
  await page.click('.reading-rail .symbol-toggle');
  assert.equal(await list.evaluate(el => el.scrollTop), 0);
  assert.ok(await input.evaluate(el => el === document.activeElement));
  for (const [index, key] of ['ArrowDown', 'Tab', 'Tab'].entries()) {
    await page.keyboard.press(key);
    assert.ok(await list.locator('a').nth(index).evaluate(el => el === document.activeElement));
  }
});

test('符号区分大小写和撇号，输入框高度固定，回车只跳转一次并可后退', {skip: !mla}, async t => {
  const page = await open(t, mla.url);
  await page.click('.reading-rail .symbol-toggle');
  const input = page.locator('.symbol-lookup input');
  const initial = await input.boundingBox();
  const dialog = page.locator('.symbol-lookup');
  const results = dialog.locator('.symbol-results a');
  for (const [key, target] of [
    ['B','8-2'], ['b','8-1'], ['Δ','5-2'], ['δ','10-10'], ['d_c′','3-5'],
    ['d_c','3-1'], ['∇',null], ['kv_lora_rank','3-1'],
  ]) {
    await input.fill(key);
    assert.equal(await dialog.getByRole('list', {name: '符号释义'}).count(), target ? 1 : 0, key);
    if (target) assert.equal(await results.first().getAttribute('href'), '#mla-' + target, key);
    else {
      assert.equal(await results.count(), 0);
      assert.match(await dialog.getByRole('status').innerText(), /没有匹配项/);
    }
    assert.deepEqual(await input.boundingBox(), initial);
  }
  await input.press('Enter');
  await page.waitForURL('**/#mla-3-1');
  assert.equal(await page.locator('.symbol-lookup').isVisible(), false);
  assert.equal(await page.evaluate(() => document.activeElement.id), 'mla-3-1');
  await page.goBack();
  await page.waitForFunction(() => !location.hash && scrollY < 2);
  assert.equal(new URL(page.url()).pathname, mla.url);
});

test('从搜索进入另一篇文章后退，延迟排版不会推走原段落', {skip: !mla || records.length < 2}, async t => {
  const page = await open(t, mla.url);
  await page.locator('.mla-example').first().waitFor({state: 'attached'});
  const section = page.locator('#mla-9-5');
  await section.evaluate(async el => {
    el.scrollIntoView({block: 'center'});
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    el.scrollIntoView({block: 'center'});
  });
  await page.keyboard.press('Control+k');
  const result = page.locator('.search-result:not([data-go="mla"])').first();
  const destination = await result.getAttribute('href');
  const before = (await section.boundingBox()).y;
  await result.click();
  await page.waitForURL('**' + destination);
  await page.goBack();
  await page.locator('.mla-example').first().waitFor({state: 'attached'});
  const after = await section.evaluate(async el => {
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    return el.getBoundingClientRect().top;
  });
  assert.ok(Math.abs(after - before) < 20, JSON.stringify({before, after}));
});
