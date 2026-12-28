import katex from 'katex';
import {parseHTML} from 'linkedom';

// Delimiters are parsed by Markdown-it, so escaped dollars and code spans are left alone.
function inline(state, silent) {
  const start = state.pos;
  if (state.src[start] !== '$' || /[\s$]/.test(state.src[start + 1])) return false;
  let end = start + 1;
  for (; end < state.posMax; end++) {
    const ch = state.src[end];
    if (ch === '\n') return false;
    if (ch === '\\') { end++; continue; }
    if (ch === '$') break;
  }
  if (end >= state.posMax || /\s/.test(state.src[end - 1])) return false;
  if (!silent) state.push('math_inline', '', 0).content = state.src.slice(start + 1, end);
  state.pos = end + 1;
  return true;
}

function block(state, start, end, silent) {
  const delimiter = line => state.src.slice(state.bMarks[line] + state.tShift[line], state.eMarks[line]).trimEnd() === '$$';
  if (state.sCount[start] - state.blkIndent >= 4 || !delimiter(start)) return false;
  if (silent) return true;
  let close = start + 1;
  while (close < end && !delimiter(close)) close++;
  if (close === end) throw new Error('第 ' + (start + 1) + ' 行的公式缺少结束行 $$。');
  const token = state.push('math_block', '', 0);
  token.block = true;
  token.map = [start, close + 1];
  token.content = state.getLines(start + 1, close, state.blkIndent, false).trim();
  state.line = close + 1;
  return true;
}

export function mathPlugin(md) {
  md.inline.ruler.before('escape', 'math_inline', inline);
  md.block.ruler.before('fence', 'math_block', block, {alt: ['paragraph', 'reference', 'blockquote', 'list']});
  md.renderer.rules.math_inline = md.renderer.rules.math_block = (tokens, index, options, env) => {
    const {content, block: displayMode} = tokens[index];
    const tag = displayMode && /\\tag\{([A-Za-z0-9]+(?:\.\d+)*)\}\s*$/.exec(content);
    const tex = tag ? content.slice(0, tag.index).trimEnd() : content;
    const slot = env.equations.push({tex, displayMode}) - 1;
    // Titles, excerpts and the index need one plain-text representation of the formula.
    const marker = '<span data-formula="' + slot + '">' + md.utils.escapeHtml(tex) + '</span>';
    if (!displayMode) return marker;
    const id = tag && 'eq-' + tag[1].toLowerCase().replaceAll('.', '-');
    const anchor = id ? ' id="' + id + '"' : '';
    const number = id ? '<a class="eq-number" href="#' + id + '" aria-label="公式 ' + tag[1] + '">(' + tag[1] + ')</a>' : '';
    return '<div class="equation"' + anchor + '><div class="math-scroll">' + marker + '</div>' + number + '</div>\n';
  };
}

// A column header gets its name from the formula and any adjacent text (e.g.
// units). Label the MathML itself so the two representations aren't read twice.
function headerFormula(html, tex) {
  const {document} = parseHTML(html);
  const math = document.querySelector('math');
  function label(node) {
    const tag = node.localName;
    if (['mi', 'mn', 'mo', 'mtext'].includes(tag)) return node.textContent;
    const parts = [...node.children].map(label);
    if (parts.some(part => part == null)) return null;
    if (tag === 'mrow') return parts.join(node.querySelector('msub,msup,msubsup') ? ' ' : '');
    if (tag === 'msub') return parts[0] + ' 下标 ' + parts[1];
    if (tag === 'msup' || tag === 'msubsup') {
      const base = tag === 'msup' ? parts[0] : parts[0] + ' 下标 ' + parts[1];
      const exponent = parts.at(-1);
      return base + (exponent === '′' ? ' 撇' : ' 上标 ' + exponent);
    }
    return null;
  }
  // Keep the original expression for structures that cannot be flattened safely.
  math.setAttribute('aria-label', label(math.querySelector('semantics').firstElementChild) || tex);
  return document.toString();
}

// Insert the typeset math only after collecting the article's plain text and link targets.
// This avoids processing thousands of layout spans and indexing each equation three times.
export function typeset(html, equations) {
  const memo = new Map();
  return html.replace(/<span data-formula="(\d+)">[^<]*<\/span>/g, (_, i) => {
    const {tex, displayMode, inHeader} = equations[i];
    const key = (displayMode ? 'block:' : 'inline:') + tex;
    if (!memo.has(key)) {
      const rendered = katex.renderToString(tex, {
        displayMode, throwOnError: true, strict: 'error', trust: false, output: 'htmlAndMathml',
      });
      memo.set(key, rendered);
    }
    const formula = memo.get(key);
    return inHeader ? headerFormula(formula, tex) : formula;
  });
}
