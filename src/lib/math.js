import katex from 'katex';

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
    const marker = '<span data-formula="' + slot + '"></span>';
    if (!displayMode) return marker;
    const id = tag && 'eq-' + tag[1].toLowerCase().replaceAll('.', '-');
    const anchor = id ? ' id="' + id + '"' : '';
    const number = id ? '<a class="eq-number" href="#' + id + '" aria-label="公式 ' + tag[1] + '">(' + tag[1] + ')</a>' : '';
    return '<div class="equation"' + anchor + '><div class="math-scroll">' + marker + '</div>' + number + '</div>\n';
  };
}

// Insert the typeset math only after collecting the article's plain text and link targets.
// This avoids processing thousands of layout spans and indexing each equation three times.
export function typeset(html, equations) {
  const memo = new Map();
  return html.replace(/<span data-formula="(\d+)"><\/span>/g, (_, i) => {
    const {tex, displayMode} = equations[i];
    const key = (displayMode ? 'block:' : 'inline:') + tex;
    if (!memo.has(key)) {
      const rendered = katex.renderToString(tex, {
        displayMode, throwOnError: true, strict: 'error', trust: false, output: 'htmlAndMathml',
      });
      memo.set(key, rendered);
    }
    return memo.get(key);
  });
}
