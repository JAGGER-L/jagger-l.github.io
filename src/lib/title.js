// Keep the same break opportunities on the cover, article, catalogue and search results.
const quantity = /[+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[零〇一二两三四五六七八九十百千万]+/u;
const unit = /纳秒|微秒|毫秒|分钟|小时|秒|字节|比特|[个篇本章节页轮条次组步种项张份层核倍位]|(?:[KMGTPE]i?[Bb]|[kMGT]?Hz|[munpμµ]?s|tokens?)(?:\/s)?(?![a-z\d_])|[%％]/iu;
const identifier = /[a-z\d_]+(?:[-.:/][a-z\d_]+)*(?:\(\)|\+\+|#)?/iu;
// Keep short parallel phrases together when a title wraps after a technical term.
const parallel = /\p{Script=Han}{2,6}(?=与)|与\p{Script=Han}{2,6}(?=$)/u;
const titleTerms = new RegExp(`(?:${quantity.source})[ \\u00a0\\u202f]*(?:${unit.source})|${identifier.source}|${parallel.source}|\\p{Script=Han}[的地得]`, "giu");
const breakIdentifier = /(?<=[_./:-])(?=[\da-zA-Z])|(?<=[a-z])(?=[A-Z])/g;
const entities = {"&":"&amp;", "<":"&lt;", ">":"&gt;"};

export const normalize = value => value.normalize("NFKC").toLowerCase().trim();
const escapeText = value => value.replace(/[&<>]/g, char => entities[char]);

function highlights(text, terms) {
  const words = [...new Set(terms.filter(Boolean))].sort((a,b) => b.length-a.length);
  if (!words.length) return [];
  const pattern = new RegExp(words.map(word => word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|"), "gu");
  const folded = text.normalize("NFKC").toLowerCase();
  const matches = [...folded.matchAll(pattern)];
  if (folded.length === text.length) return matches.map(m => [m.index, m.index+m[0].length]);
  const offsets = [];
  // Compatibility characters can represent several search characters in one glyph.
  for (const {segment,index} of new Intl.Segmenter().segment(text)) {
    for (let i=0; i<segment.normalize("NFKC").toLowerCase().length; i++) offsets.push([index,index+segment.length]);
  }
  return matches.map(m => [offsets[m.index][0], offsets[m.index+m[0].length-1][1]]);
}

export function technicalTitle(text, terms = []) {
  const hits = highlights(text, terms);
  function slice(start, end) {
    if (start === end) return "";
    let html = "", cursor = start;
    for (const [from,to] of hits) {
      if (from >= end) break;
      if (to <= cursor) continue;
      const visible = Math.max(cursor,from);
      html += escapeText(text.slice(cursor,visible)) + "<mark>" + escapeText(text.slice(visible,Math.min(end,to))) + "</mark>";
      cursor = Math.min(end,to);
    }
    return html + escapeText(text.slice(cursor,end));
  }
  let html = "", cursor = 0;
  for (const {index,0:value} of text.matchAll(titleTerms)) {
    html += slice(cursor,index) + '<span class="title-term">';
    let start = index;
    if (value.length > 16) {
      for (const boundary of value.matchAll(breakIdentifier)) {
        html += slice(start,index+boundary.index) + "<wbr>";
        start = index+boundary.index;
      }
    }
    cursor = index+value.length;
    html += slice(start,cursor) + "</span>";
  }
  return html + slice(cursor,text.length);
}
