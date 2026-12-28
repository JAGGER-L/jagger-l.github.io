// The appendix is the canonical data, including the typeset symbols and the
// links to the exact sections where each term is used.
function setupSymbols(panel) {
  const dialog = panel.querySelector(".symbol-lookup");
  if (!dialog) return;
  const field = dialog.querySelector("input");
  const status = dialog.querySelector("output");
  const list = dialog.querySelector(".symbol-results");
  let records;
  const symbolKey = value => value.normalize("NFKC")
    .replace(/\\(?:mathbf|mathscr|mathcal|mathrm|boldsymbol|operatorname|rm)\b/g, "")
    .replace(/[′’]/g, "'").replace(/[{}\s\u200b]/gu, "");
  const words = value => symbolKey(value).toLowerCase().replace(/[^\p{L}\p{N}'.]/gu, "");
  function aliases(cell) {
    const keys = new Set();
    // Split lists such as B,L without treating subscript indices t,i as symbols.
    const formulas = cell.querySelectorAll("annotation");
    for (const formula of formulas) {
      for (const part of formula.textContent.split(/,(?![^{}()]*[})])/)) keys.add(symbolKey(part));
      keys.add(symbolKey(formula.parentElement.firstElementChild.textContent));
    }
    if (!formulas.length) for (const part of cell.textContent.split(/[,，]/)) keys.add(symbolKey(part));
    return [...keys].filter(Boolean);
  }
  function index() {
    return [...panel.querySelectorAll(".symbol-table tbody tr")].map(row => {
      const [symbol, definition, shape, position] = row.cells;
      const target = position.querySelector("a");
      const keys = aliases(symbol);
      const description = words(definition.textContent + " " + shape.textContent + " " + position.textContent);
      const content = document.createElement("div");
      content.setAttribute("role", "listitem");
      const link = document.createElement("a");
      link.href = target.getAttribute("href");
      // Keep Tab moving through results after ArrowDown, including in WebKit.
      link.tabIndex = 0;
      for (const cell of [symbol, definition, shape, position]) {
        const part = document.createElement("span");
        if (cell === position) part.textContent = position.textContent + " ↗";
        else for (const child of cell.childNodes) part.append(child.cloneNode(true));
        link.append(part);
      }
      content.append(link);
      return {content, keys, description};
    });
  }
  function search() {
    const query = symbolKey(field.value), text = words(field.value);
    function rank({keys,description}) {
      if (!field.value.trim()) return 0;
      if (keys.includes(query)) return 0;
      if (query && keys.some(key=>key.startsWith(query))) return 1;
      if (query && keys.some(key=>key.includes(query))) return 2;
      if (text && description.includes(text)) return 3;
      return -1;
    }
    const matched = records.map(entry=>({content:entry.content,rank:rank(entry)}))
      .filter(entry=>entry.rank>=0).sort((a,b)=>a.rank-b.rank);
    // Reset the previous scroll position before changing the typeset rows.
    list.scrollTop = 0;
    list.replaceChildren(...matched.map(entry=>entry.content));
    list.hidden = matched.length === 0;
    status.textContent = matched.length ? matched.length + " 条定义 · 选择一项回到正文" : "没有匹配项，试试中文名或代码字段。";
  }
  const parents = panel.querySelector(".toc-title") ? panel.querySelectorAll(".reading-rail,.toc-title") : [panel.querySelector(".read-header")];
  for (const parent of parents) {
    const button = document.createElement("button");
    button.className = "symbol-toggle";
    button.type = "button";
    button.textContent = "符号查询";
    button.setAttribute("aria-haspopup","dialog");
    button.setAttribute("aria-controls",dialog.id);
    button.addEventListener("click",()=>{
      panel.querySelector(".mobile-toc")?.removeAttribute("open");
      if (!records) {
        records = index();
        search();
      }
      dialog.showModal();
      // A closed dialog has no scroll box. Keep the first Enter target in view.
      list.scrollTop = 0;
      field.select();
    });
    parent.append(button);
  }
  dialog.addEventListener("click",e=>{
    const bounds = dialog.getBoundingClientRect();
    if (e.target === dialog && (e.clientX < bounds.left || e.clientX > bounds.right ||
      e.clientY < bounds.top || e.clientY > bounds.bottom)) dialog.close();
  });
  field.addEventListener("input",search);
  field.addEventListener("keydown",e=>{
    if (e.isComposing || e.keyCode===229) return;
    if (e.key === "Escape") {
      e.preventDefault();
      dialog.close();
    }
    if (e.key === "Enter") {
      e.preventDefault();
      list.querySelector("a")?.click();
    }
    if (e.key === "ArrowDown") {
      e.preventDefault();
      list.querySelector("a")?.focus();
    }
  });
}

function setupEquations(panel) {
  // Reading scrollWidth here can restart layout as WebKit reveals an equation.
  // The viewport and the max-content formula can resize independently.
  const sizes = new WeakMap();
  const observer = new ResizeObserver(entries=>{
    const changed = new Set();
    for (const entry of entries) {
      sizes.set(entry.target,entry);
      if (entry.contentRect.width>0) changed.add(entry.target.closest(".math-scroll"));
    }
    for (const scroller of changed) {
      const box = sizes.get(scroller), math = sizes.get(scroller.firstElementChild);
      if (!box?.contentRect.width || !math?.contentRect.width) continue;
      // Both widths include the scroller's padding. Round them separately
      // just as clientWidth and scrollWidth do at the one-pixel threshold.
      const width = box.borderBoxSize?.[0]?.inlineSize ?? box.contentRect.width;
      const overflow = math.contentRect.width - box.contentRect.width;
      if (Math.round(width + overflow) > Math.round(width) + 1) {
        const label = scroller.nextElementSibling?.getAttribute("aria-label") || "公式";
        scroller.tabIndex = 0;
        scroller.setAttribute("role","group");
        scroller.setAttribute("aria-label",label+"，可水平滚动");
      } else {
        for (const attr of ["tabindex","role","aria-label"]) scroller.removeAttribute(attr);
      }
    }
  });
  for (const scroller of panel.querySelectorAll(".math-scroll")) {
    observer.observe(scroller);
    observer.observe(scroller.firstElementChild);
  }
}

function setupDiagrams(panel) {
  const figures = panel.querySelectorAll(".md-figure");
  if (!figures.length) return;
  const dialog = document.createElement("dialog");
  dialog.className = "diagram-detail";
  dialog.setAttribute("aria-label","查看大图");
  const close = document.createElement("button");
  close.type = "button";
  close.textContent = "关闭";
  close.addEventListener("click",()=>dialog.close());
  const scroll = document.createElement("div");
  const image = document.createElement("img");
  const caption = document.createElement("p");
  scroll.append(image);
  dialog.append(close,scroll,caption);
  panel.append(dialog);
  dialog.addEventListener("click",event=>{
    if (event.target === dialog) dialog.close();
  });
  for (const figure of figures) {
    const img = figure.querySelector("img");
    if (!img) continue;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "diagram-open";
    button.disabled = true;
    button.setAttribute("aria-haspopup","dialog");
    button.setAttribute("aria-label","放大查看，" + img.alt);
    img.replaceWith(button);
    button.append(img);
    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "diagram-retry";
    retry.textContent = "图片未能加载，重试";
    function failed() {
      button.disabled = true;
      button.after(retry);
    }
    function ready() {
      if (!img.naturalWidth) return failed();
      button.disabled = false;
      retry.remove();
    }
    img.addEventListener("load",ready);
    img.addEventListener("error",failed);
    if (img.complete) ready();
    retry.addEventListener("click",()=>{
      retry.remove();
      img.src = img.src;
    });
    button.addEventListener("click",()=>{
      image.alt = img.alt;
      image.src = img.currentSrc || img.src;
      caption.textContent = figure.querySelector("figcaption")?.textContent || img.alt;
      dialog.showModal();
      scroll.scrollTo(0,0);
    });
  }
}

export function setupTechnicalArticle(panel) {
  setupSymbols(panel);
  setupEquations(panel);
  setupDiagrams(panel);
  panel.querySelector(".prose").addEventListener("click",event=>{
    const citation = event.target.closest(".bib-ref");
    if (!citation) return;
    panel.querySelector(".bib-return.is-origin")?.classList.remove("is-origin");
    panel.querySelector('.bib-return[href="#'+citation.id+'"]')?.classList.add("is-origin");
  });
  if (panel.dataset.screen === "mla") import("./mla.js").then(({setupExamples})=>setupExamples(panel))
    .catch(error=>console.warn("交互示例未能加载，仍可阅读正文。",error));
}
