// The appendix is the canonical data, including the typeset symbols and the
// links to the exact sections where each term is used.
function setupSymbols(panel) {
  const dialog = panel.querySelector(".symbol-lookup");
  if (!dialog) return;
  const field = dialog.querySelector("input");
  const status = dialog.querySelector("output");
  const list = dialog.querySelector(".symbol-results");
  let records;
  const normalize = value => value.normalize("NFKC").toLowerCase()
    .replace(/\\(?:mathbf|mathscr|mathcal|mathrm|boldsymbol|operatorname|tilde|bar|rm)\b/g, "")
    .replace(/[′’]/g, "'").replace(/[^\p{L}\p{N}'.]/gu, "");
  function index() {
    return [...panel.querySelectorAll(".symbol-table tbody tr")].map(row => {
      const [symbol, definition, shape, position] = row.cells;
      const target = position.querySelector("a");
      const keywords = [...symbol.querySelectorAll("annotation")].map(el=>el.textContent).join(" ");
      const symbolKey = normalize(keywords || symbol.textContent);
      const description = normalize(row.textContent);
      const content = document.createElement("div");
      content.setAttribute("role", "listitem");
      const link = document.createElement("a");
      link.href = target.getAttribute("href");
      for (const cell of [symbol, definition, shape, position]) {
        const part = document.createElement("span");
        if (cell === position) part.textContent = position.textContent + " ↗";
        else for (const child of cell.childNodes) part.append(child.cloneNode(true));
        link.append(part);
      }
      content.append(link);
      return {content, symbolKey, description};
    });
  }
  function search() {
    const query = normalize(field.value);
    const matched = records.filter(r=>r.symbolKey.includes(query) || r.description.includes(query));
    if (query) {
      const rank = key=>key === query ? 0 : key.startsWith(query) ? 1 : key.includes(query) ? 2 : 3;
      matched.sort((a,b)=>rank(a.symbolKey)-rank(b.symbolKey));
    }
    list.replaceChildren(...matched.map(r=>r.content));
    status.textContent = matched.length ? matched.length + " 条定义 · 选择一项回到正文" : "没有匹配项，试试中文名或代码字段。";
    list.scrollTop = 0;
  }
  for (const parent of panel.querySelectorAll(".reading-rail,.toc-title")) {
    const button = document.createElement("button");
    button.className = "symbol-toggle";
    button.type = "button";
    button.textContent = "符号查询";
    button.setAttribute("aria-haspopup","dialog");
    button.setAttribute("aria-controls",dialog.id);
    button.addEventListener("click",()=>{
      records ??= index();
      panel.querySelector(".mobile-toc")?.removeAttribute("open");
      search();
      dialog.showModal();
      field.focus({preventScroll:true});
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
    if (e.isComposing) return;
    if (e.key === "Escape") {
      e.preventDefault();
      dialog.close();
    }
    if (e.key === "Enter") list.querySelector("a")?.click();
    if (e.key === "ArrowDown") {
      e.preventDefault();
      list.querySelector("a")?.focus();
    }
  });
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
    button.setAttribute("aria-haspopup","dialog");
    button.setAttribute("aria-label","放大查看，" + img.alt);
    img.replaceWith(button);
    button.append(img);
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
  setupDiagrams(panel);
  panel.querySelector(".prose").addEventListener("click",event=>{
    const citation = event.target.closest(".bib-ref");
    if (!citation) return;
    panel.querySelector(".bib-return.is-origin")?.classList.remove("is-origin");
    panel.querySelector('.bib-return[href="#'+citation.id+'"]')?.classList.add("is-origin");
  });
  if (panel.dataset.screen === "mla") import("./mla.js").then(({setupExamples})=>setupExamples(panel));
}
