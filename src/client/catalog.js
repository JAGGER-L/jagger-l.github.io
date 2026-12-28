import { normalize, technicalTitle } from "../lib/title.js";

const root = document.getElementById("jagger-prototype");

function createSurfaceHover() {
  const motion = matchMedia("(hover:hover) and (pointer:fine) and (prefers-reduced-motion:no-preference) and (forced-colors:none)");
  if (typeof root.animate!=="function") return ()=>{};
  let lastSample=null;
  document.addEventListener("pointermove",event=>{
    if (event.pointerType!=="touch" && motion.matches) lastSample={x:event.clientX,y:event.clientY,id:event.pointerId};
  },{capture:true,passive:true});

  function boundary(box,innerX,innerY,outside) {
    const x=Math.max(0,Math.min(box.width,innerX-box.left)),y=Math.max(0,Math.min(box.height,innerY-box.top));
    if (outside && (outside.x<=box.left || outside.x>=box.right || outside.y<=box.top || outside.y>=box.bottom)) {
      const dx=outside.x-box.left-x,dy=outside.y-box.top-y;
      const tx=dx===0 ? Infinity : ((dx>0 ? box.width : 0)-x)/dx;
      const ty=dy===0 ? Infinity : ((dy>0 ? box.height : 0)-y)/dy;
      const t=Math.max(0,Math.min(1,tx,ty));
      return {x:x+t*dx,y:y+t*dy};
    }
    // When a page first appears beneath a stationary pointer there is no prior track.
    const nearest=Math.min(x,box.width-x,y,box.height-y);
    if (nearest===x) return {x:0,y};
    if (nearest===box.width-x) return {x:box.width,y};
    return {x,y:nearest===y?0:box.height};
  }
  function cross(event,item,entering) {
    if (!item || item.contains(event.relatedTarget) || event.pointerType==="touch" || !motion.matches) return;
    const box=item.getBoundingClientRect();
    if (!box.width || !box.height) return;
    const sample=lastSample?.id===event.pointerId ? lastSample : null;
    const {x,y}=entering || !sample
      ? boundary(box,event.clientX,event.clientY,sample)
      : boundary(box,sample.x,sample.y,{x:event.clientX,y:event.clientY});
    const edge=Math.ceil(Math.hypot(Math.max(x,box.width-x),Math.max(y,box.height-y)))+1;
    const circle=radius=>`circle(${radius}px at ${x}px ${y}px)`;
    const wash=item.querySelector(".surface-wash"), running=wash.getAnimations()[0];
    // Keep the visible shape on a quick reversal, then move its centre to the new boundary point.
    const start=running ? getComputedStyle(wash).clipPath : circle(entering ? 0 : edge);
    if (running) running.cancel();
    if (!item.querySelector("a:focus-visible")) {
      wash.animate([{clipPath:start},{clipPath:circle(entering ? edge : 0)}],
        {duration:entering ? 460 : 390,easing:"cubic-bezier(.26,.72,.26,1)"});
    }
  }
  function clear() {
    lastSample=null;
    for (const el of root.querySelectorAll(".surface-wash")) {
      for (const animation of el.getAnimations()) animation.cancel();
    }
  }
  motion.addEventListener("change",clear);
  window.addEventListener("blur",clear);
  document.addEventListener("visibilitychange",()=>{if (document.hidden) clear()});
  return (list,selector)=>{
    list.addEventListener("pointerover",event=>cross(event,event.target.closest(selector),true));
    list.addEventListener("pointerout",event=>cross(event,event.target.closest(selector),false));
    list.addEventListener("pointercancel",clear);
  };
}

function setupSearch(selectedTags) {
  const dialog = root.querySelector("#jg-search-dialog");
  const opener = root.querySelector("#jg-open-search");
  const input = dialog.querySelector("#jg-search");
  const clear = dialog.querySelector(".search-dismiss");
  const results = dialog.querySelector(".search-results");
  const status = dialog.querySelector(".search-status");
  const scope = dialog.querySelector(".search-scope");
  let index, loading, returnFocus;

  async function loadIndex() {
    const response = await fetch(dialog.dataset.indexUrl);
    if (!response.ok) throw Error("Search index HTTP "+response.status);
    const records = await response.json();
    if (!Array.isArray(records) || !records.every(record =>
      ["slug","title","date","corpus"].every(key=>typeof record?.[key] === "string") &&
      record.slug && record.title && record.url === root.dataset.base+"articles/"+encodeURIComponent(record.slug)+"/" &&
      Array.isArray(record.tags) && record.tags.every(tag=>typeof tag === "string")
    )) throw Error("Invalid search index");
    return records;
  }

  function render() {
    const tags = selectedTags();
    const terms = normalize(input.value).split(/\s+/u).filter(Boolean);
    clear.hidden = !input.value;
    scope.textContent = tags.map(({label}) => "#"+label).join("  ");
    scope.hidden = !tags.length;
    results.replaceChildren();
    if (!index) return;
    const matches = index.filter(record => tags.every(({key}) => record.tags.includes(key)) &&
      terms.every(term => record.corpus.includes(term)));
    status.textContent = matches.length ? (terms.length ? matches.length+" 篇匹配" : "最近文章") :
      (tags.length ? "所选标签下没有匹配的文章" : "没有匹配的文章");
    const fragment = document.createDocumentFragment();
    for (const record of terms.length ? matches : matches.slice(0,6)) {
      const link = document.createElement("a");
      link.className = "search-result";
      link.href = record.url;
      link.dataset.articleLink = "";
      link.dataset.go = record.slug;
      const title = document.createElement("span");
      title.className = "search-result-title";
      title.innerHTML = technicalTitle(record.title,terms);
      const date = document.createElement("time");
      date.dateTime = record.date;
      date.textContent = record.date.replaceAll("-",".");
      link.append(title,date);
      fragment.append(link);
    }
    results.append(fragment);
    results.scrollTop = 0;
  }
  function fitViewport() {
    const view = window.visualViewport;
    if (!view || !dialog.open) return;
    dialog.style.setProperty("--search-view-width", Math.min(view.width,document.documentElement.clientWidth)+"px");
    dialog.style.setProperty("--search-view-height",view.height+"px");
    dialog.style.setProperty("--search-view-left",view.offsetLeft+"px");
    dialog.style.setProperty("--search-view-top",view.offsetTop+"px");
  }
  window.visualViewport?.addEventListener("resize",fitViewport);
  window.visualViewport?.addEventListener("scroll",fitViewport);
  async function open(trigger) {
    if (!dialog.open) {
      returnFocus = trigger;
      input.value = "";
      dialog.showModal();
      fitViewport();
    }
    input.focus({preventScroll:true});
    render();
    if (index) return;
    status.textContent = "正在加载文章索引…";
    try {
      loading ??= loadIndex();
      index = await loading;
      if (dialog.open) render();
    } catch {
      index = null;
      status.textContent = "文章索引暂时无法加载，请关闭后重试。";
    } finally {
      loading = null;
    }
  }
  opener.addEventListener("click",() => open(opener));
  opener.disabled = false;
  dialog.querySelector(".search-close").addEventListener("click",() => dialog.close());
  dialog.addEventListener("close",() => {
    if (returnFocus?.isConnected) returnFocus.focus({preventScroll:true});
    returnFocus = null;
  });
  function outside(event) {
    const box = dialog.getBoundingClientRect();
    return event.clientX<box.left || event.clientX>box.right || event.clientY<box.top || event.clientY>box.bottom;
  }
  let backdrop = false;
  dialog.addEventListener("pointerdown",event => {backdrop = event.target===dialog && outside(event)});
  dialog.addEventListener("click",event => {
    if (backdrop && event.target===dialog && outside(event)) dialog.close();
    backdrop = false;
  });
  window.addEventListener("pageshow",event => {
    if (event.persisted && dialog.open) dialog.close();
  });
  input.addEventListener("input",render);
  clear.addEventListener("click",() => {input.value="";render();input.focus()});
  dialog.addEventListener("keydown",event => {
    if (event.isComposing || event.keyCode===229 || event.ctrlKey || event.altKey || event.metaKey) return;
    const links = [...results.children];
    if (event.key==="Enter" && event.target===input) {
      event.preventDefault();
      links[0]?.click();
    }
    if (!["ArrowUp","ArrowDown"].includes(event.key) || !links.length) return;
    const i = links.indexOf(document.activeElement);
    if (i<0 && event.target!==input) return;
    event.preventDefault();
    const next = event.key==="ArrowDown" ? links[Math.min(i+1,links.length-1)] : links[i-1] || input;
    next.focus({preventScroll:true});
    if (next!==input) next.scrollIntoView({block:"nearest"});
  });
  document.addEventListener("keydown",event => {
    if (!(event.ctrlKey || event.metaKey) || event.altKey || event.shiftKey || event.key.toLowerCase()!=="k" ||
      event.isComposing || document.querySelector("dialog[open]:not(#jg-search-dialog)")) return;
    event.preventDefault();
    if (!event.repeat) open(document.activeElement);
  });
}

const hover = createSurfaceHover();
const rows = root.querySelector('[data-list="index"]');
if (rows) hover(rows,"[data-row]");
const cover = root.querySelector(".feature-image img");
if (cover) {
  function fallbackCover() {
    const feature = cover.closest(".feature");
    // Keep the same grid area even when a slow image ultimately fails.
    feature.dataset.cover = "fallback";
    const excerpt = feature.querySelector(".feature-excerpt");
    if (feature.hasAttribute("data-no-excerpt") ||
        excerpt.textContent.trim() === feature.querySelector(".feature-deck").textContent.trim()) {
      excerpt.querySelector("p").textContent = cover.alt || "封面暂时无法显示";
    }
    excerpt.hidden = false;
  }
  cover.addEventListener("error",fallbackCover,{once:true});
  if (cover.complete && !cover.naturalWidth) fallbackCover();
}
if (root.dataset.page==="categories") {
  hover(root.querySelector(".catalog-tags"),"[data-tag]");
  hover(root.querySelector(".catalog-grid"),"[data-card]");
}
setupSearch(() => root.querySelector('[data-screen]')?.selectedTags?.() ?? []);

