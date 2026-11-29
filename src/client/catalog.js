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

function setupTagDisclosure(bar) {
  const choices=Array.from(bar.querySelectorAll("[data-tag]"));
  const more=document.createElement("button");
  more.className="tag-toggle";
  more.textContent="更多";
  more.type="button";
  bar.id="jg-tag-options";
  more.setAttribute("aria-controls",bar.id);
  more.setAttribute("aria-expanded","false");
  more.hidden=true;
  bar.append(more);
  let expanded=false, measuredWidth=0;

  function layout() {
    const width=bar.getBoundingClientRect().width;
    measuredWidth=width;
    if (!width) return;
    const focused=document.activeElement;
    for (const choice of choices) choice.hidden=false;
    more.hidden=false;
    const gap=parseFloat(getComputedStyle(bar).columnGap) || 0;
    const toggleWidth=more.getBoundingClientRect().width;
    const tags=choices.map(button=>({
      button,width:button.getBoundingClientRect().width,
      required:!button.dataset.tag || button.getAttribute("aria-pressed")==="true"
    }));
    const optional=tags.filter(tag=>!tag.required);

    // Budget two real flex rows. All selected choices stay reachable, even when
    // those choices alone take more space than the collapsed budget.
    function fits(limit,withToggle) {
      let row=1, used=0, taken=0;
      function add(itemWidth) {
        if (used && used+gap+itemWidth>width+.01) {row++;used=0}
        used=used ? used+gap+itemWidth : itemWidth;
      }
      for (const tag of tags) {
        if (tag.required || taken++<limit) add(tag.width);
        if (row>2) return false;
      }
      if (withToggle) add(toggleWidth);
      return row<=2;
    }
    let keep=optional.length;
    if (keep && !fits(keep,false)) {
      let low=0,high=keep;
      while (low<high) {
        const mid=Math.ceil((low+high)/2);
        if (fits(mid,true)) low=mid;
        else high=mid-1;
      }
      keep=low;
    }
    const overflow=optional.length-keep;
    if (!overflow) expanded=false;
    if (!expanded) for (const {button} of optional.slice(keep)) button.hidden=true;
    more.hidden=!overflow;
    more.textContent=expanded ? "收起" : "更多";
    more.setAttribute("aria-expanded",String(expanded));
    more.setAttribute("aria-label",expanded ? "收起标签" : "展开其余 "+overflow+" 个标签");
    if (focused===more && more.hidden) choices[0]?.focus({preventScroll:true});
    else if (choices.includes(focused) && focused.hidden) more.focus({preventScroll:true});
  }
  more.addEventListener("click",event=>{
    const firstHidden=choices.find(button=>button.hidden);
    expanded=!expanded;
    layout();
    if (expanded && event.detail===0) firstHidden?.focus();
  });
  new ResizeObserver(()=>{
    if (bar.getBoundingClientRect().width!==measuredWidth) layout();
  }).observe(bar);
  document.fonts?.ready.then(layout);
  return layout;
}

function setupCatalog(page, hover) {
  const bar = page.querySelector(".catalog-tags");
  const grid = page.querySelector(".catalog-grid");
  const cards = [...grid.children].map(card => ({card, tags:JSON.parse(card.dataset.tags)}));
  const choices = [...bar.querySelectorAll("[data-tag]")];
  const empty = page.querySelector(".catalog-empty");
  const reset = empty.querySelector("[data-reset-filters]");
  const tally = page.querySelector(".catalog-tally");
  const labels = new Map(choices.map(button => [button.dataset.tag, button.querySelector(".tag-cover").dataset.label]));
  const reduced = matchMedia("(prefers-reduced-motion:reduce)");
  let selected = [];

  page.querySelector(".catalog-tools").hidden = !cards.length;
  hover(bar,"[data-tag]");
  hover(grid,"[data-card]");
  const layoutTags = setupTagDisclosure(bar);
  const motions = new Map();
  function stopMotions() {
    for (const animation of motions.values()) animation.cancel();
    motions.clear();
  }
  reduced.addEventListener("change",stopMotions);
  function update(keys, animate = false) {
    selected = [...new Set(keys.map(normalize).filter(key => key && labels.has(key)))];
    const before = new Map();
    if (animate && !reduced.matches && grid.animate) {
      const gridBox = grid.getBoundingClientRect();
      for (const {card} of cards) {
        if (card.hidden) continue;
        const box = card.getBoundingClientRect();
        before.set(card,{x:box.left-gridBox.left,y:box.top-gridBox.top,opacity:Number(getComputedStyle(card).opacity)});
      }
    }
    stopMotions();
    const counts = new Map();
    let total = 0;
    for (const {card,tags} of cards) {
      card.hidden = !selected.every(key => tags.includes(key));
      if (card.hidden) continue;
      total++;
      for (const key of new Set(tags)) counts.set(key,(counts.get(key) || 0)+1);
    }
    for (const button of choices) {
      const key = button.dataset.tag;
      const count = key ? counts.get(key) || 0 : cards.length;
      button.setAttribute("aria-pressed",String(key ? selected.includes(key) : !selected.length));
      button.setAttribute("aria-label",labels.get(key)+"，"+count+" 篇");
      button.querySelector(".tag-count").textContent = count;
      button.querySelector(".tag-cover").dataset.count = count;
    }
    tally.textContent = total+" 篇";
    empty.hidden = total > 0;
    empty.querySelector("p").textContent = selected.length ? "没有文章同时包含这些标签。" : "还没有公开文章。";
    reset.hidden = !selected.length;
    layoutTags();
    if (animate && !reduced.matches && grid.animate) {
      for (const {card} of cards) {
        if (card.hidden) continue;
        const old = before.get(card);
        const dx = old ? old.x-card.offsetLeft : 0;
        const dy = old ? old.y-card.offsetTop : 0;
        if (old && Math.abs(dx)<1 && Math.abs(dy)<1 && old.opacity>.995) continue;
        const animation = card.animate(
          [{translate:dx+"px "+dy+"px",opacity:old?.opacity ?? 0},{translate:"0 0",opacity:1}],
          {id:"jg-card-filter",duration:old ? 320 : 200,easing:"cubic-bezier(.22,.72,.2,1)"}
        );
        motions.set(card,animation);
        animation.onfinish = () => { if (motions.get(card)===animation) motions.delete(card) };
      }
    }
  }
  function change(keys) {
    update(keys,true);
    const url = new URL(location.href);
    url.searchParams.delete("tag");
    for (const key of selected) url.searchParams.append("tag",labels.get(key));
    history.replaceState(history.state,"",url);
  }
  function fromURL() {update(new URLSearchParams(location.search).getAll("tag"))}
  bar.addEventListener("click",event => {
    const button = event.target.closest("[data-tag]");
    if (!button) return;
    const key = button.dataset.tag;
    if (!key) change([]);
    else change(selected.includes(key) ? selected.filter(tag => tag!==key) : [...selected,key]);
  });
  reset.addEventListener("click",() => {change([]);choices[0].focus()});
  window.addEventListener("popstate",fromURL);
  fromURL();
  return () => selected.map(key => ({key,label:labels.get(key)}));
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
      loading ??= fetch(dialog.dataset.indexUrl).then(response => {
        if (!response.ok) throw Error("Search index HTTP "+response.status);
        return response.json();
      });
      index = await loading;
      if (dialog.open) render();
    } catch {
      loading = null;
      status.textContent = "文章索引暂时无法加载，请关闭后重试。";
    }
  }
  opener.addEventListener("click",() => open(opener));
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
    feature.dataset.cover = "text";
    cover.closest("figure").hidden = true;
    feature.querySelector(".feature-deck").hidden = true;
    feature.querySelector(".feature-excerpt").hidden = feature.hasAttribute("data-no-excerpt");
  }
  cover.addEventListener("error",fallbackCover,{once:true});
  if (cover.complete && !cover.naturalWidth) fallbackCover();
}
const catalog = root.querySelector('[data-screen="categories"]');
setupSearch(catalog ? setupCatalog(catalog,hover) : () => []);

