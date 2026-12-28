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
  // The bar changes height when choices wrap. Measure only width, outside the
  // observer callback, so the update cannot trigger a synchronous resize loop.
  let pending = 0;
  new ResizeObserver(()=>{
    if (pending) return;
    pending = requestAnimationFrame(()=>{
      pending = 0;
      if (bar.getBoundingClientRect().width!==measuredWidth) layout();
    });
  }).observe(bar.parentElement);
  document.fonts?.ready.then(layout);
  return layout;
}

// Run as soon as the static cards exist, even on a slow module connection.
(function setupCatalog(page) {
  const normalize = value => value.normalize("NFKC").toLowerCase().trim();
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
      button.setAttribute("aria-label",labels.get(key)+" "+count+" 篇");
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
  page.selectedTags = () => selected.map(key => ({key,label:labels.get(key)}));
})(document.currentScript.parentElement);
