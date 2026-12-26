import "../styles/reader.css";

const root = document.getElementById("jagger-prototype");
const viewport = {
  top: () => window.scrollY,
  height: () => document.documentElement.clientHeight,
  max: () => Math.max(0,document.scrollingElement.scrollHeight-document.documentElement.clientHeight),
  offset: () => 0,
  scrollTo: y => window.scrollTo({top:y,behavior:"instant"})
};
function pageTop(el) {return window.scrollY+el.getBoundingClientRect().top}
function passageInset(target) {return Math.max(20,parseFloat(getComputedStyle(target).scrollMarginTop) || 0)}

function setupScrollReveal(view) {
  const band=document.createElement("div");
  band.className="scroll-reveal";
  band.setAttribute("aria-hidden","true");
  const canvas=document.createElement("canvas"), painter=canvas.getContext("2d");
  band.append(canvas);
  const motion=matchMedia("screen and (prefers-reduced-motion:no-preference) and (forced-colors:none)");
  const exposure=1050, restDelay=135, release=430, samples=[];
  const rows=96;
  canvas.width=1; canvas.height=rows;
  const pixels=painter?.createImageData(1,rows);
  let paperCSS="";
  const clamp=t=>Math.max(0,Math.min(1,t));
  const smooth=t=>{t=clamp(t);return t*t*(3-2*t)};
  let frame=0, previousY=0, direction=0, panel=null, rail=null, railHeight=0;

  function clear() {
    if (frame) cancelAnimationFrame(frame);
    frame=0; direction=0; samples.length=0;
    previousY=Math.max(0,view.top());
    band.removeAttribute("data-moving");
  }
  function drawField(now,depth) {
    const css=getComputedStyle(root).backgroundColor;
    if (css!==paperCSS) {
      painter.fillStyle=css;
      painter.fillRect(0,0,1,1);
      const color=painter.getImageData(0,0,1,1).data;
      for (let k=0;k<pixels.data.length;k+=4) pixels.data.set(color,k);
      paperCSS=css;
    }
    const newest=samples.at(-1);
    const gain=1-smooth((now-newest.time-restDelay)/release);
    let near=samples.length-1;
    for (let ring=0;ring<rows;ring++) {
      const distance=(ring+.5)*depth/rows;
      while (near>1 && Math.abs(newest.y-samples[near-1].y)<distance) near--;
      const a=samples[near], b=samples[near-1];
      const along=clamp((distance-Math.abs(newest.y-a.y))/Math.max(.001,Math.abs(a.y-b.y)));
      // A notched wheel may expose a whole strip in one event. Distance still
      // orders those pixels when their timestamps are practically identical.
      const fraction=clamp(Math.max((now-a.time+(a.time-b.time)*along)/exposure,distance/168));
      const feather=smooth((depth-distance)/Math.min(21,depth*.28));
      const row=direction>0 ? rows-1-ring : ring;
      pixels.data[row*4+3]=255*gain*feather*.96*(1-smooth((fraction-.38)/.22));
    }
    painter.putImageData(pixels,0,0);
  }
  function resize() {
    clear();
    if (!panel) return;
    const spansText=rail && getComputedStyle(rail).getPropertyValue("--spans-reading-column").trim()==="1";
    railHeight=spansText ? rail.getBoundingClientRect().height : 0;
    panel.style.setProperty("--chapter-bar-height",railHeight+"px");
  }
  function paint(now) {
    frame=0;
    const newest=samples.at(-1);
    if (!newest || now-newest.time>=restDelay+release || !motion.matches) {clear();return}
    while (samples.length>2 && now-samples[1].time>=exposure) samples.shift();

    const viewTop=view.offset(), height=view.height(), mast=root.mastheadInset();
    const railDocked=railHeight && (rail.hasAttribute("data-docked") || rail.getBoundingClientRect().top<=viewTop+mast+1);
    const top=mast+(railDocked ? railHeight : 0);
    const bottom=height;
    const depth=Math.min(216,(bottom-top)*.29,Math.abs(newest.y-samples[0].y));
    if (depth>0) {
      const box=band.getBoundingClientRect(), edge=direction>0 ? bottom-depth : top;
      drawField(now,depth);
      band.style.setProperty("--reveal-top",viewTop-box.top+edge+"px");
      band.style.setProperty("--reveal-depth",depth+"px");
      band.setAttribute("data-moving","");
    }
    frame=requestAnimationFrame(paint);
  }
  function scroll() {
    if (!panel || !motion.matches || !painter) return;
    const y=Math.max(0,view.top()), delta=y-previousY;
    if (!delta) return;
    if (Math.abs(delta)>=view.height()) {clear();return}
    const now=performance.now(), sign=Math.sign(delta);
    if (sign!==direction || !samples.length || now-samples.at(-1).time>=restDelay+release) {
      samples.length=0;
      samples.push({y:previousY,time:now-16});
    }
    direction=sign; previousY=y;
    samples.push({y,time:now});
    if (!frame) frame=requestAnimationFrame(paint);
  }
  const size=new ResizeObserver(resize);
  size.observe(root);
  for (const target of [root,window]) target.addEventListener("scroll",scroll,{passive:true});
  window.addEventListener("resize",resize);
  root.addEventListener("jg-viewport-change",resize);
  motion.addEventListener("change",clear);
  document.addEventListener("visibilitychange",clear);
  return {
    show(next) {
      if (rail) size.unobserve(rail);
      panel=next;
      rail=panel.querySelector(".reading-rail");
      if (rail) size.observe(rail);
      panel.prepend(band);
      resize();
    }
  };
}

function setupReturningMasthead() {
  const header = root.querySelector(".jg-head");
  const nav = header.querySelector(".global"), brand = header.querySelector(".brand");
  const progress = root.querySelector(".reading-progress");
  const view = root.readingViewport;
  const revealTravel = 54, hideTravel = 30;
  let compact = 0, dock = 0, pivot = 0, state = "top", frame = 0;
  function position() {return Math.max(0,Math.min(view.max(),view.top()))}
  function setState(next,y) {
    state = next;
    pivot = y;
    root.dataset.mast = next;
    root.style.setProperty("--jg-mast-inset",(next==="returning" ? compact : dock)+"px");
    root.dispatchEvent(new Event("jg-masthead-change"));
  }
  function measure() {
    const height = header.offsetHeight;
    dock = progress.hidden ? 0 : progress.offsetHeight;
    compact = Math.min(height,dock+Math.max(50,nav.offsetHeight+10));
    const center = height-(compact+dock)/2;
    header.style.setProperty("--jg-mast-height",height+"px");
    header.style.setProperty("--jg-mast-compact",compact+"px");
    header.style.setProperty("--jg-mast-align",(center-nav.offsetTop-nav.offsetHeight/2)+"px");
    header.style.setProperty("--jg-brand-align",(center-brand.offsetTop-brand.offsetHeight/2)+"px");
    header.style.setProperty("--jg-mast-type-scale",String(Math.min(1,(compact-dock)*.62/Math.max(1,brand.offsetHeight))));
    setState(state,position());
  }
  function update() {
    frame = 0;
    const y = position();
    if (y<=2) {
      if (state!=="top") setState("top",y);
      return;
    }
    if (state==="away") {
      pivot = Math.max(pivot,y);
      if (pivot-y >= revealTravel) setState("returning",y);
    } else {
      pivot = Math.min(pivot,y);
      if (y-pivot >= (state==="top" ? revealTravel : hideTravel)) setState("away",y);
    }
  }
  function schedule() {if (!frame) frame=requestAnimationFrame(update)}
  root.mastheadInset = () => progress.hidden ? (state==="returning" ? compact : 0) :
    Math.max(dock,header.getBoundingClientRect().bottom-view.offset());
  root.resetMasthead = () => {
    header.setAttribute("data-positioning","");
    state=position()<=2 ? "top" : "away";
    measure();
    // Commit the new page's position before scroll-driven transitions resume.
    header.getBoundingClientRect();
    header.removeAttribute("data-positioning");
  };
  // Resolve an anchor's final clearance before a smooth or instant jump begins.
  root.prepareMasthead = destination => {
    const y=position(), travel=destination-y;
    if (destination<=2) return;
    if (travel<=-revealTravel) setState("returning",y);
    else if (travel>=revealTravel) setState("away",y);
  };
  header.addEventListener("focusin",event=>{
    if (state==="away" && !progress.contains(event.target) && event.target.matches(":focus-visible")) setState("returning",position());
  });
  window.addEventListener("scroll",schedule,{passive:true});
  root.addEventListener("scroll",schedule,{passive:true});
  root.addEventListener("jg-viewport-change",measure);
  const size = new ResizeObserver(measure);
  for (const node of [header,nav,brand,progress]) size.observe(node);
  measure();
}

function setupReadingPosition(panel) {
  const progress = root.querySelector(".reading-progress");
  const cursor = progress.querySelector(".ink-drop");
  const ink = cursor.querySelector("path");
  const seek = progress.querySelector(".progress-seek");
  const track = progress.querySelector(".progress-track");
  const rule=track.querySelector("#jg-chapter-rule"), readExtent=track.querySelector(".read-extent");
  const motion = matchMedia("(prefers-reduced-motion: no-preference)");
  let pageSpans = 1;
  let drawnShare = 0, tailShare = 0, targetShare = 0, cursorFrame = 0, lastFrame = 0;
  let trackWidth=0;
  function measureLines(chapters,tops,start,end,bodyEnd,height) {
    trackWidth=track.clientWidth;
    const stops=[0], lead=80+progress.offsetHeight;
    // In the final viewport the reading edge moves towards the bottom of the
    // article, so even closely spaced closing sections have a place on the line.
    const tailStart=Math.max(start,end-height*.65), tailGuide=tailStart+lead;
    for (let i=0;i<chapters.length;i++) {
      if (chapters[i].dataset.chapterTier!=="main") continue;
      const pos=tops[i], range=end-start;
      let share;
      if (range<=0) share=(pos-start-lead)/Math.max(1,bodyEnd-start-lead);
      else if (pos<=tailGuide) share=(pos-start-lead)/range;
      else share=(tailStart-start+(end-tailStart)*(pos-tailGuide)/Math.max(1,bodyEnd-tailGuide))/range;
      const x=share*trackWidth;
      if (x>stops.at(-1) && x<trackWidth) stops.push(x);
    }
    stops.push(trackWidth);
    const gap=stops.map((x,i)=>i===0 || i===stops.length-1 ? 0 :
      Math.min(3,(x-stops[i-1])/4,(stops[i+1]-x)/4));
    // Both stroke weights use this path. Clipping the heavier copy preserves
    // chapter breaks while extending the read portion continuously under the drop.
    rule.setAttribute("d",stops.slice(1).map((end,i)=>
      `M${stops[i]+gap[i]} 11.5 H${end-gap[i+1]}`).join(" "));
  }
  function drawCursor(share,pull=0) {
    drawnShare = share;
    cursor.style.left = (100*share)+"%";
    // Pull the trailing contour inward at its tip while the leading shoulder stays round.
    const left = Math.min(23*Math.max(0,pull),share*trackWidth);
    const right = Math.min(23*Math.max(0,-pull),(1-share)*trackWidth);
    const l = -6.2-left, r = 6.2+right;
    const h = 4.65-.55*Math.abs(pull), cx = 1.35*pull;
    const lx = l+left*.6, rx = r-right*.6;
    const ly = .62*h*(1-left/23), ry = .62*h*(1-right/23);
    ink.setAttribute("d",`M${l} 0 C${lx} ${-ly} ${cx-3.45} ${-h} ${cx} ${-h} S${rx} ${-ry} ${r} 0 C${rx} ${ry} ${cx+3.45} ${h} ${cx} ${h} S${lx} ${ly} ${l} 0Z`);
  }
  function followScroll(now) {
    const dt = Math.max(0,now-lastFrame);
    lastFrame = now;
    // Both follow the true position; the longer release at the tail gives the drop its pull.
    // Cap the distance after a large jump so the marker stays close to the read line.
    const maxHeadLag = Math.min(.028,14/Math.max(1,trackWidth));
    const headLag = (targetShare-drawnShare)*Math.exp(-dt/58);
    const head = targetShare-Math.max(-maxHeadLag,Math.min(maxHeadLag,headLag));
    const maxTailLag = maxHeadLag+.33/pageSpans;
    const tailLag = (targetShare-tailShare)*Math.exp(-dt/125);
    tailShare = targetShare-Math.max(-maxTailLag,Math.min(maxTailLag,tailLag));
    const pull = Math.tanh((head-tailShare)*pageSpans*7);
    if (Math.abs(targetShare-head)*trackWidth < .08 && Math.abs(pull) < .006) {
      tailShare = targetShare;
      drawCursor(targetShare);
      cursorFrame = 0;
      return;
    }
    drawCursor(head,pull);
    cursorFrame = requestAnimationFrame(followScroll);
  }
  function setCursor(share,snap) {
    targetShare = share;
    readExtent.setAttribute("width",String(share*trackWidth));
    if (snap || !motion.matches) {
      cancelAnimationFrame(cursorFrame);
      cursorFrame = 0;
      tailShare = share;
      drawCursor(share);
    } else if (!cursorFrame && share !== drawnShare) {
      lastFrame = performance.now();
      cursorFrame = requestAnimationFrame(followScroll);
    }
  }
  function positionContentsMarker(nav) {
    const link = nav.querySelector('[aria-current="location"]');
    const disclosure = nav.closest("details");
    if (!link || link.hidden || (disclosure && !disclosure.open) || !nav.offsetWidth) {
      nav.removeAttribute("data-has-marker");
      return;
    }
    const text = link.querySelector(".toc-link-text");
    nav.style.setProperty("--toc-position",(link.offsetTop + text.offsetTop + 4)+"px");
    nav.setAttribute("data-has-marker","");
  }
  function keepContentsLinkInView(nav,animate) {
    const list = nav.closest("aside") || nav;
    if (list.scrollHeight <= list.clientHeight || nav.closest("details:not([open])")) return;
    const link = nav.querySelector('[aria-current="location"]');
    if (!link || link.hidden) return;
    const item = link.getBoundingClientRect(), box = list.getBoundingClientRect();
    const title = list.querySelector(".toc-title");
    const top = title && getComputedStyle(title).position === "sticky" ? title.getBoundingClientRect().bottom : box.top;
    const delta = item.top < top+5 ? item.top-top-5 : Math.max(0,item.bottom-box.bottom+5);
    if (Math.abs(delta)>1) list.scrollBy({top:delta,behavior:animate && motion.matches ? "smooth" : "instant"});
  }
  function enableContentsHover(nav) {
    let hovered = null;
    function show(link) {
      if (!link) {nav.removeAttribute("data-hover-chapter");return}
      nav.style.setProperty("--toc-hover-top",(link.offsetTop+1)+"px");
      nav.style.setProperty("--toc-hover-height",Math.max(0,link.offsetHeight-2)+"px");
      // Set the first position while invisible. Only travel between adjacent choices once visible.
      if (!nav.hasAttribute("data-hover-chapter")) getComputedStyle(nav,"::after").transform;
      nav.setAttribute("data-hover-chapter","");
    }
    function sync() {show(hovered || nav.querySelector("[data-jump]:focus-visible"))}
    nav.addEventListener("pointerover",event=>{
      if (event.pointerType==="touch") return;
      const link=event.target.closest("[data-jump]");
      if (link===hovered) return;
      hovered=link;
      sync();
    });
    nav.addEventListener("pointerleave",()=>{hovered=null;sync()});
    nav.addEventListener("focusin",sync);
    nav.addEventListener("focusout",()=>queueMicrotask(sync));
    if (typeof ResizeObserver==="function") new ResizeObserver(sync).observe(nav);
  }
  function contentsPanel(reader,mobile) {
    const className = mobile ? "mobile-toc" : "toc";
    let shell = reader.querySelector(":scope > ."+className);
    if (!shell) {
      shell = document.createElement(mobile ? "details" : "aside");
      shell.className = className;
      reader.insertBefore(shell,reader.querySelector(":scope > .prose") || reader.firstElementChild);
    }
    let label = shell.querySelector(mobile ? "summary" : ".toc-title");
    if (!label) {
      label = document.createElement(mobile ? "summary" : "div");
      if (!mobile) label.className = "toc-title";
      shell.prepend(label);
    }
    label.textContent = "目录";
    let nav = shell.querySelector("nav");
    if (!nav) {nav = document.createElement("nav");shell.append(nav)}
    nav.setAttribute("aria-label","章节目录");
    enableContentsHover(nav);
    if (mobile) {
      // Open the list at the current section without moving the underlying article.
      shell.addEventListener("toggle",() => {
        positionContentsMarker(nav);
        if (!shell.open) return;
        if (!nav.querySelector('[aria-current="location"]')) nav.scrollTop=0;
        else keepContentsLinkInView(nav,false);
      });
    }
    return nav;
  }
  const body = panel.querySelector(".prose");
  const chapters = [...body.querySelectorAll("h1,h2,h3,h4,h5,h6")].filter(heading=>heading.textContent.trim());
  const numbered = panel.hasAttribute("data-math") && chapters.some(h => /^\d+\.\d+\s/.test(h.textContent));
  const outlines = new Map();
  // Use the manuscript's own numbering. Keep links as direct children of nav so
  // the progress marker and hover highlight still share their offset parent.
  function groupChapters(nav, items) {
    nav.classList.add("numbered-outline");
    const groups = new Map();
    let head = null;
    for (const item of items) {
      if (item.dataset.tocTier === "main") {
        head = item;
        groups.set(head, []);
      } else if (head) {
        item.id = (nav.closest("details") ? "compact-" : "aside-") + item.dataset.jump;
        groups.get(head).push(item);
      }
    }
    const toggles = new Map();
    for (const [chapter, parts] of groups) {
      if (!parts.length) continue;
      const button = document.createElement("button");
      button.type = "button";
      button.className = "toc-expand";
      button.setAttribute("aria-controls", parts.map(a=>a.id).join(" "));
      function expand(open) {
        button.setAttribute("aria-expanded",String(open));
        button.setAttribute("aria-label",(open ? "收起" : "展开") + chapter.textContent + "的小节");
        for (const part of parts) part.hidden = !open;
      }
      button.addEventListener("click",()=>{
        expand(parts[0].hidden);
        nav.removeAttribute("data-hover-chapter");
        positionContentsMarker(nav);
      });
      chapter.classList.add("toc-group");
      chapter.after(button);
      expand(false);
      toggles.set(chapter.dataset.jump,expand);
    }
    let previous;
    outlines.set(nav,id=>{
      if (id === previous) return;
      toggles.get(previous)?.(false);
      toggles.get(id)?.(true);
      previous = id;
    });
  }
  const level = Math.min(...chapters.map(heading=>Number(heading.tagName.slice(1))));
  for (const [index,heading] of chapters.entries()) {
    const depth=Number(heading.tagName.slice(1))-level;
    heading.dataset.chapter="";
    heading.dataset.chapterTier=depth===0 ? "main" : depth===1 ? "sub" : "minor";
    heading.toggleAttribute("data-chapter-first",index===0);
    heading.tabIndex=-1;
  }
  const marker = document.createElement("span");
  marker.className = "chapter-dock-origin"; marker.setAttribute("aria-hidden","true");
  const rail = document.createElement("div");
  rail.className = "reading-rail";
  panel.prepend(marker,rail);
  let reader = body.closest(".reader");
  let links = [], summary = null, label = null, name = null;
  if (chapters.length > 1) {
    if (!reader || reader === body) {
      reader = document.createElement("div");
      reader.className = "reader";
      body.classList.remove("reader","long");
      body.replaceWith(reader);
      reader.append(body);
    }
    reader.classList.add("long");
    for (const mobile of [true,false]) {
      const nav = contentsPanel(reader,mobile);
      let ordinal = 0;
      const items = chapters.map(heading => {
        const link = document.createElement("a");
        link.href = "#"+encodeURIComponent(heading.id);
        link.dataset.jump = heading.id;
        link.dataset.tocTier = heading.dataset.chapterTier;
        if (!numbered && link.dataset.tocTier === "main") link.dataset.ordinal = String(++ordinal).padStart(2,"0");
        const title = document.createElement("span");
        title.className = "toc-link-text"; title.textContent = heading.textContent.trim();
        link.append(title);
        link.style.setProperty("--chapter-indent",Math.min(3,Number(heading.tagName.slice(1))-level));
        return link;
      });
      nav.replaceChildren(...items);
      if (numbered) groupChapters(nav,items);
      links.push(...items);
    }
    summary = reader.querySelector(".mobile-toc summary");
    const disclosure = summary.parentElement;
    rail.append(disclosure);
    label = document.createElement("span"); label.className = "chapter-nav-label"; label.textContent = "目录";
    name = document.createElement("span"); name.className = "chapter-nav-current";
    summary.replaceChildren(label,name);
    disclosure.addEventListener("keydown",event => {
      if (event.key !== "Escape" || !disclosure.open) return;
      event.preventDefault(); disclosure.open = false; summary.focus({preventScroll:true});
    });
    disclosure.addEventListener("focusout",event => {
      if (event.relatedTarget && !disclosure.contains(event.relatedTarget)) disclosure.open = false;
    });
  } else if (reader) {
    reader.classList.remove("long");
    for (const shell of reader.querySelectorAll(":scope > .mobile-toc,:scope > .toc")) shell.remove();
  }
  const navs = [...new Set(links.map(link => link.parentElement))];
  progress.hidden=false;
  let needsMeasure = true;
  let startY = 0, endY = 0, dockY = Infinity;
  let chapterTops = [];
  let selected = null;
  let pinned = null;
  let active = null, activeMain = null;
  let queued = false, initialPosition = true;
  let nameMotion;
  function updateReading() {
    queued = false;
    const viewport = root.readingViewport;
    const layoutChanged = needsMeasure;
    if (needsMeasure) {
      needsMeasure=false;
      const height=viewport.height();
      startY=pageTop(root);
      const bodyEnd=pageTop(body)+body.offsetHeight;
      endY=Math.min(viewport.max(),bodyEnd-height);
      pageSpans=Math.max(1,(endY-startY)/height);
      seek.disabled=endY<=startY;
      chapterTops=chapters.map(pageTop);
      measureLines(chapters,chapterTops,startY,endY,bodyEnd,height);
      dockY=pageTop(marker)-(parseFloat(getComputedStyle(rail).getPropertyValue("--jg-rail-gap")) || 0);
      summary?.parentElement.style.setProperty("--chapter-menu-max",Math.floor(height*.5)+"px");
      // Late-loading images can move a chapter after a reader has jumped to it.
      if (pinned && body.contains(pinned)) {
        const y=Math.max(0,Math.min(viewport.max(),pageTop(pinned)-passageInset(pinned)));
        if (Math.abs(y-viewport.top())>1) viewport.scrollTo(y);
      }
    }
    const scrollY=viewport.top();
    const share=endY<=startY || scrollY>=endY ? 1 : Math.max(0,(scrollY-startY)/(endY-startY));
    setCursor(share,initialPosition);
    initialPosition=false;
    seek.value=(100*share).toFixed(1);
    const percent=Math.round(share*100)+"%";
    if (seek.getAttribute("aria-valuetext")!==percent) seek.setAttribute("aria-valuetext",percent);
    rail.toggleAttribute("data-docked",scrollY+root.mastheadInset()>=dockY);
    if (!chapters.length) return;
    const docked = scrollY + root.mastheadInset() >= dockY;
    const disclosure = summary?.parentElement;
    if (disclosure && docked !== disclosure.hasAttribute("data-docked")) {
      disclosure.toggleAttribute("data-docked",docked);
    }
    let current = null;
    if (selected && chapters.includes(selected)) {
      current = selected;
    } else if (chapters.length === 1 && endY <= startY) {
      current = chapters[0];
    } else if (endY > startY && scrollY >= endY) {
      current = chapters[chapters.length-1];
    } else {
      const threshold = scrollY + 80 + (root.mastheadInset?.() || 0);
      for (let index = 0; index < chapters.length; index++) {
        if (chapterTops[index] > threshold) break;
        current = chapters[index];
      }
    }
    const prefix = docked && current && !numbered ? "当前章节" : "目录";
    if (label && label.textContent !== prefix) label.textContent = prefix;
    if (active === current) {
      if (layoutChanged) navs.forEach(positionContentsMarker);
      return;
    }
    const previous = active;
    active?.removeAttribute("data-reading-current"); active = current;
    current?.setAttribute("data-reading-current","");
    let mainIndex = chapters.indexOf(current);
    while (mainIndex >= 0 && chapters[mainIndex].dataset.chapterTier !== "main") mainIndex--;
    const main = chapters[mainIndex] || null;
    if (main !== activeMain) {
      activeMain?.removeAttribute("data-main-current");
      main?.setAttribute("data-main-current","");
      activeMain = main;
    }
    if (!summary) return;
    for (const a of links) {
      if (a.dataset.jump === current?.id) a.setAttribute("aria-current","location");
      else a.removeAttribute("aria-current");
    }
    for (const nav of navs) {
      outlines.get(nav)?.(main?.id);
      positionContentsMarker(nav);
      keepContentsLinkInView(nav,!!previous);
    }
    if (current && !numbered) label.dataset.sectionNumber = String(chapters.indexOf(current)+1).padStart(2,"0");
    else delete label.dataset.sectionNumber;
    name.textContent = current?.textContent.trim() || "";
    nameMotion?.cancel();
    if (docked && current && previous && motion.matches && name.animate) {
      const shift = chapters.indexOf(current)>chapters.indexOf(previous) ? 7 : -7;
      nameMotion = name.animate([{opacity:.3,transform:"translateY("+shift+"px)"},{opacity:1,transform:"none"}],
        {id:"jg-toc-current",duration:300,easing:"cubic-bezier(.19,.77,.26,1)"});
    }
  }
  function schedule() {
    if (!queued) {queued = true; requestAnimationFrame(updateReading)}
  }
  function remeasure() {
    needsMeasure = true;
    schedule();
  }
  root.readingPosition = {
    get selection() {return selected},
    select(heading) {selected = heading;pinned = null;schedule()},
    pin(target) {pinned = target}
  };
  function releaseSelection() {selected = null;pinned = null;schedule()}
  function seekTo(percent) {
    if (seek.disabled) return;
    releaseSelection();
    const share = Math.max(0,Math.min(100,percent))/100;
    root.readingViewport.scrollTo(startY+(endY-startY)*share);
    setCursor(share,true);
  }
  seek.addEventListener("input",() => seekTo(seek.valueAsNumber));
  seek.addEventListener("keydown",event => {
    const increments = {ArrowLeft:-1,ArrowDown:-1,ArrowRight:1,ArrowUp:1,PageDown:-10,PageUp:10};
    if (!(event.key in increments) && event.key!=="Home" && event.key!=="End") return;
    event.preventDefault();
    const percent = event.key==="Home" ? 0 : event.key==="End" ? 100 : seek.valueAsNumber+increments[event.key];
    seekTo(percent);
  });
  document.addEventListener("pointerdown",event => {
    const disclosure = summary?.parentElement;
    if (disclosure?.open && !disclosure.contains(event.target)) disclosure.open = false;
    if (event.target === document.documentElement || event.target === root) releaseSelection();
  });
  motion.addEventListener("change",() => {
    if (!motion.matches) {nameMotion?.cancel();setCursor(targetShare,true)}
  });
  for (const type of ["wheel","touchmove"]) window.addEventListener(type,releaseSelection,{passive:true});
  window.addEventListener("keydown",e => {
    if (["PageDown","PageUp","Home","End","ArrowDown","ArrowUp"," ","Tab"].includes(e.key)) releaseSelection();
  });
  window.addEventListener("scroll",schedule,{passive:true});
  root.addEventListener("scroll",schedule,{passive:true});
  root.addEventListener("jg-viewport-change",remeasure);
  root.addEventListener("jg-masthead-change",()=>pinned ? remeasure() : schedule());
  window.addEventListener("resize",remeasure);
  const sizes = new ResizeObserver(remeasure);
  for (const el of [root,progress,...root.querySelectorAll(".read-header,.reader,.prose,.mobile-toc")]) sizes.observe(el);
  remeasure();
}


function setupCodeCopy() {
  const copyTimers = new WeakMap();
  async function copy(button) {
    const code=button.closest(".code-frame").querySelector("pre");
    let copied=false;
    try {await navigator.clipboard.writeText(code.textContent);copied=true}
    catch {
      const range=document.createRange(), selection=window.getSelection();
      range.selectNodeContents(code);
      selection.removeAllRanges();selection.addRange(range);
      try {copied=document.execCommand("copy")} catch {}
      if (copied) selection.removeAllRanges();
    }
    button.textContent=copied?"已复制":"手动复制";
    button.setAttribute("aria-label",copied?"代码已复制":"代码已选中，请使用系统复制操作");
    clearTimeout(copyTimers.get(button));
    copyTimers.set(button,setTimeout(()=>{
      button.textContent="复制代码";button.removeAttribute("aria-label");
      copyTimers.delete(button);
    },1900));
  }
  root.addEventListener("click",event=>{
    const button=event.target.closest("[data-copy-code]");
    if (button) copy(button);
  });
}

function setupArticleLinks(panel) {
  const reducedMotion=matchMedia("(prefers-reduced-motion: reduce)");
  const navigationViewport=viewport;
  let timer;
  let chapterScroll = null;
  function cancelChapterScroll() {
    if (!chapterScroll) return;
    cancelAnimationFrame(chapterScroll.frame);
    chapterScroll.listeners.abort();
    chapterScroll = null;
  }
  function markChapter(heading) {
    root.readingPosition.pin(heading);
    heading.classList.add("highlighted");
    timer = setTimeout(()=>heading.classList.remove("highlighted"),1120);
  }
  function goToChapter(heading,direct=false) {
    if (!heading) return;
    cancelChapterScroll();
    // Release the former layout pin before measuring or moving toward its successor.
    root.readingPosition.select(heading);
    clearTimeout(timer);
    const oldMark = root.querySelector(".highlighted");
    if (oldMark) {
      oldMark.classList.remove("highlighted");
      if (oldMark === heading) void heading.offsetWidth;
    }
    const view = navigationViewport;
    const destination = () => Math.max(0,Math.min(view.max(),pageTop(heading)-passageInset(heading)));
    root.prepareMasthead(destination());
    const distance = Math.abs(destination()-view.top());
    const duration = Math.min(700,180+150*Math.log2(1+distance/Math.max(200,view.height()*.7)));
    const arrive = () => {
      cancelChapterScroll();
      heading.focus({preventScroll:true});
      markChapter(heading);
      if (!direct) history.replaceState(history.state,"","#"+encodeURIComponent(heading.id));
    };
    if (direct || reducedMotion.matches || distance<=1) {
      view.scrollTo(destination());
      arrive();
      return;
    }
    const task = {frame:0,listeners:new AbortController()};
    chapterScroll = task;
    const options = {signal:task.listeners.signal,capture:true,passive:true};
    const interrupt = () => {
      cancelChapterScroll();
      root.readingPosition.select(null);
    };
    for (const type of ["wheel","touchstart","pointerdown"]) {
      window.addEventListener(type,interrupt,options);
    }
    window.addEventListener("keydown",event => {
      if (["PageDown","PageUp","Home","End","ArrowDown","ArrowUp","ArrowLeft","ArrowRight"," ","Escape","Tab"].includes(event.key)) interrupt();
    },options);
    reducedMotion.addEventListener("change",()=> {
      if (reducedMotion.matches) {
        view.scrollTo(destination());
        arrive();
      }
    },options);
    const startTime = performance.now();
    let previousEase = 0;
    function advance(now) {
      if (chapterScroll !== task) return;
      const t = Math.min(1,Math.max(0,(now-startTime)/duration));
      const eased = t*t*(3-2*t);
      // Recalculate the remaining distance if a font, image or viewport has resized mid-flight.
      const y = view.top(), target = destination();
      view.scrollTo(t===1 ? target : y+(target-y)*(eased-previousEase)/(1-previousEase));
      if (t===1) {arrive();return}
      previousEase = eased;
      task.frame = requestAnimationFrame(advance);
    }
    task.frame = requestAnimationFrame(advance);
  }
  root.addEventListener("click",event=>{
    if (event.defaultPrevented || event.button!==0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const link=event.target.closest(".mobile-toc a[href],.toc a[href],.prose a[href],.symbol-results a[href]");
    if (!link || link.hasAttribute("download") || (link.target && link.target!=="_self")) return;
    const url=new URL(link.href);
    if (url.origin!==location.origin || url.pathname!==location.pathname || url.search!==location.search) return;
    const heading=localAnchor(url.hash);
    if (!heading?.hasAttribute("data-chapter")) {
      if (heading && panel.contains(heading)) {
        cancelChapterScroll();
        root.readingPosition.select(null);
      }
      return;
    }
    event.preventDefault();
    link.closest("dialog")?.close();
    const details=link.closest("details");
    if (details) details.open=false;
    goToChapter(heading);
  });

  const sourceTip = root.querySelector("#jg-source-tip");
  const sourceReturn = root.querySelector("[data-source-return]");
  let previewRef = null, activeSource = null, tipTimer = 0, ringTimer = 0;
  function describeTip(ref,visible) {
    const ids = (ref.getAttribute("aria-describedby") || "").split(/\s+/).filter(id => id && id!==sourceTip.id);
    if (visible) ids.push(sourceTip.id);
    if (ids.length) ref.setAttribute("aria-describedby",ids.join(" "));
    else ref.removeAttribute("aria-describedby");
  }
  function hideTip() {
    clearTimeout(tipTimer);
    if (previewRef) describeTip(previewRef,false);
    previewRef = null;
    sourceTip.hidden = true;
  }
  function positionTip() {
    const box = previewRef.getBoundingClientRect(), w = sourceTip.offsetWidth, h = sourceTip.offsetHeight;
    const view = navigationViewport, top = view.offset();
    const left = Math.max(8,Math.min(box.left,document.documentElement.clientWidth-w-8));
    const y = box.bottom+8+h <= top+view.height()-8 ? box.bottom+8 : Math.max(top+4,box.top-h-8);
    sourceTip.style.left = left+"px"; sourceTip.style.top = y+"px";
  }
  function revealTip(ref,frame,pre) {
    if (document.querySelector("dialog[open]")) return;
    hideTip();
    previewRef = ref;
    const excerpt = pre.textContent.trim();
    const lines = excerpt.split("\n");
    const preview = lines.slice(0,2).join("\n").slice(0,160);
    sourceTip.querySelector("span").textContent = frame.querySelector("figcaption .source")?.textContent.trim().replace(/\s*↗$/u,"") ||
      frame.getAttribute("aria-label") || "代码片段";
    sourceTip.querySelector("code").textContent = preview + (preview.length < excerpt.length ? "…" : "");
    describeTip(ref,true);
    sourceTip.hidden = false;
    positionTip();
  }
  function delayHideTip() {
    clearTimeout(tipTimer);
    tipTimer = setTimeout(() => {
      if (!sourceTip.matches(":hover") && !previewRef?.matches(":hover,:focus")) hideTip();
    },120);
  }
  function clearSource() {
    clearTimeout(ringTimer);
    activeSource?.frame.classList.remove("source-located");
    activeSource = null;
    sourceReturn.hidden = true;
    sourceTip.after(sourceReturn);
  }
  function locateSource(ref,frame) {
    root.readingPosition.select(null);
    hideTip(); cancelChapterScroll(); clearSource();
    const view = navigationViewport;
    activeSource = {ref,frame,scroll:view.top()};
    if (frame.matches("pre")) frame.after(sourceReturn);
    else frame.append(sourceReturn);
    sourceReturn.hidden = false;
    if (!frame.hasAttribute("tabindex")) frame.tabIndex = -1;
    frame.focus({preventScroll:true});
    const frameTop = view.top()+frame.getBoundingClientRect().top-view.offset();
    root.prepareMasthead(frameTop-Math.max(30,passageInset(frame)));
    const targetY = frameTop-Math.max(30,passageInset(frame));
    view.scrollTo(Math.max(0,Math.min(view.max(),targetY)));
    root.readingPosition.pin(frame);
    void frame.offsetWidth;
    frame.classList.add("source-located");
    ringTimer = setTimeout(() => frame.classList.remove("source-located"),1600);
  }
  {
    const story=panel;
    const targets = new Map(Array.from(story.querySelectorAll(".prose [id]"),node => [node.id,node]));
    for (const ref of story.querySelectorAll(".prose a[href]")) {
      if (ref.hasAttribute("download") || (ref.target && ref.target !== "_self")) continue;
      let url;
      try { url = new URL(ref.getAttribute("href"),document.baseURI); } catch { continue; }
      if (!url.hash || url.origin !== location.origin || url.pathname !== location.pathname || url.search !== location.search) continue;
      let id;
      try { id = decodeURIComponent(url.hash.slice(1)); } catch { continue; }
      const target = targets.get(id);
      if (!target) continue;
      const frame = target.closest(".code-frame") || target.closest("pre");
      const pre = frame?.matches("pre") ? frame : frame?.querySelector("pre");
      if (!pre || !frame.closest(".prose") || frame.contains(ref)) continue;
      ref.classList.add("code-ref");
      ref.addEventListener("pointerenter",event => { if (event.pointerType !== "touch") revealTip(ref,frame,pre); });
      ref.addEventListener("pointerleave",delayHideTip);
      ref.addEventListener("focus",() => revealTip(ref,frame,pre));
      ref.addEventListener("blur",delayHideTip);
      ref.addEventListener("click",event => {
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault(); locateSource(ref,frame);
      });
    }
  }
  sourceTip.addEventListener("pointerenter",() => clearTimeout(tipTimer));
  sourceTip.addEventListener("pointerleave",delayHideTip);
  window.addEventListener("scroll",() => {
    if (!previewRef) return;
    const box = previewRef.getBoundingClientRect(), top = navigationViewport.offset();
    if (document.activeElement===previewRef && box.bottom>top && box.top<top+navigationViewport.height()) positionTip();
    else hideTip();
  },{passive:true,capture:true});
  window.addEventListener("resize",hideTip);
  document.addEventListener("keydown",event => { if (event.key==="Escape") hideTip(); });
  sourceReturn.addEventListener("click",() => {
    if (!activeSource) return;
    const {ref,scroll} = activeSource, view = navigationViewport;
    root.readingPosition.pin(null);
    clearSource();
    root.prepareMasthead(scroll);
    view.scrollTo(scroll);
    ref.focus({preventScroll:true});
    const box = ref.getBoundingClientRect(), origin = view.offset(), bottom = origin+view.height();
    const dock = ref.closest("[data-screen]")?.querySelector(".mobile-toc[data-docked]");
    const top = origin+root.mastheadInset()+(dock?.offsetHeight || 0);
    if (box.top < top) view.scrollTo(view.top()+box.top-top);
    else if (box.bottom > bottom) view.scrollTo(view.top()+box.bottom-bottom);
    hideTip();
  });
  function alignHash() {
    const target=localAnchor(location.hash);
    if (!target || !panel.contains(target)) return;
    if (target.hasAttribute("data-chapter")) goToChapter(target,true);
    else if (target.matches(".code-frame,pre,.equation,.bibliography li,.bib-ref")) {
      root.readingPosition.select(null);
      root.prepareMasthead(pageTop(target)-passageInset(target));
      navigationViewport.scrollTo(Math.max(0,pageTop(target)-passageInset(target)));
      root.readingPosition.pin(target);
    }
  }
  window.addEventListener("hashchange",alignHash);
  if (performance.getEntriesByType("navigation")[0]?.type!=="back_forward") requestAnimationFrame(alignHash);
}

function localAnchor(hash) {
  try {return hash ? document.getElementById(decodeURIComponent(hash.slice(1))) : null}
  catch {return null}
}

// Keep bookmarks made by the single-document prototype valid after the move to real URLs.
function resolveHomeBookmark() {
  if (!location.hash || localAnchor(location.hash)) return;
  let id;
  try {id=decodeURIComponent(location.hash.slice(1))} catch {return}
  const base=new URL(root.dataset.base,location.origin);
  if (id==="jg-categories" || id.startsWith("jg-categories?")) {
    const destination=new URL("categories/",base);
    destination.search=location.hash.slice(1+"jg-categories".length);
    location.replace(destination.href);
    return;
  }
  const index=document.getElementById("jg-fragment-routes");
  if (!index) return;
  const routes=JSON.parse(index.textContent);
  if (Object.hasOwn(routes,id)) {
    location.replace(new URL(routes[id],base));
    return;
  }
  const prefix=Object.keys(routes)
    .filter(key=>!routes[key].includes("#") && id.startsWith(key+"-"))
    .sort((a,b)=>b.length-a.length)[0];
  if (prefix) {
    const destination=new URL(routes[prefix],base);
    destination.hash=encodeURIComponent(id);
    location.replace(destination.href);
  }
}

function setupTheme() {
  const appearance=root.querySelector(".appearance");
  const system=matchMedia("(prefers-color-scheme: dark)");
  let choice;
  try {choice=localStorage.getItem("jagger-appearance")} catch {}
  function render() {
    const dark=choice==="dark" || (choice!=="light" && system.matches);
    document.documentElement.style.colorScheme=root.style.colorScheme=dark ? "dark" : "light";
    appearance.setAttribute("aria-pressed",String(dark));
  }
  appearance.addEventListener("click",()=>{
    choice=appearance.getAttribute("aria-pressed")==="true" ? "light" : "dark";
    try {localStorage.setItem("jagger-appearance",choice)} catch {}
    render();
  });
  system.addEventListener("change",render);
  window.addEventListener("pageshow",()=>{
    try {choice=localStorage.getItem("jagger-appearance")} catch {}
    render();
  });
  window.addEventListener("storage",event=>{
    if (event.key==="jagger-appearance") {choice=event.newValue;render()}
  });
  render();
}
const panel=root.querySelector("[data-screen]");
if (panel?.dataset.screen==="home") {
  resolveHomeBookmark();
  window.addEventListener("hashchange",resolveHomeBookmark);
}
root.readingViewport=viewport;
setupTheme();
setupReturningMasthead();
if (panel) {
  if (panel.hasAttribute("data-date")) {
    setupReadingPosition(panel);
    setupArticleLinks(panel);
    setupCodeCopy();
    if (panel.hasAttribute("data-math") || panel.dataset.glossary) {
      import("./technical.js").then(({setupTechnicalArticle})=>setupTechnicalArticle(panel));
    }
  }
  setupScrollReveal(viewport).show(panel);
}
root.resetMasthead();
window.addEventListener("pageshow",()=>root.resetMasthead());
