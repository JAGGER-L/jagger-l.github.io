import "../styles/reader.css";

const root = document.getElementById("jagger-prototype");
const viewport = {
  top: () => window.scrollY,
  height: () => document.documentElement.clientHeight,
  max: () => Math.max(0,document.scrollingElement.scrollHeight-document.documentElement.clientHeight),
  offset: () => 0,
  scrollTo(y) {
    window.scrollTo({top:y,behavior:"instant"});
    // Chapter navigation and progress scrubbing are not reading gestures.
    this.suspendReveal?.();
  }
};
function pageTop(el) {return window.scrollY+el.getBoundingClientRect().top}
function passageInset(target) {return Math.max(20,parseFloat(getComputedStyle(target).scrollMarginTop) || 0)}

// Both measurements write CSS that can resize an observed ancestor. Defer the
// writes until the browser has delivered the current batch of size changes.
function observeLayout(elements, measure) {
  let frame = 0;
  const sizes = new ResizeObserver(()=>{
    if (!frame) frame = requestAnimationFrame(()=>{frame=0;measure()});
  });
  for (const element of elements) if (element) sizes.observe(element);
}

function setupScrollReveal(panel,view) {
  const column = panel.querySelector("article.prose") || panel;
  const rail = panel.querySelector(".reading-rail");
  const menu = rail?.querySelector(".mobile-toc");
  const visual = window.visualViewport;
  const motion = matchMedia("screen and (prefers-reduced-motion:no-preference) and (forced-colors:none)");
  const edge = document.createElement("div");
  edge.className = "scroll-reveal";
  edge.setAttribute("aria-hidden","true");
  root.append(edge);

  let previousY = 0, frame = 0, railHeight = 0, resumeAt = 0, release;
  function reset() {
    if (frame) cancelAnimationFrame(frame);
    frame = 0;
    previousY = Math.max(0,view.top());
    release?.cancel();
  }
  function suspend() {
    reset();
    // A new chapter label can wrap and move the scroll anchor after a jump.
    resumeAt = performance.now()+105;
  }
  function measure() {
    reset();
    // Anchor offsets are needed even when motion is disabled.
    const railStyle = rail && getComputedStyle(rail);
    const spansText = railStyle?.getPropertyValue("--spans-reading-column").trim()==="1";
    railHeight = spansText ? rail.getBoundingClientRect().height : 0;
    const box = column.getBoundingClientRect();
    if (rail) {
      if (railHeight > parseFloat(railStyle.minHeight)) column.style.setProperty("--chapter-bar-height",railHeight+"px");
      else column.style.removeProperty("--chapter-bar-height");
    }
    edge.style.left = box.left+"px";
    edge.style.width = box.width+"px";
  }
  function paint(time) {
    frame = 0;
    const y = Math.max(0,view.top()), dy = y-previousY;
    previousY = y;
    if (!dy) return;
    if (Math.abs(dy)>=view.height()*.8) {suspend();return}
    if (time<resumeAt || document.hidden || (railHeight && menu?.open) || (visual && Math.abs(visual.scale-1)>=.02)) {
      release?.cancel();
      return;
    }
    const first = visual?.offsetTop || 0;
    const bottom = first+(visual?.height || view.height());
    const top = Math.max(first,root.mastheadInset(),railHeight ? rail.getBoundingClientRect().bottom : 0);
    const entry = dy>0 ? bottom : top;
    const box = column.getBoundingClientRect();
    if (bottom-top<48 || entry<box.top || entry>box.bottom) {
      release?.cancel();
      return;
    }
    const from = dy>0 ? "bottom" : "top";
    if (edge.dataset.from!==from) edge.dataset.from = from;
    edge.style.transform = "translateY("+entry+"px)";
    // Anchor the one fade to the scroll frame, not a later animation start.
    // No scroll-end timer or additional paint loop is needed.
    if (!release) {
      release = edge.animate([{opacity:1},{opacity:0}],{
        duration:100,easing:"cubic-bezier(.33,.67,.67,1)"
      });
    }
    release.startTime = time;
  }
  function scroll() {
    if (!frame && motion.matches && edge.animate) frame = requestAnimationFrame(paint);
  }
  // The reveal only needs the column's horizontal bounds and the rail's height.
  observeLayout(rail ? [panel.querySelector(".read-header"),rail] : [column],measure);
  measure();
  window.addEventListener("scroll",scroll,{passive:true});
  window.addEventListener("resize",measure);
  visual?.addEventListener("resize",reset);
  root.addEventListener("toggle",suspend,true);
  root.querySelector(".appearance").addEventListener("click",suspend);
  motion.addEventListener("change",reset);
  document.addEventListener("visibilitychange",reset);
  window.addEventListener("hashchange",suspend);
  for (const event of ["pagehide","pageshow"]) window.addEventListener(event,reset);
  return suspend;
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
    if (next==="returning") root.style.setProperty("--jg-mast-inset",compact+"px");
    else root.style.removeProperty("--jg-mast-inset");
    root.dispatchEvent(new Event("jg-masthead-change"));
  }
  function measure() {
    // Read the full geometry before setting inherited properties. Interleaving
    // the writes with offset measurements forces repeated style calculations.
    const height = header.offsetHeight;
    const navHeight = nav.offsetHeight, brandHeight = brand.offsetHeight;
    const navTop = nav.offsetTop, brandTop = brand.offsetTop, y = position();
    dock = progress.hidden ? 0 : progress.offsetHeight;
    compact = Math.min(height,dock+Math.max(50,navHeight+10));
    const center = height-(compact+dock)/2;
    header.style.setProperty("--jg-mast-height",height+"px");
    header.style.setProperty("--jg-mast-compact",compact+"px");
    header.style.setProperty("--jg-mast-align",(center-navTop-navHeight/2)+"px");
    header.style.setProperty("--jg-brand-align",(center-brandTop-brandHeight/2)+"px");
    header.style.setProperty("--jg-mast-type-scale",String(Math.min(1,(compact-dock)*.62/Math.max(1,brandHeight))));
    setState(state,y);
  }
  function update() {
    frame = 0;
    const y = position();
    if (y<=2) {
      if (state!=="top") setState("top",y);
      return;
    }
    // Layout corrections at a pinned passage are not upward reading gestures.
    if (root.readingPosition?.pinned) {pivot = y;return}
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
    // An initial view at the top has no transition to suppress. Store its
    // dimensions now so an immediate jump never uses an unmeasured header.
    if (!compact && !location.hash && view.top()===0) return measure();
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
  observeLayout([header,nav,brand,progress],measure);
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
  function positionContentsMarker(nav, realign = false) {
    const link = nav.querySelector('[aria-current="location"]');
    const disclosure = nav.closest("details");
    if (!link || link.hidden || (disclosure && !disclosure.open) || !nav.offsetWidth) {
      nav.removeAttribute("data-has-marker");
      return;
    }
    const text = link.querySelector(".toc-link-text");
    nav.style.setProperty("--toc-position",(link.offsetTop + text.offsetTop + 4)+"px");
    nav.setAttribute("data-has-marker","");
    if (realign && !nav.contains(document.activeElement)) keepContentsLinkInView(nav,false,link);
  }
  function keepContentsLinkInView(nav,animate,link=nav.querySelector('[aria-current="location"]')) {
    if (!link || link.hidden || nav.closest("details:not([open])")) return;
    const list = nav.closest("aside") || nav;
    if (list.scrollHeight <= list.clientHeight) return;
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
    return () => {
      // An invisible translated highlight can still extend the scroll range
      // after a section collapses, moving the last link on pointer entry.
      hovered=null;
      show(null);
      nav.style.removeProperty("--toc-hover-top");
      nav.style.removeProperty("--toc-hover-height");
    };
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
    const resetHover = enableContentsHover(nav);
    if (!mobile) nav.addEventListener("focusin",event=>{
      if (event.target.matches(":focus-visible")) keepContentsLinkInView(nav,false,event.target);
    });
    if (mobile) {
      // Open the list at the current section without moving the underlying article.
      shell.addEventListener("toggle",() => {
        positionContentsMarker(nav);
        if (!shell.open) {
          resetHover();
          nav.style.removeProperty("--toc-position");
          return;
        }
        if (!nav.querySelector('[aria-current="location"]')) nav.scrollTop=0;
        else keepContentsLinkInView(nav,false);
      });
    }
    return nav;
  }
  const body = panel.querySelector(".prose");
  const chapterTitle = heading => heading.dataset.chapterTitle || heading.textContent.trim();
  const chapters = [...body.querySelectorAll("[data-chapter]")].filter(chapterTitle);
  const numbered = panel.hasAttribute("data-math") && chapters.some(h => /^\d+\.\d+\s/.test(chapterTitle(h)));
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
        let id = (nav.closest("details") ? "compact-" : "aside-") + item.dataset.jump;
        while (document.getElementById(id)) id += "-toc";
        item.id = id;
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
  const marker = document.createElement("span");
  marker.className = "chapter-dock-origin"; marker.setAttribute("aria-hidden","true");
  const rail = panel.querySelector(".reading-rail");
  rail.before(marker);
  let reader = body.closest(".reader");
  const navs = [];
  let summary = null, label = null, name = null;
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
        title.className = "toc-link-text"; title.textContent = chapterTitle(heading);
        link.append(title);
        link.style.setProperty("--chapter-indent",Math.min(3,Number(heading.tagName.slice(1))-level));
        return link;
      });
      nav.replaceChildren(...items);
      if (numbered) groupChapters(nav,items);
      navs.push({nav,items});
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
  progress.hidden=false;
  let needsMeasure = true, contentsChanged = false;
  let startY = 0, endY = 0, dockY = Infinity;
  let chapterTops = [];
  let selected = null;
  let pinned = null;
  let pinnedTop;
  let active = null, activeMain = null;
  let queued = false, initialPosition = true;
  let nameMotion;
  function updateReading() {
    queued = false;
    const viewport = root.readingViewport;
    const layoutChanged = needsMeasure;
    const realign = contentsChanged;
    contentsChanged = false;
    const masthead = root.mastheadInset();
    if (needsMeasure) {
      needsMeasure=false;
      const height=viewport.height();
      startY=pageTop(root);
      const bodyEnd=pageTop(body)+body.offsetHeight;
      endY=Math.min(viewport.max(),bodyEnd-height);
      pageSpans=Math.max(1,(endY-startY)/height);
      chapterTops=chapters.map(pageTop);
      dockY=pageTop(marker)-(parseFloat(getComputedStyle(rail).getPropertyValue("--jg-rail-gap")) || 0);
      measureLines(chapters,chapterTops,startY,endY,bodyEnd,height);
      seek.disabled=endY<=startY;
      summary?.parentElement.style.setProperty("--chapter-menu-max",Math.floor(height*.5)+"px");
      // Late-loading images can move a chapter after a reader has jumped to it.
      if (pinned && body.contains(pinned)) {
        const y=Math.max(0,Math.min(viewport.max(),pageTop(pinned)-(pinnedTop ?? passageInset(pinned))));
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
    const docked = scrollY + masthead >= dockY;
    rail.toggleAttribute("data-docked",docked);
    if (!chapters.length) return;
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
      const threshold = scrollY + 80 + masthead;
      for (let index = 0; index < chapters.length; index++) {
        if (chapterTops[index] > threshold) break;
        current = chapters[index];
      }
    }
    const prefix = docked && current && !numbered ? "当前章节" : "目录";
    if (label && label.textContent !== prefix) label.textContent = prefix;
    if (active === current) {
      if (layoutChanged) for (const {nav} of navs) positionContentsMarker(nav,realign);
      return;
    }
    const previous = active;
    active?.removeAttribute("data-reading-current"); active = current;
    current?.setAttribute("data-reading-current","");
    const index = chapters.indexOf(current);
    let mainIndex = index;
    while (mainIndex >= 0 && chapters[mainIndex].dataset.chapterTier !== "main") mainIndex--;
    const main = chapters[mainIndex] || null;
    if (main !== activeMain) {
      activeMain?.removeAttribute("data-main-current");
      main?.setAttribute("data-main-current","");
      activeMain = main;
    }
    if (!summary) return;
    const previousIndex = chapters.indexOf(previous);
    for (const {nav,items} of navs) {
      items[previousIndex]?.removeAttribute("aria-current");
      items[index]?.setAttribute("aria-current","location");
      outlines.get(nav)?.(main?.id);
      positionContentsMarker(nav);
      keepContentsLinkInView(nav,!!previous);
    }
    if (current && !numbered) label.dataset.sectionNumber = String(index+1).padStart(2,"0");
    else delete label.dataset.sectionNumber;
    name.textContent = current ? chapterTitle(current) : "";
    nameMotion?.cancel();
    if (docked && current && previous && motion.matches && name.animate) {
      const shift = index>previousIndex ? 7 : -7;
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
  // Late outline groups and breakpoint changes can move the active link.
  // Ordinary article reflow must leave a manually scrolled outline alone.
  function resizeContents() {
    contentsChanged = true;
    remeasure();
  }
  root.readingPosition = {
    get selection() {return selected},
    get pinned() {return pinned},
    select(heading) {selected = heading;pinned = null;schedule()},
    pin(target, top) {pinned = target;pinnedTop = top}
  };
  function releaseSelection() {
    selected = null;
    pinned = null;
    // Once the reader takes over, the browser's live position supersedes
    // the one we saved for the jump. Leave any unrelated history state intact.
    if (history.state?.jaggerScroll) {
      const {jaggerScroll,...state} = history.state;
      history.replaceState(state,"");
    }
    schedule();
  }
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
  root.addEventListener("jg-viewport-change",resizeContents);
  root.addEventListener("jg-masthead-change",()=>pinned ? remeasure() : schedule());
  window.addEventListener("resize",resizeContents);
  const sizes = new ResizeObserver(remeasure);
  for (const el of [progress,panel.querySelector(".read-header"),summary?.parentElement]) if (el) sizes.observe(el);
  if (panel.hasAttribute("data-math") && "oncontentvisibilityautostatechange" in body) {
    // WebKit can lay out deferred blocks in two passes in the same frame.
    // Observe their visibility instead of the changing height of their ancestors.
    body.addEventListener("contentvisibilityautostatechange",remeasure,true);
    body.addEventListener("load",remeasure,true);
    body.addEventListener("error",remeasure,true);
    document.fonts?.ready.then(remeasure);
    const watchFigures = () => {
      for (const figure of body.querySelectorAll(":scope > figure")) sizes.observe(figure);
    };
    watchFigures();
    root.addEventListener("jg-viewport-change",watchFigures);
  } else sizes.observe(body);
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
  for (const button of root.querySelectorAll("[data-copy-code]")) button.disabled=false;
}

function setupArticleLinks(panel) {
  const reducedMotion=matchMedia("(prefers-reduced-motion: reduce)");
  const navigationViewport=viewport;
  let timer;
  let chapterScroll = null;
  let followedAnchor = null;
  function readingPoint(link) {
    // Use the passage as a reference as well as the absolute offset. Lazy
    // diagrams and newly typeset blocks above it can change the page height.
    const anchor = link?.matches(".prose [id]") ? link : panel.querySelector("[data-reading-current]");
    return {y:navigationViewport.top(),id:anchor?.id,top:anchor?.getBoundingClientRect().top,
      aligned:!!anchor && anchor===root.readingPosition.selection};
  }
  function remember(point) {
    history.replaceState({...history.state,jaggerScroll:point},"");
  }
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
  function prepareLanding(heading, target, travel, signal) {
    // Include the approach and a little room for changes in estimated heights.
    const height = Math.abs(travel), approach = target-travel/2;
    const padding = height*.35;
    const top = Math.min(target,approach)-padding;
    const bottom = Math.max(target,approach)+height+padding;
    const above = [], start = [], rest = [];
    for (let el=heading.previousElementSibling; el && pageTop(el)+el.offsetHeight>top; el=el.previousElementSibling) {
      above.push(el);
    }
    for (let el=heading; el; el=el.nextElementSibling) {
      const y = pageTop(el);
      if (y>=bottom) break;
      (y<target+height/2 ? start : rest).push(el);
    }

    // The first view straddles the heading. Prepare its two halves before
    // the trailing content, after the masthead and progress reads each frame.
    // Above the mobile grid breakpoint a table must be laid out as a unit.
    // If two large blocks fill the view, give the approach the first frame.
    const approachFirst = !rest.length && !matchMedia("(max-width:720px)").matches;
    const pending = (approachFirst ? [above,start] : [start,above,rest]).filter(group=>group.length);
    function reveal(count) {
      if (signal.aborted || !pending.length) return;
      for (const group of pending.splice(0,count)) {
        for (const el of group) el.setAttribute("data-jump-ready","");
      }
    }
    window.addEventListener("scroll",()=>{
      if (pending.length) requestAnimationFrame(()=>reveal(1));
    },{signal,passive:true});
    signal.addEventListener("abort",()=>{
      for (const el of [...above,...start,...rest]) el.removeAttribute("data-jump-ready");
    });
    // On a busy frame the midpoint can arrive before both halves are ready.
    // Leave trailing blocks to the queued scroll frame to avoid forcing
    // their layout when we read the heading's position.
    return () => {
      if (pending[0]!==rest) reveal(pending.length);
    };
  }
  function goToChapter(heading,origin,startTime) {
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
    const start = view.top(), targetY = destination(), height = view.height();
    const distance = Math.abs(targetY-start);
    const maxDuration = 700;
    const duration = Math.min(maxDuration,180+150*Math.log2(1+distance/Math.max(200,height*.7)));
    const arrive = () => {
      cancelChapterScroll();
      heading.focus({preventScroll:true});
      markChapter(heading);
      // Commit only completed jumps. At this point the browser would otherwise
      // remember the end of the animation as the previous entry's scroll offset.
      if (origin && localAnchor(location.hash) !== heading) {
        remember(origin);
        history.pushState({jaggerScroll:readingPoint(heading)},"","#"+encodeURIComponent(heading.id));
      }
    };
    if (!origin || reducedMotion.matches || distance<=1) {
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
    // At the duration cap, traversing every screen of a typeset article can
    // outrun the browser's offscreen layout. Animate half a screen at each end.
    const travel = Math.sign(targetY-start)*height;
    const revealLanding = duration===maxDuration && panel.hasAttribute("data-math")
      ? prepareLanding(heading,targetY,travel,task.listeners.signal) : null;
    let previousEase = 0;
    function advance() {
      if (chapterScroll !== task) return;
      // Count menu dismissal and layout against the same animation budget.
      // A frame timestamp may already be stale on a slow, math-heavy page.
      const t = Math.min(1,Math.max(0,(performance.now()-startTime)/duration));
      const eased = t*t*(3-2*t);
      if (revealLanding) {
        if (eased>=.5) revealLanding();
        view.scrollTo(eased<.5 ? start+travel*eased : destination()-travel*(1-eased));
      } else {
        // Recalculate the remaining distance if a font, image or viewport has resized mid-flight.
        const y = view.top(), target = destination();
        view.scrollTo(t===1 ? target : y+(target-y)*(eased-previousEase)/(1-previousEase));
      }
      if (t===1) {arrive();return}
      previousEase = eased;
      task.frame = requestAnimationFrame(advance);
    }
    task.frame = requestAnimationFrame(advance);
  }
  root.addEventListener("click",event=>{
    if (event.defaultPrevented || event.button!==0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const link=event.target.closest(".mobile-toc a[href],.toc a[href],.prose a[href],.symbol-results a[href],.skip-content");
    if (!link || link.hasAttribute("download") || (link.target && link.target!=="_self")) return;
    const url=new URL(link.href);
    if (url.origin!==location.origin || url.pathname!==location.pathname || url.search!==location.search) return;
    const heading=localAnchor(url.hash);
    if (!heading?.hasAttribute("data-chapter")) {
      cancelChapterScroll();
      root.readingPosition.select(null);
      followedAnchor = heading;
      if (heading && heading === localAnchor(location.hash)) {
        followedAnchor = null;
        if (panel.contains(heading)) { event.preventDefault(); alignHash(); }
      } else if (heading) remember(readingPoint(link));
      return;
    }
    event.preventDefault();
    link.closest("dialog")?.close();
    const details=link.closest("details");
    if (details) details.open=false;
    goToChapter(heading,readingPoint(link),event.timeStamp);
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
  // Articles without code can skip scanning every link and copy control.
  if (panel.querySelector("pre")) {
    setupCodeCopy();
    for (const ref of panel.querySelectorAll(".prose a[href]")) {
      if (ref.hasAttribute("download") || (ref.target && ref.target !== "_self")) continue;
      let url;
      try { url = new URL(ref.getAttribute("href"),document.baseURI); } catch { continue; }
      if (!url.hash || url.origin !== location.origin || url.pathname !== location.pathname || url.search !== location.search) continue;
      const target = localAnchor(url.hash);
      if (!target || !panel.contains(target)) continue;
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
  }
  function alignHash() {
    const target=localAnchor(location.hash);
    if (!target || !panel.contains(target)) return;
    if (target.hasAttribute("data-chapter")) goToChapter(target);
    else if (target.matches(".code-frame,pre,.equation,.bibliography li,.bib-ref")) {
      root.readingPosition.select(null);
      root.prepareMasthead(pageTop(target)-passageInset(target));
      navigationViewport.scrollTo(Math.max(0,pageTop(target)-passageInset(target)));
      root.readingPosition.pin(target);
    }
  }
  // Native links also fire popstate. Only real link activations should pin an
  // anchor. History traversal must release old pins before the next remeasure.
  let restoreFrame = 0;
  function restorePoint(point) {
    const anchor = point?.id && document.getElementById(point.id);
    if (Number.isFinite(point?.y)) {
      navigationViewport.scrollTo(anchor ? pageTop(anchor)-point.top : point.y);
      if (anchor && point.top>=0 && point.top<navigationViewport.height()) anchor.focus({preventScroll:true});
    }
    root.resetMasthead();
    if (anchor && point.aligned && anchor === localAnchor(location.hash)) {
      root.readingPosition.select(anchor);
      root.readingPosition.pin(anchor);
    } else if (anchor) {
      root.readingPosition.pin(anchor,point.top);
    }
  }
  window.addEventListener("popstate",event=>{
    cancelAnimationFrame(restoreFrame);
    restoreFrame = 0;
    cancelChapterScroll();
    root.readingPosition.select(null);
    clearTimeout(timer);
    root.querySelector(".highlighted")?.classList.remove("highlighted");
    if (activeSource) clearSource();
    // Back can arrive before a previous native link's queued hashchange.
    if (followedAnchor && followedAnchor === localAnchor(location.hash)) return;
    followedAnchor = null;
    const point = event.state?.jaggerScroll;
    restoreFrame = requestAnimationFrame(()=>{
      restoreFrame = 0;
      // Some browsers focus the old URL fragment after popstate, even if
      // the reader had scrolled many chapters away before following a link.
      restorePoint(point);
    });
  });
  window.addEventListener("hashchange",()=>{
    if (followedAnchor && followedAnchor === localAnchor(location.hash)) alignHash();
    followedAnchor = null;
  });
  // When the browser rebuilds a long article instead of restoring it from
  // bfcache, offscreen blocks start at their estimated heights again.
  if (panel.hasAttribute("data-math")) {
    window.addEventListener("pagehide",()=>remember(readingPoint(root.readingPosition.pinned)));
  }
  const navigation = performance.getEntriesByType("navigation")[0]?.type;
  if ((navigation==="back_forward" || navigation==="reload") && history.state?.jaggerScroll) {
    restoreFrame = requestAnimationFrame(()=>{
      restoreFrame = 0;
      restorePoint(history.state?.jaggerScroll);
    });
  } else if (navigation!=="back_forward") {
    restoreFrame = requestAnimationFrame(()=>{
      restoreFrame = 0;
      alignHash();
      if (location.hash) root.resetMasthead();
    });
  }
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
    // The default light/dark preference is already handled by :root.
    document.documentElement.style.colorScheme=choice==="dark" || choice==="light" ? choice : "";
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
  appearance.disabled=false;
}
const panel=root.querySelector("[data-screen]");
if (root.dataset.page==="home") {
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
    if (panel.hasAttribute("data-math") || panel.dataset.glossary) {
      import("./technical.js").then(({setupTechnicalArticle})=>setupTechnicalArticle(panel))
        .catch(error=>console.warn("图解和符号查询未能加载，仍可阅读正文和附录。",error));
    }
  }
  viewport.suspendReveal = setupScrollReveal(panel,viewport);
}
root.resetMasthead();
window.addEventListener("pageshow",event=>{if (event.persisted) root.resetMasthead()});
