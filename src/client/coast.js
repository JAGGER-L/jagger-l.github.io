// Home-only enhancements. All story links remain ordinary static links.
const scene = document.querySelector(".seascape");
const theme = document.querySelector(".appearance");
// Preload the second painting on intent, so both are ready for the crossfade.
for (const event of ["pointerenter","focus"]) {
  theme.addEventListener(event,() => { scene.dataset.blend = "" },{once:true});
}

const views = document.querySelector(".view-switch");
const library = document.querySelector('[data-list="index"]');
if (views && library) {
  const buttons = views.querySelectorAll("[data-view]");
  const select = value => {
    const mode = value === "list" ? "list" : "grid";
    library.dataset.layout = mode;
    for (const button of buttons) button.setAttribute("aria-pressed",String(button.dataset.view === mode));
  };
  let previous;
  try { previous = localStorage.getItem("jagger-layout") } catch {}
  select(previous);
  for (const button of buttons) button.addEventListener("click",() => {
    select(button.dataset.view);
    try { localStorage.setItem("jagger-layout",button.dataset.view) } catch {}
  });
  views.hidden = false;
}

// Place individual glints on the painted water, using the same crop as background-size: cover.
function setupReflections(canvas) {
  const ctx = canvas.getContext("2d");
  if (!ctx || !window.IntersectionObserver || !window.ResizeObserver) return;
  const motion = matchMedia("(prefers-reduced-motion:no-preference) and (forced-colors:none)");
  const narrow = matchMedia("(max-width:680px)");
  const points = Array.from({length:92},() => ({
    x:Math.random() + Math.random() - 1, y:Math.random(), phase:Math.random()*Math.PI*2,
    speed:1.9 + Math.random()*2.6, size:.45 + Math.random()*.9
  }));
  let frame, last = 0, visible = false;
  let x, y, width, height, w, h;
  function fit() {
    w = canvas.clientWidth;
    h = canvas.clientHeight;
    const ratio = narrow.matches ? 1 : 3;
    width = Math.max(w,h*ratio);
    height = width/ratio;
    x = (w-width)*.5;
    y = (h-height)*(narrow.matches ? .74 : .4);
    const scale = Math.min(devicePixelRatio,2);
    canvas.width = Math.round(w*scale);
    canvas.height = Math.round(h*scale);
    ctx.setTransform(scale,0,0,scale,0,0);
    ctx.fillStyle = "#fff";
  }
  function draw(now) {
    frame = requestAnimationFrame(draw);
    if (now-last < 40) return;
    last = now;
    const night = theme.getAttribute("aria-pressed") === "true";
    const center = narrow.matches ? (night ? .20 : .145) : (night ? .244 : .18);
    const time = now/1000;
    ctx.clearRect(0,0,w,h);
    for (const p of points) {
      const angle = time*p.speed + p.phase;
      const light = Math.max(0,Math.sin(angle)) ** 5;
      if (light < .04) continue;
      const left = x + width*(center + p.x*(.07 + p.y*.075)) + Math.cos(angle)*2;
      const top = y + height*(narrow.matches ? .771+p.y*.127 : .714+p.y*.21) + Math.sin(angle*.72)*1.7;
      const size = (1.3+p.y*3)*p.size*light;
      ctx.globalAlpha = light*(night ? .65 : .9);
      ctx.beginPath();
      ctx.ellipse(left,top,size,.55+p.y*.5,0,0,Math.PI*2);
      ctx.fill();
    }
  }
  function update() {
    cancelAnimationFrame(frame);
    if (visible && motion.matches && !document.hidden) frame = requestAnimationFrame(draw);
    else ctx.clearRect(0,0,w,h);
  }
  fit();
  new ResizeObserver(fit).observe(canvas);
  new IntersectionObserver(([entry]) => {visible=entry.isIntersecting;update()}).observe(canvas);
  document.addEventListener("visibilitychange",update);
  motion.addEventListener("change",update);
  narrow.addEventListener("change",fit);
}

// Two filtered noise beds crest at different rates. Start only on a user gesture.
function setupSurf(button) {
  if (!window.AudioContext) return;
  let audio;
  function stop() {
    if (!audio) return;
    const {context,volume} = audio;
    volume.gain.setTargetAtTime(0,context.currentTime,.06);
    setTimeout(() => context.close(),350);
    audio = null;
    button.setAttribute("aria-pressed","false");
  }
  function start() {
    const context = new AudioContext();
    const volume = context.createGain();
    volume.gain.value = 0;
    volume.connect(context.destination);
    audio = {context,volume};
    for (const [hz,rate,level,pan] of [[510,.107,.3,-.45],[1250,.142,.12,.45]]) {
      const samples = context.createBuffer(1,context.sampleRate*5,context.sampleRate);
      const data = samples.getChannelData(0);
      for (let i=0;i<data.length;i++) data[i] = Math.random()*2-1;
      const wave = context.createBufferSource();
      wave.buffer = samples;
      wave.loop = true;
      const filter = context.createBiquadFilter();
      filter.type = "lowpass";
      filter.frequency.value = hz;
      filter.Q.value = -4;
      const gain = context.createGain();
      gain.gain.value = level;
      const panner = context.createStereoPanner();
      panner.pan.value = pan;
      wave.connect(filter).connect(gain).connect(panner).connect(volume);
      const swell = context.createOscillator();
      swell.frequency.value = rate;
      const depth = context.createGain();
      depth.gain.value = level*.74;
      swell.connect(depth).connect(gain.gain);
      wave.start();
      swell.start();
    }
    volume.gain.setTargetAtTime(.85,context.currentTime,.4);
    button.setAttribute("aria-pressed","true");
    context.resume().catch(() => {if (audio?.context === context) stop()});
  }
  button.addEventListener("click",() => {
    if (audio) return stop();
    try { start() } catch { stop(); button.hidden=true }
  });
  window.addEventListener("pagehide",stop);
  document.addEventListener("visibilitychange",() => {if (document.hidden) stop()});
  button.hidden = false;
}

setupSurf(document.querySelector(".surf"));
setupReflections(document.querySelector(".sea-light"));
