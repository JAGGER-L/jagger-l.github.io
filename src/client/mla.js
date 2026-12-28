// The three experiments vary one choice at a time. The article keeps the
// corresponding numerical examples and tables even when JS is disabled.
const heads = 128, headWidth = 128, content = 512, rotary = 64, query = 1536;
const totalWidth = content + rotary;
function projections(c, r) {
  return 7168*(query+c+r) + heads*(query*(headWidth+r)+c*(headWidth+headWidth)+7168*headWidth);
}
const base = projections(content,rotary);
const numbers = new Intl.NumberFormat("zh-CN",{maximumFractionDigits:3});
const signed = n => (n>0 ? "+" : "") + numbers.format(n);

function example(panel, section, title, body) {
  let table = panel.querySelector("#mla-"+section)?.nextElementSibling;
  let lastTable;
  while (table && !table.matches("h2,h3")) {
    if (table.matches(".md-table")) lastTable = table;
    table = table.nextElementSibling;
  }
  if (!lastTable) return null;
  const figure = document.createElement("figure");
  figure.className = "mla-example";
  let label = "experiment-"+section;
  while (document.getElementById(label)) label += "-lab";
  figure.setAttribute("aria-labelledby",label);
  figure.innerHTML = '<figcaption id="'+label+'">'+title+'</figcaption>' + body;
  lastTable.after(figure);
  return figure;
}

function prefill(panel) {
  const chart = example(panel,"8-5","将同一段 4096 个 token 切成不同长度",`
    <label class="lab-range">每块长度 <input aria-label="每块 token 数" type="range" min="4" max="12" value="7" />
      <span data-length></span></label>
    <div class="lab-key"><span>公共投影</span><span>逐对计算</span><span>历史重建</span></div>
    <div class="bar-line"><span>展开</span><div class="bar-track"><i></i><i></i><i></i></div><b></b></div>
    <div class="bar-line"><span>吸收</span><div class="bar-track"><i></i><i></i></div><b></b></div>
    <output></output>`);
  if (!chart) return;
  const input = chart.querySelector("input");
  const n = 4096, pairs = n*(n+1)/2;
  const projection = base*n, expanded = pairs*heads*(2*headWidth+rotary);
  const absorbed = pairs*heads*(2*content+rotary);
  function update() {
    const m = 2**input.valueAsNumber, blocks = n/m;
    const visits = n*(blocks-1)/2;
    const extra = 2*heads*content*headWidth*visits;
    chart.querySelector("[data-length]").textContent = m;
    input.setAttribute("aria-valuetext",m+" 个 token，共 "+blocks+" 块");
    const max = projection + Math.max(expanded+extra,absorbed);
    const data = [[projection,expanded,extra],[projection,absorbed]];
    chart.querySelectorAll(".bar-line").forEach((row,index)=>{
      row.querySelectorAll("i").forEach((bar,i)=>{bar.style.width = data[index][i]/max*100+"%"});
      row.querySelector("b").textContent = numbers.format(data[index].reduce((a,b)=>a+b)/1e9);
    });
    chart.querySelector("output").textContent = "共 "+blocks+" 块，展开路径重建旧位置 "+numbers.format(visits)+
      " 次。两条横条的单位均为 GMAC，历史重建占 "+numbers.format(extra/1e9)+" GMAC。";
  }
  input.addEventListener("input",update);
  update();
}

function readers(panel) {
  const chart = example(panel,"9-3","单个缓存坐标增加 1 后，各头的变化",`
    <div class="lab-pick" role="group" aria-label="改变一个缓存坐标">
      <button type="button">x₁</button><button type="button">x₂</button>
      <button type="button">x₃</button><button type="button">x₄</button>
    </div>
    <table aria-label="各头 Key 和 Value 的增量">
      <thead><tr><th>头</th><th>GQA-2</th><th>潜在读取</th></tr></thead>
      <tbody></tbody>
    </table>
    <output></output>`);
  if (!chart) return;
  const buttons = [...chart.querySelectorAll("button")];
  function update(index) {
    const x = buttons.map((button,i)=>{
      button.setAttribute("aria-pressed",String(index===i));
      return Number(index === i);
    });
    const [a,b,c,d] = x;
    const grouped = [[a,b],[a,b],[c,d],[c,d]];
    const latent = [[a,b],[a+c,b+d],[c,d],[b-d,a-c]];
    const value = n => '<span data-delta="'+n+'">'+signed(n)+'</span>';
    const pair = ([k,v])=>'<td>('+value(k)+', '+value(v)+')</td>';
    chart.querySelector("tbody").innerHTML = grouped.map((row,i)=>
      '<tr><th scope="row">'+(i+1)+'</th>'+pair(row)+pair(latent[i])+'</tr>').join("");
    chart.querySelector("output").textContent = "只改变 "+buttons[index].textContent+"，其他坐标保持不变。括号内依次为 Key 和 Value 的增量。";
  }
  buttons.forEach((button,index)=>button.addEventListener("click",()=>update(index)));
  update(0);
}

function dimensions(panel) {
  const lengths = [512,1280,4096];
  const chart = example(panel,"10-9","保持 576 个缓存元素，改变旋转宽度",`
    <label class="lab-range">旋转宽度 <input aria-label="旋转坐标数" type="range" min="0" max="256" step="2" value="96" />
      <span data-length></span></label>
    <div class="lab-facts"></div>
    <div class="lab-deltas">`+lengths.map(n=>
      '<div class="bar-line"><span>n = '+n+'</span><div class="bar-track"><i></i></div><b></b></div>').join("")+`
    </div>
    <output></output>`);
  if (!chart) return;
  const input = chart.querySelector("input");
  function update() {
    const r = input.valueAsNumber, c = totalWidth-r;
    const added = projections(c,r)-base;
    const delta = lengths.map(n=>added+heads*n*(c-content));
    const extent = Math.max(1,...delta.map(Math.abs));
    chart.querySelector("[data-length]").textContent = r;
    chart.querySelector(".lab-facts").textContent = "内容 "+c+" 维 · 旋转 "+(r/2)+" 个平面 · 线性参数变化 "+signed(added);
    chart.querySelectorAll(".bar-line").forEach((row,i)=>{
      const bar = row.querySelector("i");
      const width = Math.abs(delta[i])/extent*50;
      bar.style.width = width+"%";
      bar.style.marginLeft = (delta[i]<0 ? 50-width : 50)+"%";
      bar.classList.toggle("more",delta[i]>0);
      row.querySelector("b").textContent = signed(delta[i]);
    });
    chart.querySelector("output").textContent = "相对原配置（512，64）的单步 MAC 变化。向左表示减少，向右表示增加。";
  }
  input.addEventListener("input",update);
  update();
}

export function setupExamples(panel) {
  const parts = [
    ["1","Ⅰ　历史信息的表示与压缩"],
    ["4","Ⅱ　潜在空间中的注意力计算"],
    ["7","Ⅲ　MLA 的完整结构与计算代价"],
    ["9","Ⅳ　注意力机制的比较与表达能力"],
  ];
  for (const nav of panel.querySelectorAll(".numbered-outline")) {
    for (const [chapter,title] of parts) {
      const label = document.createElement("span");
      label.className = "outline-part";
      label.textContent = title;
      nav.querySelector('[data-jump="mla-'+chapter+'"]')?.before(label);
    }
  }
  prefill(panel);
  readers(panel);
  dimensions(panel);
  panel.dispatchEvent(new Event("jg-viewport-change", {bubbles:true}));
}
