import {root, $, escape, tone, pct, empty, watch, stockLink, params, request, failed, pressed} from "./opportunities_shared.js";

const labels = JSON.parse(root.dataset.labels);
const titles = {
  swing:"先从起涨低点涨到峰值，再从该峰值回落。每只股票只取符合条件且回撤最大的一段。",
  shrink:"冲高回撤后仍达到回撤门槛，峰值后至少 3 日，近 3 日均量不超过此前 5 日均量的 70%。",
  stable:"冲高回撤后，最近 3 日收盘均高于回撤低点，最新收盘不低于 5 日均线且尚未收复峰值。",
  breakout:"最新收盘超过前 20 日最高收盘，且当日成交量达到前 5 日均量的 1.5 倍。此项独立于冲高回撤门槛。"
};
let mode = Object.hasOwn(labels, params.get("mode")) ? params.get("mode") : "swing";
let page = Math.max(1, Number.parseInt(params.get("page"),10) || 1);
let timer, searchTimer, requestId = 0, loadedAt = 0;
let board = params.get("board") || "";
if (board) $("scope").add(new Option("仅看 " + board, board, true, true));
for (const id of ["rise","drop"]) {
  if (params.has(id)) $(id).value = params.get(id);
  if (!$(id).validity.valid) $(id).value = $(id).defaultValue;
}
$("stockSearch").value = (params.get("q") || "").slice(0,64);
$("still").checked = params.get("still") === "true";
$("onlyWatch").checked = params.get("watching") === "true";

function suggestedSort() {
  return mode === "shrink" || mode === "breakout" ? "volume" : "drop";
}
function selectMode(sort) {
  const breakout = mode === "breakout";
  pressed($("modes"),"mode",mode);
  $("modeInfo").textContent = titles[mode];
  $("studyLink").href = "/review/signals?mode=" + mode;
  $("rules").hidden = breakout;
  $("screenTitle").textContent = "近一个月" + labels[mode];
  const options = breakout ? {volume:"放量倍数优先", gain:"突破幅度优先"} :
    {drop:"最大回撤优先",rise:"前期涨幅优先",from_peak:"距峰值最远优先",rebound:"低点反弹优先",volume:"缩量幅度优先"};
  $("swingSort").replaceChildren(...Object.entries(options).map(([k,v]) => new Option(v,k)));
  if (Object.hasOwn(options,sort)) $("swingSort").value = sort;
  else $("swingSort").value = suggestedSort();
}
function load(resetPage = true, initial = null) {
  if (mode !== "breakout" && !$("rules").reportValidity()) return;
  clearTimeout(timer);
  clearTimeout(searchTimer);
  if (resetPage) page = 1;
  const id = ++requestId;
  const query = new URLSearchParams({mode});
  const sort = $("swingSort").value;
  if (sort !== suggestedSort()) query.set("sort", sort);
  if (page > 1) query.set("page", page);
  for (const key of ["rise","drop"]) {
    if ($(key).value !== $(key).defaultValue) query.set(key,$(key).value);
  }
  if (mode !== "breakout" && $("still").checked) query.set("still","true");
  if ($("onlyWatch").checked) query.set("watching","true");
  if (board) query.set("board",board);
  if ($("stockSearch").value.trim()) query.set("q",$("stockSearch").value.trim());
  history.replaceState(null, "", "?" + query);
  $("boardLink").href = board ? "/research?board=" + encodeURIComponent(board) : "/research";
  $("boardLink").textContent = board ? "返回板块龙头 →" : "查看强势方向 →";
  $("opResults").setAttribute("aria-busy", "true");
  if (!$("opResults").hasChildNodes()) $("opResults").innerHTML = empty("正在读取本地日线…");
  let retries = 0;
  async function poll() {
    try {
      const data = initial ?? await request("/opportunities/screen?" + query);
      if (id !== requestId) return;
      if (!data.rows) {
        $("coverage").textContent = "";
        $("opResults").innerHTML = `<div class="r-empty">已准备 ${data.done} / ${data.total} 个交易日
          <progress value="${data.done}" max="${data.total}"></progress>首次补齐日线可能需要几分钟，期间可先查看市场研究。之后只补缺失日期。</div>`;
        timer = setTimeout(poll, data.done && data.done < data.total ? 2600 : Math.min(120 + retries++ * 160, 1000));
        return;
      }
      loadedAt = Date.now();
      const pages = Math.max(1, Math.ceil(data.total / data.page_size));
      if (page > pages) {page = pages; load(false); return;}
      render(data, pages);
      $("opResults").removeAttribute("aria-busy");
    } catch(error) {
      if (id !== requestId) return;
      $("coverage").textContent = "";
      $("asof").textContent = "沪深 A 股 · 收盘日线";
      for (const btn of $("modes").querySelectorAll("b")) btn.textContent = "—";
      $("opResults").removeAttribute("aria-busy");
      failed($("opResults"), error.message, () => load(false));
    }
  }
  poll();
}

function spark(r, dates) {
  const lo = Math.min(...r.prices), hi = Math.max(...r.prices);
  const y = p => (39 - 34*(p-lo)/(hi-lo || 1)).toFixed(1);
  const pts = r.prices.map((p,i) => [5+7.4*i, y(p)]);
  const mark = (i,cls) => `<circle cx="${pts[i][0]}" cy="${pts[i][1]}" r="3.5" class="${cls}" fill="currentColor"/>`;
  const shape = mode === "breakout" ?
    `<path d="M5 ${y(r.prior_high)} H153" stroke="currentColor" stroke-dasharray="3 3" class="up"/>${mark(pts.length-1,"up")}` :
    `<polyline points="${pts.slice(r.low,r.peak+1).join(" ")}" class="up" stroke="currentColor" fill="none" stroke-width="2"/>
    <polyline points="${pts.slice(r.peak,r.trough+1).join(" ")}" class="down" stroke="currentColor" fill="none" stroke-width="2"/>
    ${mark(r.peak,"up")}${mark(r.trough,"down")}`;
  return `<svg class="r-spark" viewBox="0 0 158 44" role="img" aria-label="最近 20 个交易日收盘走势">
    <polyline points="${pts.join(" ")}" stroke="#8190a6" fill="none" stroke-width="1.6"/>${shape}
    ${pts.map(([x,py],i) => `<circle cx="${x}" cy="${py}" r="4" fill="transparent"><title>${escape(dates[i])} · ${r.prices[i].toFixed(2)}</title></circle>`).join("")}</svg>`;
}
function render(data, pages) {
  const dates = data.dates.map(s => s.slice(5));
  const breakout = mode === "breakout";
  $("asof").textContent = "沪深 A 股 · " + data.dates[0] + " 至 " + data.dates.at(-1);
  $("coverage").textContent = `全市场有效样本 ${data.coverage} 只 · ${data.board ? data.board.name + " · " : ""}当前匹配 ${data.total} 只`;
  for (const btn of $("modes").querySelectorAll("[data-mode]")) {
    btn.querySelector("b").textContent = data.counts[btn.dataset.mode];
  }
  if (data.board) {
    if (data.board.day !== data.dates.at(-1)) $("asof").textContent += " · 板块成员 " + data.board.day;
    $("scope").selectedOptions[0].text = data.board.name;
    if (data.scope_size && !$("stockSearch").value.trim() && !$("onlyWatch").checked) {
      const share = (100 * data.total / data.scope_size).toFixed(1);
      const market = (100 * data.market_total / data.coverage).toFixed(1);
      $("coverage").textContent = `${data.board.name} · 匹配 ${data.total} / ${data.scope_size} 只（${share}%）· 全市场占比 ${market}%`;
    }
  }
  if (!data.total) {
    const alternatives = Object.keys(labels).filter(key => data.counts[key] > 0);
    $("opResults").innerHTML = alternatives.length ? `<div class="r-empty">当前形态没有匹配的股票，可保留条件切换形态。
      <div class="r-actions">${alternatives.map(key => `<button class="btn" data-choice="${key}">${labels[key]} · ${data.counts[key]} 只</button>`).join("")}</div>
      </div>` : empty("没有匹配的股票，可清空搜索、扩大范围或调整门槛。");
    return;
  }
  const headers = breakout ? ["末日收盘","前 20 日最高收盘","突破幅度","放量倍数"] :
    ["前期涨幅","随后回撤","距峰值","低点反弹",mode === "stable" ? "企稳观察" : "近 3 日均量"];
  const metric = (i,main,sub,cls = "") =>
    `<td data-label="${headers[i]}"><span class="${cls}">${main}</span><small>${sub}</small></td>`;
  const table = data.rows.map(r => {
    const price = r.prices.at(-1);
    const metrics = breakout ?
      metric(0,price.toFixed(2),dates.at(-1)) +
      metric(1,r.prior_high.toFixed(2),"前 20 日") +
      metric(2,pct(100*(price/r.prior_high-1)),"高于前高","up") +
      metric(3,r.breakout_ratio.toFixed(2) + " 倍","对比前 5 日") :
      metric(0,pct(r.rise),`${dates[r.low]} → ${dates[r.peak]}`,"up") +
      metric(1,pct(-r.drop),`${dates[r.peak]} → ${dates[r.trough]}`,"down") +
      metric(2,pct(r.from_peak),"收盘 " + price.toFixed(2),tone(r.from_peak)) +
      metric(3,pct(r.rebound),`距低点 ${r.days_since_low} 日`,tone(r.rebound)) +
      (mode === "stable" ? metric(4,"5 日线 " + r.ma5.toFixed(2),"近 3 日高于低点") :
        metric(4,r.volume_ratio.toFixed(2) + " 倍","对比此前 5 日"));
    return `<tr><td>${stockLink(r)}<small>${escape(r.symbol)}<span class="r-industry">${escape(r.industry)}</span></small></td>
      <td>${spark(r, data.dates)}</td>${metrics}<td>${watch(r.symbol)}</td></tr>`;
  }).join("");
  $("opResults").innerHTML = `<div class="r-scroll"><table><thead><tr><th>股票</th><th>20 日走势</th>
    ${headers.map(h=>`<th>${h}</th>`).join("")}<th>跟踪</th></tr></thead><tbody>${table}</tbody></table></div>
    ${pages > 1 ? `<div class="r-actions"><button class="btn" data-page="-1" ${page===1?"disabled":""}>上一页</button>
    <span>${page} / ${pages}</span><button class="btn" data-page="1" ${page===pages?"disabled":""}>下一页</button></div>` : ""}`;
}

$("modes").onclick = e => {
  const button = e.target.closest("button");
  if (!button || mode === button.dataset.mode) return;
  if (!$("rules").reportValidity()) return;
  mode = button.dataset.mode;
  selectMode();
  load();
};
$("opResults").onclick = e => {
  if ($("opResults").hasAttribute("aria-busy")) return;
  const choice = e.target.closest("[data-choice]")?.dataset.choice;
  if (choice) return $("modes").querySelector(`[data-mode="${choice}"]`).click();
  const step = e.target.closest("[data-page]")?.dataset.page;
  if (!step) return;
  page += Number(step);
  load(false);
  $("opResults").scrollIntoView({block:"start"});
};
$("scope").onchange = () => {board = $("scope").value; load();};
$("rules").onsubmit = e => {e.preventDefault(); load();};
$("resetRules").onclick = () => {
  $("rules").reset();
  $("scope").value = board = $("stockSearch").value = "";
  $("onlyWatch").checked = false;
  selectMode();
  load();
};
for (const id of ["swingSort","still","onlyWatch"]) $(id).onchange = () => load();
$("stockSearch").oninput = () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => load(), 100);
};
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && Date.now() - loadedAt >= 600000) load(false);
});
selectMode(params.get("sort"));
load(false, JSON.parse($("firstScreen")?.textContent ?? "null"));
request("/research/directions?compact=true").then(({rows}) => {
  const collator = new Intl.Collator("zh-CN");
  for (const [kind,name] of [["industry","行业"],["concept","概念"]]) {
    const group = document.createElement("optgroup");
    group.label = name;
    const sorted = rows.filter(b => b.kind === kind).sort((a,b)=>collator.compare(a.name,b.name));
    for (const b of sorted) group.append(new Option(b.name,b.code));
    $("scope").append(group);
  }
  if ($("scope").options[1]?.defaultSelected && rows.some(b => b.code === $("scope").options[1]?.value)) $("scope").remove(1);
  $("scope").value = board;
}).catch(() => {
  const unavailable = new Option("板块清单暂不可用");
  unavailable.disabled = true;
  $("scope").add(unavailable);
  $("scope").title = "板块清单暂不可用，仍可按股票名称、代码和行业搜索。";
});
