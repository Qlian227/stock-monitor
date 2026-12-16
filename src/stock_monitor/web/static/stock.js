import { renderChart } from "./stock_chart.js";
const $=id=>document.getElementById(id), symbol=document.querySelector(".stock-page").dataset.symbol;
const base="/stock/"+symbol+"/", panels=new Map(), panel=$("stock-panel");
let current="technical", info;
const num=(v,d=2)=>Number.isFinite(v)?v.toFixed(d):"—";
const pct=v=>Number.isFinite(v)?(v>0?"+":"")+v.toFixed(2)+"%":"—";
const money=v=>Number.isFinite(v)?Math.abs(v)>=1e8?num(v/1e8)+" 亿":num(v/1e4,1)+" 万":"—";
const color=v=>v>0?"up":v<0?"down":"";
function el(tag,text,cls) {
  const node=document.createElement(tag);
  if(text!=null) node.textContent=text;
  if(cls) node.className=cls;
  return node;
}
function table(headers,rows) {
  const wrap=el("div",null,"table-wrap"), t=el("table");
  const trail=t.createTHead().insertRow();
  for(const v of headers) trail.append(el("th",v));
  const body=t.createTBody();
  for(const cells of rows) {
    const row=body.insertRow();
    for(const v of cells) {
      const td=row.insertCell();
      if(v instanceof Node) td.append(v); else td.textContent=v??"—";
    }
  }
  wrap.append(t);
  return wrap;
}
async function load(part) {
  for(let i=0;i<20;i++) {
    const res=await fetch(base+part,{signal:AbortSignal.timeout(7000)});
    const data=await res.json();
    if(!res.ok) throw Error(data.error || "数据暂不可用");
    if(res.status!==202) return data.data;
    await new Promise(resolve=>setTimeout(resolve,Math.min(135+i*155,1400)));
  }
  throw Error("数据源响应较慢，其他栏目可继续查看");
}
function renderQuote(q) {
  if(q.name) $("stock-name").textContent=q.name;
  if(q.industry) $("stock-meta").textContent=q.industry;
  $("stock-price").textContent=Number.isFinite(q.price)?String(q.price):"—";
  for(const id of ["stock-price","stock-move"]) $(id).className=color(q.move);
  $("stock-move").textContent=pct(q.move);
  $("stock-turn").textContent=Number.isFinite(q.turnover)?num(q.turnover)+"%":"—";
  $("stock-amount").textContent=money(q.amount);
  $("stock-net").textContent=money(q.net);
  $("stock-no-net").hidden=Number.isFinite(q.net);
  $("stock-net").className=color(q.net);
  $("stock-time").textContent=(q.stale?"上次行情 · ":"")+q.source+" · "+(q.time||"暂无报价时间");
  const cost=$("stock-cost");
  if(cost&&q.price) cost.textContent=cost.dataset.cost+"  "+pct(100*(q.price/Number(cost.dataset.cost)-1));
}
function renderNotes(f) {
  $("stock-notes").replaceChildren(...f.observations.map(text=>el("p",text)));
  $("stock-signals").replaceChildren();
  const signal=f.signals[0];
  if (!signal) $("stock-signals").append(el("span", f.pending ? "正在核对同行和筛选结果…" : f.covered ? "未命中四种默认形态" : "未取得同区间形态数据","muted"));
  if(signal) {
    $("stock-signals").replaceChildren(...signal.flags.map(title=>el("span",title,"stock-sign")));
    if(Number.isFinite(signal.drop) && f.bars.length>=21) {
      const days=f.bars.slice(-21);
      $("stock-signals").append(el("p",days[signal.low].date.slice(5)+" 至 "+days[signal.peak].date.slice(5)+" 累计 "+pct(signal.rise)+"，随后至 "+days[signal.trough].date.slice(5)+" 回撤 "+num(signal.drop)+"%。","muted"));
    }
  }
  const block=$("stock-peers"), group=f.peers;
  block.replaceChildren(el("h2",group?group.industry+" · 行业对比":"行业对比"));
  if(!group) return block.append(el("p",f.pending?"正在核对行业样本…":"暂无可核实的同行业报价。","muted"));
  block.append(el("div",group.day+" · 东财快照，同行等权，剔除 ST 和退市标记股","muted"));
  block.append(table(["区间","本股","行业均值","排名"],[1,5,20].map(n=>[n+" 日",
    el("span",pct(group["d"+n]),color(group["d"+n])),pct(group["avg"+n]),
    group["rank"+n]?group["rank"+n]+" / "+group["n"+n]:"—"])));
  if(group.leaders?.length) {
    block.append(el("p","行业近 5 日涨幅居前","muted"));
    for(const row of group.leaders) {
      const line=el("div",null,"stock-line"), link=el("a",row.name+"　"+row.symbol);
      link.href="/stock/"+row.symbol;
      line.append(link,el("span",pct(row.d5),color(row.d5)));
      block.append(line);
    }
  }
}
function technical() {
  if(!info) { panel.textContent="等待日线数据…"; return; }
  const t=info.technical;
  const grid=el("div",null,"stock-metrics");
  for (const [label,value] of [
    ["MA5",num(t.ma5,3)],["MA20",num(t.ma20,3)],["MA60",num(t.ma60,3)],["量比",num(t.volume_ratio)],
    ["20 日涨跌",pct(t.gain20)],["20 日回撤",pct(t.drawdown20)],["距区间高点",pct(t.gap_high)],["距 MA20",pct(t.above_ma20)],
    ["RSI 14",num(t.rsi14,1)],["MACD 柱",num(t.macd_hist,3)],["DIF / DEA",num(t.macd_dif,3)+" / "+num(t.macd_dea,3)],["ATR 14",num(t.atr14)]
  ]) {
    const item=el("div");
    item.append(el("span",label,"muted"),el("b",value));grid.append(item);
  }
  panel.replaceChildren(grid,el("p","截至 "+info.day+" 收盘。回撤按 20 个交易日内先高后低的收盘价计算。量比为最近一日成交量除以前 5 日日均成交量。","muted"));
}
function renderSupplement(part,data) {
  if(!data || !Object.keys(data).length) {panel.textContent="暂无可用记录，未将缺失数据计为零。"; return;}
  panel.replaceChildren();
  if(part==="funds") {
    const rows=[...data].reverse().map(r=>[r.date,...["main_net","huge_net","big_net","mid_net","small_net"].map(k=>el("span",money(r[k]),color(r[k])))]);
    panel.append(table(["交易日","主力净额","超大单","大单","中单","小单"],rows),
                 el("p","东财资金流 · 单位为元。主力净额已包含超大单和大单。","muted"));
  }
  if(part==="financials") panel.append(table(["指标",...data.periods],data.rows.map(r=>[r.name,...r.values])),
    el("p","财务摘要 · AKShare / 新浪。报告期降序，营收、利润及现金流为当年累计值，金额单位为元。","muted"));
  if(part==="news") {
    for(const article of data) {
      const item=el("details");
      item.append(el("summary",article.title),el("p",article.content||"暂无摘要"),el("div",article.time+" · 东财资讯","muted"));
      panel.append(item);
    }
  }
}
async function activate(part) {
  current=part;
  document.querySelectorAll("[data-part]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.part===part)));
  if(part==="technical") return technical();
  panel.textContent="正在读取资料…";
  if(!panels.has(part)) panels.set(part,load(part));
  try {
    const data=await panels.get(part);
    if(current===part) renderSupplement(part,data);
  } catch(e) {
    panels.delete(part);
    if(current===part) retry(panel,e.message,()=>activate(part));
  }
}
function retry(target,message,fn) {
  const button=el("button","重试","btn");
  button.onclick=fn;
  target.replaceChildren(el("span",message+"　"),button);
}
async function showFacts() {
  const status=$("chart-status");
  status.textContent="读取收盘日线…";
  try {
    info=await load("facts");
    renderChart(info.bars,info.source);
    status.hidden=true;
    renderNotes(info);
    if(current==="technical") technical();
    if (info.pending) updateContext(0);
  } catch(e) {
    status.hidden=false;
    retry(status,e.message,showFacts);
    $("stock-notes").textContent="日线不可用，请核对代码及同步状态。";
    $("stock-peers").replaceChildren(el("h2","行业对比"),el("span","行业样本暂不可用","muted"));
    if(current==="technical") panel.textContent="无法计算指标。";
  }
}
async function updateContext(attempt) {
  if (attempt>=16) {
    renderNotes({...info,pending:false});
    return;
  }
  await new Promise(resolve=>setTimeout(resolve,Math.min(240*(1+attempt),2200)));
  try {
    const latest = await load("facts");
    if (latest.day !== info.day) return;
    info=latest;
    renderNotes(info);
    if (!info.pending) return;
  } catch { /* 保留已展示的日线 */ }
  return updateContext(attempt+1);
}
let gettingQuote = false;
async function showQuote(){
  if(document.hidden || gettingQuote)return;
  gettingQuote = true;
  try {renderQuote(await load("quote"));}
  catch {retry($("stock-time"),"未取得新报价",showQuote);}
  finally {gettingQuote=false;}
}
$("stock-add").onclick=async e=>{
  const b=e.currentTarget;b.disabled=true;
  try {
    const res=await fetch("/watchlist/add",{method:"POST",headers:{Accept:"application/json"},body:new URLSearchParams({symbol})});
    const data=await res.json();
    if(!res.ok) throw Error(data.error||"未能添加");
    b.hidden=true; $("stock-alarms").hidden=false;
    showToast("已加入自选，可继续设置提醒",true);
  } catch(error) {showToast(error.message,false);}
  finally {b.disabled=false;}
};
document.querySelectorAll("[data-part]").forEach(b=>b.onclick=()=>activate(b.dataset.part));
showFacts();
showQuote();
document.addEventListener("visibilitychange",showQuote);
setInterval(showQuote,30000);
