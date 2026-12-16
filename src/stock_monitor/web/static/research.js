import {root, $, escape, tone, pct, empty, watch, stockLink, params, request, failed, pressed} from "./opportunities_shared.js";

const loadedMembers = new Map();
const periods = {d1:"当日", d5:"5 日", d20:"20 日"};
const yi = n => Number.isFinite(n) ? (n / 1e8).toFixed(2) + " 亿" : "—";
let boards = [], selected, members, requestId = 0, searchTimer;
let kind = params.get("kind") === "concept" ? "concept" : "industry";
let period = Object.hasOwn(periods, params.get("period")) ? params.get("period") : "d5";
let status = "全部", rank = "gain", pinned = params.get("board"), loading = false, loadedAt = 0;
let symbolSearch = "", outperform = false;

async function loadBoards() {
  if (loading) return;
  loading = true;
  if (!boards.length) $("boards").innerHTML = empty("正在更新涨幅榜…");
  try {
    boards = (await request("/research/directions")).rows;
    loadedAt = Date.now();
    loadedMembers.clear();
    members = null;
    if (pinned) {
      const target = boards.find(b => b.code === pinned);
      if (target) kind = target.kind;
      else {
        pinned = null;
        $("watchError").textContent = "该板块暂无可比行情，已显示涨幅榜。";
        $("watchError").hidden = false;
      }
    }
    showBoards(false);
  } catch {
    boards = [];
    selected = members = null;
    loadedMembers.clear();
    requestId++;
    $("asof").textContent = "沪深 A 股 · 等待可核实报价";
    $("boardCount").textContent = "";
    for (const count of $("status").querySelectorAll("b")) count.textContent = "—";
    failed($("boards"), "暂时无法核实板块行情，请检查网络后重试。", loadBoards);
    $("detail").innerHTML = empty("板块行情就绪后可查看龙头");
  } finally {
    loading = false;
  }
}
function showBoards(reset) {
  const query = $("boardSearch").value.trim().toLowerCase();
  const comparable = boards.filter(b => b.kind === kind && Number.isFinite(b[period]));
  $("asof").textContent = "沪深 A 股 · " + (boards[0]?.day || "") + " · 延时行情 · " + (boards[0]?.source || "东财");
  pressed($("kind"), "kind", kind);
  pressed($("period"), "period", period);
  pressed($("status"), "status", status);
  for (const btn of $("status").querySelectorAll("button")) {
    const key = btn.dataset.status;
    btn.querySelector("b").textContent = key === "全部" ? comparable.length : comparable.filter(b => b.status === key).length;
  }
  const rows = comparable.filter(b => (status === "全部" || b.status === status) &&
    (b.name + b.code).toLowerCase().includes(query)).sort((a,b) => b[period] - a[period]);
  $("boardCount").textContent = rows.length + " 个板块";
  root.querySelectorAll(".r-titles span").forEach((s,i) => s.classList.toggle("r-focus", Object.keys(periods)[i-1] === period));
  if (!rows.length) {
    $("boards").innerHTML = empty("没有匹配的板块，可切换状态或清空搜索。");
    $("detail").innerHTML = empty("选择板块后可查看成分股和涨跌家数。");
    selected = members = null;
    requestId++;
    return;
  }
  const next = rows.find(b => b.code === pinned) || rows[0];
  $("boards").innerHTML = rows.map((b,i) => {
    const cells = Object.keys(periods).map(k => {
      const strength = Math.min(24, Math.abs(b[k] || 0)*({d1:6,d5:2.5,d20:1.6}[k])) + 3;
      return `<b class="${tone(b[k])}" style="--pct:${strength}%">${pct(b[k])}</b>`;
    }).join("");
    const tag = b.status === "常态" ? "" : `<em>${escape(b.status)}</em>`;
    return `<button class="r-heat" data-board="${escape(b.code)}" aria-pressed="${b === next}">
      <span title="${escape(b.name)}"><small>${i+1}</small>${escape(b.name)}${tag}</span>${cells}</button>`;
  }).join("");
  if (reset) $("boards").scrollTop = 0;
  const active = $("boards").querySelector("[aria-pressed=true]");
  if (pinned && active) $("boards").scrollTop = active.offsetTop - $("boards").clientHeight / 2;
  if (next.code !== selected?.code || !members) choose(next);
  else {selected = next; showLeaders(); saveBoard();}
}
function saveBoard() {
  const search = new URLSearchParams({board:selected.code, period});
  history.replaceState(null, "", "?" + search);
}
async function choose(board) {
  const seq = ++requestId;
  if (board.code !== selected?.code) {symbolSearch = ""; outperform = false;}
  selected = board;
  saveBoard();
  members = loadedMembers.get(board.code) || null;
  pressed($("boards"), "board", board.code);
  showLeaders();
  if (members) return;
  try {
    const data = await request("/research/leaders/" + encodeURIComponent(board.code));
    if (seq !== requestId) return;
    if (data.day !== board.day) throw Error("板块和成分股日期不一致，请刷新行情");
    members = data.rows;
    loadedMembers.set(board.code, members);
    showLeaders();
  } catch (error) {
    if (seq === requestId) {
      const note = board.kind === "concept" ? "。可先切换到行业，联网后再核实当前概念成员。" : "";
      failed($("leaderTable"), error.message + note, () => choose(board));
    }
  }
}
function showLeaders() {
  const b = selected;
  const comparable = (members || []).filter(r => Number.isFinite(r[period]));
  const winning = comparable.filter(r => r[period] > b[period]).length;
  const breadth = comparable.length ? `<div class="r-line r-breadth-label">
      <span>${periods[period]}可比成分股 ${comparable.length} 只</span>
      <span>上涨 ${comparable.filter(r => r[period] > 0).length} 只 · 跑赢板块 ${winning} 只</span></div>` : "";
  const choices = Object.entries({gain:"涨幅",amount:"成交额",cap:"总市值"}).map(([id,name]) =>
    `<button data-rank="${id}" aria-pressed="${rank === id}" ${members ? "" : "disabled"}>${name}</button>`).join("");
  const prev = b.status === "启动" ? `此前 4 日 ${pct(b.prev4)} · 当日 ${pct(b.d1)}` :
    `前 15 日 ${pct(b.prev15)} · 近 5 日 ${pct(b.d5)}`;
  const evidence = b.status === "分化" ? `当日 ${pct(b.d1)}` : prev;
  const ratio = Number.isFinite(b.breadth) ? b.breadth.toFixed(1) + "%" : "—";
  $("detail").innerHTML = `<div class="r-top">
    <div class="r-line"><h3>${escape(b.name)} <span class="r-label">板块龙头</span></h3>
    <span class="r-label">${periods[period]} <strong class="${tone(b[period])}">${pct(b[period])}</strong></span></div>
    <div class="r-evidence"><a href="#formula">${escape(b.status)}</a> ${evidence} · 当日上涨占比 ${ratio}</div>
    ${Number.isFinite(b.breadth) ? `<div class="r-breadth"><i style="width:${b.breadth}%"></i></div>` : ""}
    <div class="r-label r-line"><span>板块当日 <b class="up">${b.up ?? "—"} 涨</b> · <b class="down">${b.down ?? "—"} 跌</b></span>
      <span>主力净流入 <b class="r-num ${tone(b.net)}">${yi(b.net)}</b></span></div>
    ${breadth}
    </div>
    <div class="r-options">
      <div class="r-switch">${choices}</div>
      <a class="r-link" href="/opportunities?board=${encodeURIComponent(b.code)}">查板块回撤股 →</a>
    </div>
    <div id="leaderTable">${empty("正在获取成分股…")}</div>`;
  if (members) {
    $("leaderTable").innerHTML = `<div class="r-line r-filter">
      <label><input type="checkbox" id="outperform" ${outperform ? "checked" : ""}> 只看跑赢板块</label>
      <span id="leaderCount" class="r-label"></span>
      <input type="search" id="leaderSearch" placeholder="股票名或代码" aria-label="搜索成分股" value="${escape(symbolSearch)}">
      </div><div id="leaders"></div>`;
    $("leaderSearch").oninput = e => {symbolSearch = e.target.value; renderRows();};
    $("outperform").onchange = e => {outperform = e.target.checked; renderRows();};
    renderRows();
  }
}
function renderRows(limit = 50) {
  const query = symbolSearch.trim().toLowerCase();
  const sortKey = rank === "gain" ? period : rank;
  const ranked = members.filter(r => Number.isFinite(r[sortKey]))
    .sort((a,b) => b[sortKey] - a[sortKey] || b.amount - a.amount || a.symbol.localeCompare(b.symbol));
  const rows = ranked.filter((r,i) => {
    r.position = i + 1;
    return (!outperform || (Number.isFinite(r[period]) && r[period] > selected[period])) &&
      (r.name + r.symbol).toLowerCase().includes(query);
  });
  $("leaderCount").textContent = `共 ${rows.length} 只 · 已剔除 ST 和退市标记股`;
  const notCap = rank !== "cap";
  $("leaders").innerHTML = rows.length ? `<div class="r-scroll"><table data-order="${rank}">
    <thead><tr><th>股票 / 现价</th><th>${periods[period]}涨幅</th><th title="相对板块同期涨幅的百分点">较板块</th>
      <th class="${notCap ? "" : "r-optional"}">成交额</th><th class="${notCap ? "r-optional" : ""}">总市值</th><th>跟踪</th></tr></thead>
    <tbody>${rows.slice(0,limit).map(r => {
      const excess = Number.isFinite(r[period]) ? Math.round((r[period] - selected[period])*100)/100 : null;
      return `<tr>
      <td>${stockLink(r)}<small><span class="r-position">${r.position} · </span>${escape(r.symbol)}<span class="r-last-price">${r.price.toFixed(2)}</span></small></td>
      <td class="${tone(r[period])}">${pct(r[period])}</td>
      <td class="${tone(excess)}">${excess == null ? "—" : (excess > 0 ? "+" : "") + excess.toFixed(2)}<small>百分点</small></td>
      <td class="${notCap ? "" : "r-optional"}">${yi(r.amount)}</td><td class="${notCap ? "r-optional" : ""}">${yi(r.cap)}</td>
      <td>${watch(r.symbol)}</td></tr>`;
    }).join("")}</tbody></table>
      ${rows.length > limit ? `<div class="r-actions"><button class="btn" data-more="${limit+50}">查看更多（已展示 ${limit} / ${rows.length}）</button></div>` : ""}
    </div>` : empty("未匹配到成分股，可清空搜索或更换排名指标。");
}

root.addEventListener("click", e => {
  const btn = e.target.closest("button");
  if (!btn) {
    if (e.target.closest('a[href="#formula"]')) $("formula").open = true;
    return;
  }
  const d = btn.dataset;
  if (d.kind || d.period || d.status) {
    if (d.kind || d.status) {
      if (d.kind) kind = d.kind;
      status = d.status || "全部";
      pinned = null;
      $("boardSearch").value = "";
    }
    if (d.period) period = d.period;
    if (boards.length) showBoards(true);
  }
  if (d.board) {
    pinned = d.board;
    if (pinned !== selected?.code) choose(boards.find(b => b.code === d.board));
    if (window.matchMedia("(max-width:950px)").matches) $("detail").scrollIntoView({block:"start"});
  }
  if (d.rank && members) {rank = d.rank; pressed(btn.parentElement, "rank", rank); renderRows();}
  if (d.more) {
    const top = $("leaders").querySelector(".r-scroll").scrollTop;
    renderRows(Number(d.more));
    $("leaders").querySelector(".r-scroll").scrollTop = top;
  }
});
$("boardSearch").oninput = () => {
  clearTimeout(searchTimer);
  pinned = null;
  searchTimer = setTimeout(() => {if (boards.length) showBoards(true);},150);
};
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && Date.now() - loadedAt >= 120000) loadBoards();
});
loadBoards();
