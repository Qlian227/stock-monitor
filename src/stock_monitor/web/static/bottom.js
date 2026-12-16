let sectorRequest = 0;
async function openSector(sym) {
  const request = ++sectorRequest;
  const m = document.getElementById('sector-modal');
  const body = document.getElementById('sector-body');
  m.style.display = 'flex';
  body.innerHTML = '<p class="muted">加载中…</p>';
  try {
    const r = await fetch(`/bottom/sector/${sym}`, {signal: AbortSignal.timeout(20000)});
    const d = await r.json();
    if (request !== sectorRequest) return;
    const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    if (!d.ok) { body.innerHTML = `<p class="muted">${esc(d.error)}</p>`; return; }
    const fmt = v => (v === null || v === undefined) ? '—' : (v > 0 ? '+' : '') + Number(v).toFixed(2) + '%';
    const cls = v => (v === null || v === undefined) ? 'muted' : v > 0 ? 'up' : v < 0 ? 'down' : 'muted';
    const rows = d.recent.map(x =>
      `<tr><td class="mono">${esc(x.date)}</td><td>${Number(x.close).toFixed(2)}</td><td class="${cls(x.pct)}">${fmt(x.pct)}</td></tr>`).join('');
    body.innerHTML = `
      <h2 style="margin:0 0 6px">板块：${esc(d.board)} <span class="muted mono" style="font-size:12px">${esc(d.code)}</span></h2>
      <p style="margin:6px 0"><span style="white-space:nowrap">今日 <b class="${cls(d.pct_today)}">${fmt(d.pct_today)}</b></span> ·
        <span style="white-space:nowrap">近5日 <b class="${cls(d.chg_5d)}">${fmt(d.chg_5d)}</b></span> ·
        <span style="white-space:nowrap">近20日 <b class="${cls(d.chg_20d)}">${fmt(d.chg_20d)}</b></span> ·
        <span style="white-space:nowrap">近60日 <b class="${cls(d.chg_60d)}">${fmt(d.chg_60d)}</b></span></p>
      <p class="muted" style="margin:6px 0;font-size:12px">近5/20/60日为等权指数（前${esc(d.members)}大市值股合成，起点100），今日为板块官方快照。个股对照：${esc(d.stock_name)}（${esc(d.symbol)}）近20日 <b class="${cls(d.stock_drop_20d)}">${fmt(d.stock_drop_20d)}</b> · 合成截至 ${esc(d.last_date)}</p>
      <div class="table-wrap"><table class="dense" style="margin-top:6px"><tr><th>日期</th><th>等权指数</th><th>日涨跌</th></tr>${rows}</table></div>`;
  } catch (e) {
    if (request !== sectorRequest) return;
    body.innerHTML = '<p class="muted">加载失败，请稍后再试</p>';
  }
}
// —— 行展开（DECISION-7 列瘦身）：点行或 ▾ 切换详情行；链接/按钮/表单不触发。
// 事件委托挂 document，懒加载插入的分组行同样生效
function toggleBRow(tr) {
  const extra = tr.nextElementSibling;
  if (!extra || !extra.classList.contains("b-extra")) return;
  extra.hidden = !extra.hidden;
  const t = tr.querySelector(".row-toggle");
  if (t) {
    t.textContent = extra.hidden ? "▾" : "▴";
    t.setAttribute("aria-expanded", String(!extra.hidden));
  }
}
document.addEventListener("click", (e) => {
  const tg = e.target.closest(".row-toggle");
  if (tg) { toggleBRow(tg.closest("tr")); return; }
  if (e.target.closest("a, button, form, summary")) return;
  const tr = e.target.closest("tr.b-row");
  if (tr) toggleBRow(tr);
});
// —— 懒加载（DECISION-7 + L4B-2）：默认页只有重点前 20 / 平铺前 50（保序截断，第 1 行
// 仍是答案），展开分组或「加载更多」时按需拉 /bottom/group HTML 片段（每页 100 行）；
// exclude=重点 20 已展示的代码（组内不重复）。template 元素解析片段，tr 可安全插入 tbody。
// L4B-10：绑定逻辑抽成 initGroupLazyLoad() 可重入——心跳换新整块替换 #bottom-main 后，
// 新页的 details 需要重新绑定；EXCLUDE 同步为新容器的 data-exclude。
let EXCLUDE = document.getElementById("bottom-groups")
  ? (document.getElementById("bottom-groups").dataset.exclude || "") : "";
async function fetchRows(params) {
  const res = await fetch("/bottom/group?" + params.toString(), {signal: AbortSignal.timeout(8000)});
  if (!res.ok) throw new Error("HTTP " + res.status);  // L2B-7：500 错误页不得注入 tbody
  return res.text();
}
function parseRows(html) {
  const tpl = document.createElement("template");
  tpl.innerHTML = html;
  return tpl.content;
}
function initGroupLazyLoad() {
  const gbox = document.getElementById("bottom-groups");
  if (!gbox) return;
  EXCLUDE = gbox.dataset.exclude || "";
  gbox.querySelectorAll("details.b-group").forEach((d) => {
    if (d.dataset.bound === "1") return;  // 重复换新防重绑
    d.dataset.bound = "1";
    d.addEventListener("toggle", async () => {
      if (!d.open || d.dataset.loaded) return;
      d.dataset.loaded = "busy";
      const body = d.querySelector("tbody.group-body");
      if (!body) return;
      body.innerHTML = '<tr><td colspan="7" class="muted">加载中…</td></tr>';
      try {
        const q = new URLSearchParams({ status: d.dataset.status, exclude: EXCLUDE, offset: "0" });
        const frag = parseRows(await fetchRows(q));
        body.innerHTML = "";
        body.appendChild(frag);
        d.dataset.loaded = "1";
      } catch (e) {
        delete d.dataset.loaded;
        body.innerHTML = '<tr><td colspan="7" class="muted">加载失败，收起后再展开可重试</td></tr>';
      }
    });
  });
}
initGroupLazyLoad();
// 「加载更多」（分组翻页 + 平铺翻页共用）：事件委托挂在 document，懒加载插入的按钮同样生效；
// 成功后移除旧按钮行、把新行（含下一页按钮）追加到本表 tbody
document.addEventListener("click", async (e) => {
  const btn = e.target.closest("button.group-more");
  if (!btn) return;
  btn.disabled = true;
  const label = btn.textContent;
  btn.textContent = "加载中…";
  try {
    const q = new URLSearchParams({ status: btn.dataset.status, sort: btn.dataset.sort || "",
                                    dir: btn.dataset.dir || "", exclude: btn.dataset.exclude || EXCLUDE,
                                    offset: btn.dataset.offset || "0" });
    const frag = parseRows(await fetchRows(q));
    const tbody = btn.closest("table").querySelector("tbody");
    btn.closest("tr").remove();
    tbody.appendChild(frag);
  } catch (err) {
    btn.disabled = false;
    btn.textContent = label + "（失败，点击重试）";
  }
});
// —— L4B-10：心跳后台刷新完成后局部换新。仅 refreshing 首屏存在提示条时启用：
// 分段读取当前页面，提示条消失（服务端心跳缓存已写回）即整块替换 #bottom-main
//（分组懒加载经 initGroupLazyLoad() 重绑）；whenIdle/inputBusy 填表保护与看板 A6 同款。
// ~30s 上限：超时保留提示条（文案已含手动刷新指引），不无限轮询。
(function () {
  const bar = document.getElementById("bottom-refresh-bar");
  if (!bar) return;
  let tries = 0;
  function swap(fresh) {
    const cur = document.getElementById("bottom-main");
    const next = fresh.getElementById("bottom-main");
    if (cur && next) { cur.replaceWith(next); initGroupLazyLoad(); }
    const b = document.getElementById("bottom-refresh-bar");
    if (b) b.remove();
  }
  function poll() {
    if (++tries > 14) {
      bar.textContent = "刷新仍未完成，当前保留上次扫描结果。请稍后重新打开。";
      return;
    }
    setTimeout(async () => {
      if (document.hidden) { tries--; poll(); return; }
      let fresh = null;
      try {
        const res = await fetch(location.pathname + location.search, {signal: AbortSignal.timeout(8000)});
        if (!res.ok) throw new Error(res.status);
        fresh = new DOMParser().parseFromString(await res.text(), "text/html");
      } catch (e) { poll(); return; }  // 网络抖动：下轮再试
      if (!fresh || fresh.getElementById("bottom-refresh-bar")) { poll(); return; }  // 仍在刷新
      whenIdle(() => {
        if (inputBusy()) { setTimeout(poll, 4000); return; }  // 强放行撞上填表：顺延
        if (document.querySelector(".b-group[open], .b-extra:not([hidden]), #bottom-main .group-more:disabled")) {
          bar.textContent = "新名单已就绪，已保留当前展开内容。";
          const apply = document.createElement("button");
          apply.className = "btn";
          apply.textContent = "显示新名单";
          apply.onclick = () => { if (!inputBusy()) swap(fresh); };
          bar.append(apply);
        } else swap(fresh);
      });
    }, Math.min(250 * tries, 3000));
  }
  poll();
})();
