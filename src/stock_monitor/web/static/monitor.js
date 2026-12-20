(() => {
  const $ = id => document.getElementById(id);
  const root = $("monitor");
  const rows = [...root.querySelectorAll("tr[data-stock]")];
  const lookup = new Map(rows.map(row => [row.dataset.stock, row]));
  const esc = value => String(value ?? "").replace(/[&<>"']/g,
    c => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"}[c]));
  const tone = n => n > 0 ? "up" : n < 0 ? "down" : "muted";
  const pct = n => Number.isFinite(n) ? (n > 0 ? "+" : "") + n.toFixed(2) + "%" : "—";
  const price = new Intl.NumberFormat("en-US",{minimumFractionDigits:2,maximumFractionDigits:3,useGrouping:false});
  const clock = new Intl.DateTimeFormat("sv-SE",{dateStyle:"short",timeStyle:"medium",timeZone:"Asia/Shanghai"});
  const nameOf = row => row.querySelector(".batch-check").dataset.name || row.dataset.stock;
  const {badge, holder, tLabels, modelReady, costMin, costMax} = JSON.parse($("m-config").textContent);
  let state, list = "all", selected = [], order = rows.slice();

  async function request(path, payload, method = payload ? "POST" : "GET") {
    const options = {method, signal:AbortSignal.timeout(12000)};
    if (payload) {
      options.headers = {"Content-Type":"application/json"};
      options.body = JSON.stringify(payload);
    }
    const response = await fetch(path, options);
    if (response.status === 404) throw Error("该股票已移出自选，请刷新页面");
    if (response.status === 422) throw Error("请检查门槛数值，价格上限应高于下限");
    if (!response.ok) throw Error("服务暂时不可用，请稍后重试");
    return await response.json();
  }

  function batchChecked() {
    return rows.filter(row => !row.hidden && row.querySelector(".batch-check").checked);
  }
  function recalcBatch() {
    selected = batchChecked();
    const n = selected.length, total = rows.filter(row => !row.hidden).length;
    const btn = $("btn-batch");
    btn.textContent = `分析选中 ${n} 只`;
    btn.disabled = !n || !modelReady || window.analysisBusy;
    btn.title = !modelReady ? "请先配置模型" : window.analysisBusy ? "有分析任务进行中" : !n ? "请先勾选股票" : "";
    $("check-all").checked = total > 0 && n === total;
    $("check-all").indeterminate = n > 0 && n < total;
    $("m-select").textContent = $("check-all").checked ? "取消全选" : "全选";
    $("m-select").disabled = !total;
    $("m-total").textContent = `显示 ${total} / ${rows.length} 只`;
  }
  window.recalcBatch = recalcBatch;  // 与全站任务状态联动。
  $("m-select").onclick = () => $("check-all").click();
  $("check-all").onclick = event => {
    for (const row of rows) if (!row.hidden) row.querySelector(".batch-check").checked = event.target.checked;
    recalcBatch();
  };
  $("batch-form").onsubmit = event => {
    const n = selected.length;
    const lo = (n * costMin).toFixed(2);
    const hi = (n * costMax).toFixed(2);
    if (!n || !modelReady || !confirm(`将用${event.target.elements.version.selectedOptions[0].text}分析 ${n} 只股票，模型可能多轮调用，约 ${lo}~${hi} 元（估算），单只 30~90 秒。\n\n${selected.map(nameOf).join("、")}\n\n确认开始？`)) {
      event.preventDefault();
      return;
    }
    const form = event.target;
    form.querySelectorAll("input[name=symbols]").forEach(i => i.remove());
    for (const row of selected) {
      const input = document.createElement("input");
      input.type = "hidden"; input.name = "symbols"; input.value = row.dataset.stock;
      form.append(input);
    }
  };
  for (const input of root.querySelectorAll("input[type=date]")) input.max = clock.format(Date.now()).slice(0,10);
  root.addEventListener("submit", event => {
    const form = event.target;
    const row = form.closest("tr[data-stock]");
    if (!row) return;
    if (form.matches(".m-remove") && !confirm(`移除 ${nameOf(row)} 并清除该股的持仓记录和提醒规则？历史触发记录会保留。`)) event.preventDefault();
    if (form.matches(".m-hold")) {
      const cost = form.elements.cost_price.value, quantity = form.elements.quantity.value;
      if (!!cost !== !!quantity) { event.preventDefault(); alert("成本与股数需同时填写，清除持仓请将两项留空。"); }
      else if (!cost && row.querySelector("[data-cost]") && !confirm("确认清除本股持仓？")) event.preventDefault();
      else if (!cost) form.elements.entry_date.value = "";
    }
    if (form.querySelector(".js-analyze") && (!modelReady || !confirm(`确认用${form.elements.version.selectedOptions[0].text}分析 ${nameOf(row)}？`))) event.preventDefault();
  });

  function applyFilters() {
    const query = $("m-search").value.trim().toLowerCase();
    const counts = {all:rows.length, held:0, move:0, rules:0};
    let up = 0, down = 0, flat = 0;
    for (const row of rows) {
      const ds = row.dataset, value = ds.pct === "" || ds.missing ? null : +ds.pct;
      const held = row.querySelector("[data-cost]");
      const active = !ds.missing && (Math.abs(value) >= 3 || +ds.ratio >= 2);
      const rules = state?.rules[ds.stock];
      if (held) counts.held++;
      if (active) counts.move++;
      if (rules) counts.rules++;
      if (value !== null) value > 0 ? up++ : value < 0 ? down++ : flat++;
      const match = list === "all" || list === "held" && held || list === "move" && active || list === "rules" && rules;
      row.hidden = !match || query && !(nameOf(row) + ds.stock + $("industry-" + ds.stock).textContent).toLowerCase().includes(query);
    }
    root.querySelectorAll("[data-list]").forEach(button => {
      button.setAttribute("aria-pressed", button.dataset.list === list);
      button.querySelector("span").textContent = counts[button.dataset.list];
    });
    if (rows.length) {
      const total = up + down + flat;
      for (const [i, val] of [up,flat,down].entries()) $("m-meter").children[i].style.width = 100 * val / (total || 1) + "%";
      $("m-breadth-text").innerHTML = total ? `<b class="up">${up} 涨</b> · ${flat} 平 · <b class="down">${down} 跌</b>` : "暂无有效报价";
      $("m-breadth-text").title = `统计 ${total} 只有效报价，未计入 ${rows.length-total} 只`;
      $("m-no-results").hidden = rows.some(row => !row.hidden);
      sortRows();
    }
    recalcBatch();
  }

  function sortRows() {
    if (root.querySelector(".hold-edit[open]")) return;
    const sort = $("m-sort").value;
    const score = ({dataset:d}) => {
      if (sort === "initial") return -d.pos;
      if (d.missing) return -Infinity;
      if (sort === "return" || sort === "drawdown") return d[sort] ? +d[sort] : -Infinity;
      return d.pct === "" ? -Infinity : (sort === "gain" ? +d.pct : -d.pct);
    };
    const next = rows.slice().sort((a,b) => score(b) - score(a) || a.dataset.pos - b.dataset.pos);
    if (next.some((row,i) => row !== order[i])) $("m-no-results").before(...next);
    order = next;
  }
  root.querySelectorAll("[data-list]").forEach(button => button.onclick = () => { list = button.dataset.list; applyFilters(); });
  for (const id of ["m-sort","m-search"]) $(id).oninput = event => { event.stopPropagation(); applyFilters(); };

  function decCellHTML(a) {
    const h = holder[a.holder_action];
    const rule = String(a.entry_trigger || "");
    return `<a href="/analysis/${Number(a.id)}"><span class="badge ${esc(a.decision)}">${esc(badge[a.decision])} ${Number.isFinite(a.confidence) ? Math.round(a.confidence*100)+'%' : ''}</span></a>
      ${h ? `<span class="badge ${esc(h[0])}">${esc(h[1])}</span>` : ""}
      ${a.decision === "buy" && rule ? `<div class="m-trigger" title="${esc(rule)}">触发：${esc(rule.slice(0,26))}${rule.length>26?"…":""}</div>` : ""}
      <small title="上次分析 ${esc(a.created_at)}">${esc(a.created_at?.slice(5,16))} · ${esc(a.strategy_label || "")}</small>`;
  }

  function applyQuotes(data) {
    const ts = $("quote-time");
    const newest = Math.max(0, ...Object.values(data.quotes || {}).map(q => q?.quote_time > 0 && q.quote_time < 1e11 ? +q.quote_time : 0));
    const day = newest ? clock.format(newest*1000).slice(0,10) : "";
    if (data.source) ts.dataset.last = `${day ? "行情 " + day + " · " : ""}${data.source}延时` +
      (data.time ? ` · 抓取于 ${data.time}` : " · 上次报价");
    const missing = data.missing?.length || 0;
    const status = data.pending ? "正在更新报价…" : !data.ok || !data.time ? "行情暂未更新" : missing ? `${missing} 只暂无新报价` : "";
    ts.textContent = [ts.dataset.last, status].filter(Boolean).join(" · ");
    const today = clock.format(Date.now()).slice(0,10);
    for (const row of rows) {
      const ds = row.dataset, sym = ds.stock, q = data.quotes?.[sym];
      const cell = $("dec-"+sym), dec = data.decisions?.[sym];
      if (dec && String(dec.id) !== cell.dataset.fp) {
        cell.dataset.fp = dec.id;
        cell.innerHTML = decCellHTML(dec);
      }
      const last = $("price-"+sym), stamp = row.querySelector(".m-stamp");
      if (q && q.price > 0) {
        ds.quote = q.quote_time || "";
        ds.pct = q.pct_change ?? "";
        last.textContent = price.format(q.price);
        const pc = $("pct-"+sym);
        pc.textContent = pct(q.pct_change); pc.className = tone(q.pct_change);
        const gain = $("gain-"+sym);
        if (gain) {
          ds.return = (q.price / +gain.dataset.cost - 1) * 100;
          gain.textContent = pct(+ds.return); gain.className = tone(+ds.return);
        }
        ds.drawdown = q.high >= q.price ? (1-q.price/q.high)*100 : "";
        row.querySelector(".m-drop").textContent = ds.drawdown ? "回撤 "+(+ds.drawdown).toFixed(2)+"%" : "";
      }
      const age = Date.now()/1000 - +ds.quote;
      const time = +ds.quote > 0 && +ds.quote < 1e11 ? clock.format(+ds.quote * 1000) : "";
      const old = age > (state?.max_age || 300);
      const halted = q?.halted ?? $("halt-"+sym).textContent.trim();
      const stale = !q || q.stale || !time || age < -1 || halted || old && state?.in_window
        || newest && !time.startsWith(day);
      ds.missing = stale ? "1" : "";
      last.parentElement.classList.toggle("m-old", !!stale);
      if (!q && !(+last.textContent > 0)) last.textContent = data.pending ? "加载中…" : "暂无报价";
      const label = !q ? (data.pending ? "更新中" : "未更新") : halted ? "停牌" : !time ? "时间缺失" : stale ? "过期" : "";
      const shortTime = time ? (time.startsWith(today) ? time.slice(11) : time.slice(5,16)) : "";
      stamp.textContent = [data.source === "多源" && q?.source, label, shortTime].filter(Boolean).join(" ");
      stamp.title = [q?.source || data.source, time, stale ? "不触发提醒" : ""].filter(Boolean).join(" · ");
      $("halt-"+sym).hidden = !!label || q?.halted != null;
    }
    if (dialog.open) updateReference(edit.dataset.symbol);
    applyFilters();
  }

  function renderIntraday(events, alerts) {
    const area = $("m-intraday");
    const fp = JSON.stringify([events, alerts]);
    if (area.dataset.fp === fp) return;
    area.dataset.fp = fp;
    area.innerHTML = events.length || alerts.length ? `<section class="m-panel" id="tbar"><h2>策略与做T提醒</h2>
      ${alerts.map(a => `<article><b>${esc(a.title)}</b> · ${esc(a.created_at.slice(11,16))}<div>${esc(a.text)}</div></article>`).join("")}
      ${events.map(e =>
      `<article><b>${esc(tLabels[e.event_type])}</b> <a href="/stock/${esc(e.symbol)}">${esc(e.symbol)}</a>
       触发价 ${esc(e.trigger_price)} · 行情价 ${esc(e.actual_price)} · ${esc(e.created_at.slice(11,16))}
       <small>${e.llm_confirmed===1?"LLM已确认":e.llm_confirmed===0?"LLM证伪":"规则提醒"}</small>
       <div>${esc(e.advice_text)}</div></article>`).join("")}</section>` : "";
  }

  let earlier, busy, loading, revision = 0;
  function renderHistory() {
    const events = earlier || state.events, history = $("m-history");
    $("m-newest").hidden = !earlier;
    $("m-read-all").disabled = !state.unread;
    $("m-older").hidden = events.length < state.page_size;
    const fp = JSON.stringify(events);
    if (history.dataset.fp === fp) return;
    history.dataset.fp = fp;
    history.innerHTML = events.length ? events.map(e => `<article class="${e.read?"":"m-new"}">
      <a href="/stock/${esc(e.symbol)}">${esc(e.name)} ${esc(e.symbol)}</a>
      <div><strong>${esc(e.title)}</strong> · ${esc(e.text)}
        <small>${esc(e.source)} · 报价 ${clock.format(e.quote_time*1000)} · 记录 ${esc(e.created_at.slice(11))}</small></div>
      ${e.read?"<small>已读</small>":`<button class="btn" data-read="${e.id}">标为已读</button>`}</article>`).join("")
      : `<p class="m-meta">${earlier ? "没有更早的记录。" : "暂无触发记录。点击自选股旁的「设置提醒」，选择价格、涨跌幅或日内回撤条件。"}</p>`;
  }
  function applyState(next) {
    const last = next.events[0];
    if (state && last && last.id > (state.events[0]?.id || 0) && !last.read) {
      showToast(`${last.name} · ${last.title}，${last.text}`, true);
    }
    state = next;
    $("m-error").hidden = true;
    $("m-mode").textContent = state.scheduler ? "盘中后台监控" : "后台调度关闭，仅此页可见时检查";
    $("m-unread").textContent = state.unread ? state.unread + " 未读" : "暂无未读";
    $("m-unread").classList.toggle("m-new", !!state.unread);
    $("m-active").textContent = `${state.active} 条启用规则`;
    $("m-preview").textContent = last ? `${last.name} · ${last.title} · ${last.created_at.slice(5,16)}` : "可监控价格、涨跌幅和日内回撤";
    for (const row of rows) {
      const button = row.querySelector(".m-rule"), rule = state.rules[row.dataset.stock];
      button.disabled = false;
      button.classList.toggle("has", !!rule?.enabled);
      button.textContent = !rule ? "设置提醒" : !rule.enabled ? "已暂停" : `${Object.keys(rule.values).length} 条提醒`;
    }
    renderHistory(); renderIntraday(state.t_events, state.alerts); applyFilters();
  }
  function failure() {
    $("m-error").textContent = "提醒记录更新失败，已保留上次内容。请稍后重试。";
    $("m-error").hidden = false;
  }
  async function refreshState() {
    if (busy || loading) return;
    loading = true;
    const expected = revision;
    try {
      const next = await request("/monitor/state");
      if (revision === expected) applyState(next);
    } catch { if (revision === expected) failure(); }
    finally { loading = false; }
  }
  $("events").onclick = async event => {
    const b = event.target.closest("button");
    if (!b || busy || !state) return;
    busy = true; revision++;
    try {
      if (b.id === "m-older" || b.id === "m-newest") {
        const before = (earlier || state.events).at(-1)?.id;
        earlier = b.id === "m-newest" ? null : (await request("/monitor/events?before="+before)).events;
        renderHistory();
        $("m-history").scrollTop = 0;
      } else {
        const through = b.id === "m-read-all", id = through ? state.events[0].id : +b.dataset.read;
        const next = await request("/monitor/events/read", {id, through});
        for (const item of earlier || []) if (through || item.id === id) item.read = true;
        applyState(next);
      }
    } catch { failure(); }
    finally { busy = false; }
  };

  const dialog = $("m-dialog"), edit = $("m-edit");
  const fields = [...edit.querySelectorAll("input[type=number]")];
  function updateReference(symbol) {
    const stamp = lookup.get(symbol).querySelector(".m-stamp").textContent;
    $("m-reference").textContent = ["当前页面报价 "+$("price-"+symbol).textContent, stamp].filter(Boolean).join(" · ");
  }
  function openEditor(symbol) {
    const row = lookup.get(symbol);
    if (!row || !state) return;
    const rule = state.rules[symbol];
    edit.dataset.symbol = symbol;
    $("m-symbol").textContent = nameOf(row) + " · " + symbol;
    updateReference(symbol);
    $("m-edit-error").hidden = true;
    for (const field of fields) field.value = rule?.values[field.name] ?? "";
    edit.elements.enabled.checked = rule?.enabled ?? true;
    $("m-delete").hidden = !rule;
    dialog.showModal();
  }
  root.addEventListener("click", event => {
    const button = event.target.closest("[data-rule]");
    if (button) openEditor(button.dataset.rule);
  });
  $("m-cancel").onclick = () => dialog.close();
  dialog.onclose = () => {
    edit.reset();
    if (location.search.includes("symbol=")) history.replaceState({}, "", location.pathname + location.hash);
  };
  async function saveRule(clear) {
    if (busy) return;
    const values = {};
    if (!clear) for (const field of fields) if (field.value !== "") values[field.name] = field.valueAsNumber;
    const symbol = edit.dataset.symbol, err = $("m-edit-error");
    busy = true; revision++;
    try {
      if (!clear && !Object.keys(values).length) throw Error("请填写至少一项条件。");
      if (values.above <= values.below) throw Error("价格上限应高于下限。");
      const payload = {values, enabled:edit.elements.enabled.checked};
      for (const b of edit.querySelectorAll("button")) b.disabled = true;
      applyState(await request("/monitor/rules/"+symbol, payload, "PUT"));
      dialog.close();
      showToast(nameOf(lookup.get(symbol)) + (clear ? " 已移除提醒" : payload.enabled ? " 提醒已保存" : " 提醒已暂停"), true);
    } catch (e) {
      err.hidden = false;
      err.textContent = e.name === "Error" ? e.message : "保存失败，请检查服务后重试。";
    } finally {
      for (const b of edit.querySelectorAll("button")) b.disabled = false;
      busy = false;
    }
  }
  edit.onsubmit = e => { e.preventDefault(); saveRule(false); };
  $("m-delete").onclick = () => {
    if (confirm("移除这只股票的所有提醒规则？已触发的记录会保留。")) saveRule(true);
  };

  let polling = false, timer;
  async function refreshQuotes(force=false) {
    if (document.hidden || polling) return;
    polling = true;
    let retryIn = 0;
    clearTimeout(timer);
    const button = $("btn-refresh");
    if (button) button.disabled = true;
    if (force) button.textContent = "刷新中…";
    try {
      if (rows.length) {
        const data = await request(force ? "/quotes/refresh" : "/quotes", null, force ? "POST" : "GET");
        if (data.pending) retryIn = data.time ? 1050 : 220;
        applyQuotes(data);
      }
    } catch { applyQuotes({ok:false}); }
    finally {
      if (button) { button.disabled = false; button.textContent = "刷新行情"; }
      polling = false;
      timer = setTimeout(refreshQuotes, retryIn || (state?.in_window === false ? 30000 : 5000));
    }
    if (!retryIn) await refreshState();
  }
  let warming = false, warmTimer;
  async function refreshContext(attempt=0) {
    if (!rows.length || document.hidden || warming) return;
    warming = true;
    clearTimeout(warmTimer);
    let retry = true;
    try {
      const data = await request("/monitor/context");
      for (const [sym, r] of Object.entries(data.rows)) {
        if (!lookup.has(sym)) continue;
        lookup.get(sym).dataset.ratio = r.volume_ratio ?? "";
        const tech = $("tech-"+sym);
        tech.title = r.tech_title || "";
        tech.innerHTML = r.saved_date ? `<span class="muted">${esc(r.tech)}<small>历史 · ${esc(r.saved_date)} · ${r.pending?"更新中":"更新失败"}</small></span>` :
          r.tech && r.tech !== "—" ? `<span class="${esc(r.tech_cls)}">${esc(r.tech)}</span>` :
          `<span class="muted">${r.pending?"加载中…":"指标缺失"}</span>`;
        $("industry-"+sym).innerHTML = esc(r.board || r.industry || "—") +
          (r.board_pct == null ? "" : `<small class="${tone(r.board_pct)}">${pct(r.board_pct)}</small>`);
        $("halt-"+sym).textContent = r.halted ? "停牌" : "";
      }
      retry = data.loading;
      if (!retry) $("wl-table").removeAttribute("data-loading");
      applyFilters();
    } catch { /* 短暂断连保留原指标 */ }
    finally {
      warming = false;
      const soon = retry && attempt < 9;
      warmTimer = setTimeout(() => refreshContext(soon ? attempt+1 : 0), soon ? Math.min(5000,900*(attempt+1)) : 300000);
    }
  }
  if ($("btn-refresh")) $("btn-refresh").onclick = () => refreshQuotes(true);
  if (location.hash === "#events") $("events").open = true;
  applyFilters();
  refreshState().then(() => {
    const symbol = new URLSearchParams(location.search).get("symbol");
    if (symbol && lookup.has(symbol)) openEditor(symbol);
    else if (/^[0-9]{6}$/.test(symbol)) {
      root.querySelector(".m-add input").value = symbol;
      showToast(symbol + " 当前不在自选中，添加后即可设置提醒。", false);
    }
  });
  refreshQuotes();
  if (rows.length) warmTimer = setTimeout(refreshContext, 650);
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) { refreshQuotes(); refreshContext(); }
  });
})();
