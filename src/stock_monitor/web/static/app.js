// 只替换就绪的区域。更新期间保留当前值、已展开的内容和正在操作的按钮。
const fragments = document.querySelector("[data-fragments]");
let sectionTimer, updatingSections = false;
async function readSections(all, panel = null) {
  if (updatingSections || document.hidden) return;
  updatingSections = true;
  const button = document.getElementById("home-refresh");
  if (button && all) {
    button.disabled = true;
    button.textContent = "更新中…";
  }
  try {
    const target = fragments?.dataset.fragments || location.pathname + location.search;
    const response = await fetch(target, {signal:AbortSignal.timeout(5000)});
    if (!response.ok) throw Error();
    const fresh = new DOMParser().parseFromString(await response.text(), "text/html");
    const panels = panel ? [panel] : all ? fragments.querySelectorAll("[id]") : document.querySelectorAll("[data-pending]");
    for (const cur of panels) {
      if (cur === button || cur.contains(document.activeElement) && !cur.contains(button)) continue;
      const next = fresh.getElementById(cur.id);
      if (!next) continue;
      // 部分报价到达后先显示。仍在等待的区域不能用空内容覆盖已显示的数据。
      if (next.hasAttribute("data-pending") && Number(next.dataset.available || 0) <= Number(cur.dataset.available || 0)) {
        cur.setAttribute("data-pending", "");
        continue;
      }
      if (cur.querySelector("details[open]")) next.querySelector("details")?.setAttribute("open", "");
      cur.replaceWith(next);
    }
    return true;
  } catch {
    return false;
  } finally {
    updatingSections = false;
    if (button && all) {
      button.disabled = false;
      button.textContent = "刷新";
    }
  }
}
function refreshSections(attempt = 0) {
  if (sectionTimer || !document.querySelector("[data-pending]")) return;
  if (attempt >= 16) {
    if (document.getElementById("slow-panel")) return;
    const hint = document.createElement("div");
    hint.id = "slow-panel";
    hint.className = "alert";
    hint.textContent = "部分数据仍未返回，已保留可用内容。";
    const retry = document.createElement("button");
    retry.className = "btn";
    retry.textContent = "重新加载";
    retry.onclick = () => { hint.remove(); refreshSections(); };
    hint.append(retry);
    document.querySelector("main").prepend(hint);
    return;
  }
  // 首批本地统计通常在一秒内完成，随后放缓以免慢源期间反复渲染。
  const delay = attempt < 5 ? 160 + 20*attempt : Math.min(400 * (attempt - 4), 3200);
  sectionTimer = setTimeout(async () => {
    if (document.hidden) {
      sectionTimer = null;
      document.addEventListener("visibilitychange", () => refreshSections(attempt), {once:true});
      return;
    }
    const ok = await readSections(false);
    sectionTimer = null;
    if (!document.querySelector("[data-pending]")) document.getElementById("slow-panel")?.remove();
    else refreshSections(attempt + (ok === false ? 4 : 1));
  }, delay);
}
refreshSections();
if (fragments) {
  async function syncHome(manual=false) {
    if (document.hidden || updatingSections) return;
    const ok = await readSections(true);
    if (!ok && manual) showToast("首页更新失败，已保留上次数据。", false);
    if (ok) {
      document.getElementById("slow-panel")?.remove();
      refreshSections();
    }
  }
  fragments.addEventListener("click", e=>{if(e.target.closest("#home-refresh")) syncHome(true);});
  document.addEventListener("visibilitychange", ()=>syncHome());
  setInterval(()=>{
    const parts = Object.fromEntries(new Intl.DateTimeFormat("en-GB",{timeZone:"Asia/Shanghai",
      weekday:"short",hour:"2-digit",minute:"2-digit",hourCycle:"h23"}).formatToParts().map(p=>[p.type,p.value]));
    const time = Number(parts.hour)*100+Number(parts.minute);
    if (parts.weekday !== "Sun" && parts.weekday !== "Sat" && ((time>=915 && time<=1140)||(time>=1255 && time<=1525))) syncHome();
  },30000);
}

// 提交类操作（分析/回填等）耗时可达几十秒：立即禁用按钮并显示处理中，避免重复点击与"没反应"的错觉
document.addEventListener("submit", (e) => {
  if (e.defaultPrevented) return;
  const btn = e.submitter || e.target.querySelector("button:not([type]), button[type=submit]");
  if (btn && !btn.disabled && !btn.name && !btn.hasAttribute("formaction")) {
    btn.disabled = true;
    btn.textContent = "处理中…";
  }
});
// —— dirty-form 保护：正在输入（任一输入框有焦点或已改过未提交）时，推迟一切刷新类动作
//（toast/插条先排队，失焦或提交后补放），填表过程不再被打断（DECISION-4）
let formDirty = false;
let pendingSince = 0;  // 最早一条排队通知的入队时间；0 = 无积压
const pendingFlush = [];
function focusInInput() {
  const el = document.activeElement;
  return !!(el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT"));
}
function inputBusy() {
  return focusInInput() || formDirty;  // 轮询推迟要同时看焦点与 dirty
}
document.addEventListener("input", (e) => {
  // 复选框（批量分析勾选）不算"填表中"——勾选不该扣住后台完成通知（DECISION-11）
  if (e.target.id !== "ticker" && e.target.matches && e.target.matches("input:not([type=checkbox]), textarea, select")) formDirty = true;
});
document.addEventListener("submit", () => { formDirty = false; runPending(); });
// 重置也是出路：reset 按钮清空表单即解除排队
document.addEventListener("reset", () => { formDirty = false; runPending(); });
document.addEventListener("focusout", () => setTimeout(() => {
  if (focusInInput()) return;  // 焦点只是挪到另一个输入框：不动（只看焦点，不得被 dirty 挡住）
  // 焦点已离开表单：无未提交改动则解除保护；排队通知照常补放
  if (formDirty && !hasUnsubmittedValues()) formDirty = false;  // 填一半又清空/放弃：不再扣住通知
  runPending();
}, 0));
function hasUnsubmittedValues() {
  for (const el of document.querySelectorAll("input, textarea")) {
    if (el.id === "ticker" || ["submit", "button", "reset", "hidden", "checkbox", "radio"].includes(el.type)) continue;
    if ((el.value || "") !== (el.defaultValue || "")) return true;
  }
  return false;
}
function whenIdle(fn) {
  if (inputBusy()) {
    pendingFlush.push(fn);
    if (!pendingSince) pendingSince = Date.now();
    updatePendingHint();
    // 兜底（批次一 L4-5 挂账）：积压 >3 条或扣住 >60s 强制放行，别让"保护填表"变成"吞通知"
    if (pendingFlush.length > 3 || Date.now() - pendingSince > 60000) runPending();
  } else {
    fn();
  }
}
function runPending() {
  while (pendingFlush.length) { try { pendingFlush.shift()(); } catch (e) {} }
  pendingSince = 0;
  updatePendingHint();
}
// —— toast：后台任务完成/失败顶部提示，自动消失（9 秒），多条堆叠逐条展示不覆盖；
// 悬停暂停自动消失，移开后停留 4 秒再收（批次三挂账：失败清单需要时间看）
function jobTitle(job) {
  return job.name.startsWith("ai-repair:") ? "AI 字段修复" : job.name;
}

function addQualityLink(box, job) {
  const research = /^AI 深度研判 #([1-9][0-9]*)$/.exec(job?.name || "");
  if (research || Number.isSafeInteger(job?.depth_id)) {
    const link = document.createElement("a");
    link.href = "/analysis/" + (research ? research[1] : job.depth_id) + "#deep-research";
    link.textContent = "查看研判详情 →";
    box.append("　", link);
    return;
  }
  const symbol = /^(?:analyze|bottom-analyze):([0-9]{6})$/.exec(job?.name || "")?.[1];
  const repair = /^ai-repair:([a-f0-9]{32})$/.exec(job?.name || "")?.[1];
  const draft = /^[a-f0-9]{32}$/.test(job?.draft_key || "") ? job.draft_key : null;
  const quality = /^[a-f0-9]{32}$/.test(job?.quality_key || "") ? job.quality_key : null;
  if (job?.quality === "partial") {
    const link = document.createElement("a");
    link.href = Number.isSafeInteger(job.analysis_id) ? "/analysis/" + job.analysis_id + "#fund-evidence" : "/ai/quality" + (symbol ? "?q=" + symbol : "");
    link.textContent = "查看资金核对详情 →";
    box.append("　", link);
    return;
  }
  if (!repair && !draft && (!symbol || job.status !== "error")) return;
  const link = document.createElement("a");
  const record = repair || draft || quality;
  link.href = "/ai/quality" + (record ? "/" + record : "?q=" + symbol);
  link.textContent = repair ? "查看修复记录 →" : draft ? "查看研究资料与缺口 →" :
    quality ? "查看本次核验详情 →" : "查看该股分析质量 →";
  box.append("　", link);
}

function showToast(text, ok, job = null) {
  const box = document.createElement("div");
  box.className = "toast" + (ok ? "" : " toast-err");
  box.textContent = text;
  addQualityLink(box, job);
  document.getElementById("toasts").appendChild(box);
  let timer = setTimeout(removeBox, 9000);
  function removeBox() { clearTimeout(timer); if (box.parentNode) box.remove(); }
  box.addEventListener("mouseenter", () => clearTimeout(timer));
  box.addEventListener("mouseleave", () => { clearTimeout(timer); timer = setTimeout(removeBox, 4000); });
}
// 通知被填表保护扣住时，在任务条旁给一行小字，让"有通知在等"可见（批次一 L4-5 挂账）
function updatePendingHint() {
  const el = document.getElementById("pending-hint");
  if (!el) return;
  const n = pendingFlush.length;
  if (n && inputBusy()) {
    el.style.display = "";
    el.textContent = "🔔 有 " + n + " 条通知等您离开输入框后显示";
  } else {
    el.style.display = "none";
    el.textContent = "";
  }
}
// 后台任务进度：运行中在提示条原地刷新（结构化进度「3/8 · 当前：谁 · 失败 N」、
// 排队位次「排队中，前面还有 N 个任务」——DECISION-12/13）；完成改 toast 局部提示，
// 失败原因用人话分类（error_kind），批量结束附失败清单，不再说"详情见服务日志"。
let seenDone = null;
let analyzeBusy = null;  // 上一次的分析类任务占用态；变化才动按钮，避免每 4 秒白动 DOM
function escJobs(s) {
  return String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
}
function progressText(j) {
  const p = j.progress;
  if (!p) return "";
  let t = " " + (p.done || 0) + "/" + (p.total || 0);
  if (p.current_label) t += " · 当前：" + p.current_label;
  if (p.skipped) t += " · 跳过 " + p.skipped;  // 行级幂等跳过（当日已分析，DECISION-14）
  if (p.partial) t += " · 资金待核 " + p.partial;
  if (p.failed) t += " · 失败 " + p.failed;
  return t;
}
// 批量/日循环运行中：行内「分析」与「批量分析」按钮置灰防重复（DECISION-11，用既有 jobs 轮询）
function updateAnalyzeBtns(busy) {
  window.analysisBusy = busy;
  document.querySelectorAll("button.js-analyze").forEach(b => {
    b.disabled = busy;
    b.title = busy ? "有分析任务进行中（排队执行），完成后再点" : "";
  });
  if (typeof recalcBatch === "function") recalcBatch();  // 批量按钮计数/置灰状态同步
}
function renderLastRun(lr) {
  let el = document.getElementById("last-run");
  if (!el || !lr) return;
  const fp = JSON.stringify(lr);
  if (el.dataset.fp === fp) return;  // 无变化不重建（失败清单 details 展开态不被打断）
  el.dataset.fp = fp;
  let html = "上次批量/日循环：" + escJobs(lr.name) + " · " + (lr.status === "done" ? "完成" : "失败")
    + " · 成功 " + (lr.done || 0) + "/" + (lr.total || 0)
    + (lr.partial ? " · 资金待核 " + lr.partial : "")
    + (lr.failed ? " · 失败 " + lr.failed : "") + "（" + escJobs(lr.finished_at || "") + "）";
  const fl = Array.isArray(lr.failures) ? lr.failures : [];
  if (fl.length) {
    html += '<details style="margin-top:2px"><summary style="cursor:pointer">失败清单（' + fl.length + '）</summary>'
          + '<ul style="margin:4px 0;padding-left:18px">'
          + fl.map(f => "<li>" + escJobs(f.name || f.symbol) + "：" + escJobs(f.reason || "")
            + (/^[0-9]{6}$/.test(f.symbol) ? ' <a href="/ai/quality?q=' + f.symbol + '">质量记录</a>' : "") + "</li>").join("")
          + "</ul></details>";
  }
  el.innerHTML = html;
}
// 仅更新本次提交的个股任务，避免旧通知覆盖新任务或长时间保留“已提交”。
function updateStockResult(state) {
  const url = new URL(document.URL);
  const id = url.searchParams.get("analysis_job");
  const box = document.getElementById("stock-result");
  if (!id || !box || state.running?.some(j => j.id === id)) return;
  const job = state.recent_done?.find(j => j.id === id && j.name === "analyze:" + location.pathname.split("/").pop());
  url.searchParams.delete("analysis_job");
  history.replaceState(history.state, "", url);
  const panel = document.getElementById("stock-recent");
  if (panel) readSections(false, panel);
  if (!job) return;
  box.hidden = false;
  box.className = job.depth_id && job.depth_queued ? "depth-info" :
    job.status === "done" && job.quality !== "partial" && !job.depth_id ? "alert-ok" : "alert";
  box.textContent = job.status === "done" ? job.result : job.status === "cancelled"
    ? "本次分析已取消" : (job.error_kind || "分析失败，请查看质量记录");
  addQualityLink(box, job);
}

let pollingJobs = false, activeJobs = false;
async function pollJobs() {
  if (document.hidden || pollingJobs) return;
  pollingJobs = true;
  try {
    const res = await fetch("/jobs/status", {signal: AbortSignal.timeout(8000)});
    const s = await res.json();
    activeJobs = !!s.running?.length;
    updateStockResult(s);
    const deepPanel = document.querySelector("[data-deep-pending]");
    if (deepPanel) {
      const job = s.running?.find(j => j.name === deepPanel.dataset.deepPending);
      const label = deepPanel.querySelector(".depth-progress");
      if (!job) readSections(false, deepPanel);
      else if (label) {
        const phase = job.status === "queued" ? "排队中" : (job.stage || "准备中");
        label.textContent = "深度研判 · " + phase + "，完成后自动更新。正式分析已保存。";
      }
    }
    const repairPanel = document.getElementById("ai-detail");
    if (repairPanel?.dataset.repairJob && !s.running?.some(j => j.id === repairPanel.dataset.repairJob)) {
      readSections(false, repairPanel);
    }
    const bar = document.getElementById("jobs-bar");
    if (bar) {
      if (s.running && s.running.length) {
        bar.style.display = "";
        const rows = s.running.map(j => {
          const row = document.createElement("div");
          const title = j.name.startsWith("analyze:") ? "AI 分析" : jobTitle(j);
          row.textContent = "⏳ " + (j.status === "queued"
            ? jobTitle(j) + " · 排队中，前面还有 " + (j.queue_ahead || 0) + " 个任务"
            : title + progressText(j) + (j.stage ? " · " + j.stage : " · 准备中"))
            + (j.elapsed != null ? " · 已用 " + j.elapsed + " 秒" : "")
            + (j.limit ? " · 每股限时 " + j.limit + " 秒 " : " ");
          if (j.cancellable) {
            const button = document.createElement("button");
            button.type = "button";
            button.textContent = j.stopping ? "取消中…" : j.name.startsWith("ai-repair:") ? "取消修复" : "取消分析";
            button.disabled = j.stopping;
            button.onclick = async () => {
              button.disabled = true;
              try {
                const response = await fetch("/jobs/" + j.id + "/cancel", {method:"POST", signal:AbortSignal.timeout(5000)});
                if (!response.ok && response.status !== 409) throw Error();
              } catch { showToast("取消请求失败，请重试", false); }
              pollJobs();
            };
            row.append(button);
          }
          if (j.name.startsWith("ai-repair:")) addQualityLink(row, j);
          return row;
        });
        bar.replaceChildren(...rows);
      } else {
        bar.style.display = "none";
      }
    }
    // 分析类任务（批量/单股/收盘日循环/精选）运行中置灰分析入口（L2C-1：日循环也逐只分析，
    // 与其并发的行内分析会同股冲突，一并纳入置灰）
    const busy = !!(s.running || []).some(j =>
      j.name === "批量分析" || j.name === "收盘日循环" || j.name === "LLM精选"
      || (j.name || "").startsWith("analyze:") || (j.name || "").startsWith("ai-repair:"));
    if (busy !== analyzeBusy) { analyzeBusy = busy; updateAnalyzeBtns(busy); }
    renderLastRun(s.last_run);
    const done = {};
    for (const j of s.recent_done || []) done[j.name + "@" + j.finished] = j;
    if (seenDone === null) { seenDone = done; return; }  // 首次载入只记录，不弹历史任务
    for (const [k, j] of Object.entries(done)) {
      if (seenDone[k]) continue;
      // 组合分析仅由研判自己的完成事件提示研判成功。正式完成保留蓝色状态条。
      if (j.depth_id) {
        if (!j.depth_queued) whenIdle(() => showToast(j.result, false, j));
        continue;
      }
      if (j.status === "cancelled") {
        showToast("已取消 " + jobTitle(j), true, j);
        continue;
      }
      const ok = j.status !== "error";
      let text;
      if (j.quality === "partial") {
        text = j.progress?.partial
          ? jobTitle(j) + " · 成功 " + j.progress.done + " · 资金待核 " + j.progress.partial + " · 失败 " + j.progress.failed
          : "资金待核 · " + (j.result || jobTitle(j));
      } else if (ok) {
        text = "✅ 任务完成: " + jobTitle(j) + (j.result ? " —— " + j.result : "");
        const fl = (j.progress && j.progress.failures) || [];
        if (fl.length) text += "。失败：" + fl.map(f => (f.name || f.symbol) + "（" + f.reason + "）").join("；");
      } else {
        // 失败原因人话分类（DECISION-12），不拼原始异常；服务端日志仍留全量堆栈
        text = "❌ 任务失败: " + jobTitle(j) + " —— " + (j.error_kind || "详见服务日志");
      }
      whenIdle(() => showToast(text, ok && j.quality !== "partial", j));
    }
    seenDone = done;
  } catch (e) { /* 忽略，下轮再试 */ }
  finally { pollingJobs = false; }
}
document.addEventListener("visibilitychange", pollJobs);
async function scheduleJobs() {
  await pollJobs();
  setTimeout(scheduleJobs, activeJobs ? 1000 : 4000);
}
scheduleJobs();
