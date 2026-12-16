const root = document.querySelector("[data-watch]");
const $ = id => document.getElementById(id);
const watched = new Set(JSON.parse(root.dataset.watch));
const escape = value => String(value ?? "").replace(/[&<>"']/g, c =>
  ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"}[c]));
const tone = n => n > 0 ? "up" : n < 0 ? "down" : "";
const pct = n => Number.isFinite(n) ? (n > 0 ? "+" : "") + n.toFixed(2) + "%" : "—";
const empty = message => `<div class="r-empty">${escape(message)}</div>`;
const watch = s => `<button class="btn" data-add="${escape(s)}" ${watched.has(s) ? "disabled" : ""}>${watched.has(s) ? "已自选" : "+ 自选"}</button>`;
const stockLink = r => `<a class="r-stock" href="/stock/${encodeURIComponent(r.symbol)}">${escape(r.name)}</a>`;
const params = new URLSearchParams(location.search);

async function request(url, options = {}) {
  let response, data;
  try {
    response = await fetch(url, {signal:AbortSignal.timeout(25000), ...options});
    data = await response.json();
  } catch (error) {
    throw Error(error.name === "TimeoutError" ? "请求超时，其他区域仍可查看" : "未收到有效数据，请检查本地服务");
  }
  if (!response.ok) throw Error(data.error || "请求失败，请重新选择条件");
  return data;
}
function failed(el, message, retry) {
  el.innerHTML = `<div class="r-empty">${escape(message)}
    <div class="r-actions"><button class="btn">重新获取</button><a class="btn" href="/settings">查看数据状态</a></div></div>`;
  el.querySelector("button").onclick = retry;
}
function pressed(group, key, value) {
  for (const btn of group.querySelectorAll("button")) btn.setAttribute("aria-pressed", btn.dataset[key] === value);
}
root.addEventListener("click", async event => {
  const button = event.target.closest("[data-add]");
  if (!button) return;
  const symbol = button.dataset.add;
  button.disabled = true;
  button.textContent = "添加中";
  $("watchError").hidden = true;
  try {
    await request("/watchlist/add", {method:"POST", headers:{Accept:"application/json"}, body:new URLSearchParams({symbol})});
    watched.add(symbol);
    for (const btn of root.querySelectorAll("[data-add]")) {
      if (btn.dataset.add === symbol) {btn.disabled = true; btn.textContent = "已自选";}
    }
  } catch (error) {
    button.disabled = false;
    button.textContent = "重试添加";
    $("watchError").textContent = error.message;
    $("watchError").hidden = false;
  }
});

export {root, $, escape, tone, pct, empty, watch, stockLink, params, request, failed, pressed};
