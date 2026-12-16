import {root, $, request} from "./opportunities_shared.js";

// 各风格的当前页已经在文档中。保持浏览器地址、排序和表单所指向的风格一致。
root.addEventListener("click", event => {
  const tab = event.target.closest("[data-style]");
  if (!tab || event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  for (const link of root.querySelectorAll("[data-style]")) {
    if (link === tab) link.setAttribute("aria-current", "true");
    else link.removeAttribute("aria-current");
  }
  for (const panel of root.querySelectorAll("[data-panel]")) panel.hidden = panel.dataset.panel !== tab.dataset.style;
  $("scan-filter").elements.style.value = tab.dataset.style;
  history.replaceState(null, "", tab.href);
  const model = root.querySelector("#scan-model form");
  if (model) model.action = "/scan/analyze" + location.search;
});
root.addEventListener("change", event => {
  if (event.target.matches("#scan-filter select")) event.target.form.requestSubmit();
});
root.addEventListener("submit", event => {
  const form = event.target;
  if (!form.matches("#scan-model form")) return;
  const count = event.submitter?.value;
  if (!count || form.dataset.sent || !confirm(
    "将按全市场默认排名轮流选取最多 " + count + " 只股票，发送资料给模型服务并写入决策记录。可能产生费用，继续吗？"
  )) {
    event.preventDefault();
    return;
  }
  form.dataset.sent = "1";
  event.submitter.textContent = "提交中…";
});

// 股票快照先到时只补板块链接，避免重新渲染表格打断用户操作。
async function resolveIndustries() {
  if (!root.querySelector("[data-boards-pending]")) return;
  try {
    const {rows} = await request("/research/directions?compact=true");
    const codes = new Map(rows.filter(b => b.kind === "industry").map(b => [b.name, b.code]));
    for (const el of root.querySelectorAll(".unlinked")) {
      const code = codes.get(el.textContent);
      if (!code) continue;
      const link = document.createElement("a");
      link.href = "/research?board=" + encodeURIComponent(code);
      link.textContent = el.textContent;
      el.replaceWith(link);
    }
  } catch {
    // 板块行情不可用时继续显示快照里的行业名称。
  }
}
if ($("scan-results").hasAttribute("data-pending")) {
  const observer = new MutationObserver(() => {
    if ($("scan-results").hasAttribute("data-pending")) return;
    observer.disconnect();
    resolveIndustries();
  });
  observer.observe(root, {childList:true});
} else resolveIndustries();
