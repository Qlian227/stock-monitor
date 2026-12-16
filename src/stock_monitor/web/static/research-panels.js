// 量化与条件复核只读本地数据，独立于报价与首屏。失败时保留其余面板。
for (const section of document.querySelectorAll("[data-research-url]")) {
  async function loadPanel() {
    section.setAttribute("aria-busy", "true");
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 12000);
    try {
      const response = await fetch(section.dataset.researchUrl, {signal: controller.signal});
      if (!response.ok) throw new Error("unavailable");
      const html = await response.text();
      section.innerHTML = html;
      section.hidden = !html.trim();
    } catch {
      const retry = document.createElement("button");
      retry.type = "button";
      retry.className = "btn";
      retry.textContent = "重新加载";
      retry.onclick = () => { retry.disabled = true; loadPanel(); };
      section.replaceChildren("本地研究数据暂不可用　", retry);
    } finally {
      clearTimeout(timeout);
      section.removeAttribute("aria-busy");
    }
  }
  loadPanel();
}
