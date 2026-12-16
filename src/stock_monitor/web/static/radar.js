// 保留正在核查的证据和输入状态，后台只读本地数据。
async function refreshRadar() {
  const board = document.getElementById("radar-board");
  if (document.hidden || !board || board.matches("[data-pending]") ||
      board.contains(document.activeElement) || board.querySelector("details[open]")) return;
  try {
    const response = await fetch(location.href, {signal: AbortSignal.timeout(8000)});
    if (!response.ok) throw Error();
    const next = new DOMParser().parseFromString(await response.text(),"text/html").getElementById("radar-board");
    if (!next || next.matches("[data-pending]")) return;
    if (!board.contains(document.activeElement) && !board.querySelector("details[open]")) board.replaceWith(next);
  } catch {
    const status = board.querySelector(".rd-status");
    if (status) {
      status.className = "rd-status stale";
      status.textContent = "刷新失败 · 上次记录";
    }
  }
}
setInterval(refreshRadar, 60000);
document.addEventListener("visibilitychange", refreshRadar);
