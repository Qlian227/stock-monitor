// 任务状态改变时只显示可点击提示，避免覆盖正在填写的持仓计划或费用授权。
(() => {
  const notice = document.getElementById("intel-update");
  if (!notice) return;
  let running = false;
  const check = async () => {
    if (running || document.hidden || !notice.hidden) return;
    running = true;
    try {
      const response = await fetch("/intel/status?symbol=" + encodeURIComponent(notice.dataset.symbol),
                                   {cache: "no-store", signal: AbortSignal.timeout(8000)});
      if (!response.ok) return;
      const state = await response.json();
      const done = state.status && state.status !== "核对中" &&
                   (notice.dataset.status === "核对中" || state.last_try !== notice.dataset.last);
      if (done || state.latest > Number(notice.dataset.latest)) {
        notice.textContent = done ? "资料核对结束，点击刷新查看结果" : "有新的站内提醒，点击刷新查看";
        notice.hidden = false;
      }
    } catch {
      // 断线不改变上一次成功展示的状态。
    } finally {
      running = false;
    }
  };
  notice.addEventListener("click", () => location.reload());
  document.addEventListener("visibilitychange", check);
  setInterval(check, notice.dataset.status === "核对中" ? 5000 : 30000);
})();
