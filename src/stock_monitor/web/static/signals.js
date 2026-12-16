// 后台首次计算完成时页面局部替换，统一在父级处理键盘、触屏和鼠标。
for (const event of ["pointerover","focusin","click"]) {
  document.addEventListener(event, e=>{
    const bar=e.target.closest(".sg-plot button");
    if(!bar) return;
    document.querySelector(".sg-plot [aria-pressed]")?.removeAttribute("aria-pressed");
    bar.setAttribute("aria-pressed","true");
    document.getElementById("sg-readout").textContent=bar.dataset.stat;
  });
}
