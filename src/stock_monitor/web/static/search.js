(() => {
  const box = document.getElementById("ticker"), menu = document.getElementById("matches");
  let timeout, active = -1, request;
  const close = () => {
    clearTimeout(timeout);
    request?.abort();
    menu.hidden = true;
    box.setAttribute("aria-expanded", "false");
    box.removeAttribute("aria-activedescendant");
    active = -1;
  };
  const select = i => {
    const rows = menu.querySelectorAll("a");
    if (!rows.length) return;
    active = (i + rows.length) % rows.length;
    rows.forEach((row,j) => row.setAttribute("aria-selected", String(active === j)));
    box.setAttribute("aria-activedescendant", rows[active].id);
    rows[active].scrollIntoView({block:"nearest"});
  };
  const display = (rows, message) => {
    menu.replaceChildren();
    rows.forEach((row, i) => {
      const a = document.createElement("a");
      a.id = "match-" + i;
      a.href = "/stock/" + row.symbol;
      a.role = "option";
      a.tabIndex = -1;
      const name = document.createElement("b"), code = document.createElement("span"), sector = document.createElement("span");
      name.textContent = row.name;
      code.textContent = row.symbol;
      code.className = "mono";
      sector.textContent = (row.watching ? "自选 · " : "") + row.industry;
      a.append(code, name, sector);
      a.onmouseenter = () => select(i);
      menu.append(a);
    });
    if (!rows.length) {
      const p = document.createElement("p");
      p.textContent = message;
      menu.append(p);
    }
    menu.hidden = false;
    box.setAttribute("aria-expanded", "true");
    select(0);
  };
  const find = async (jump = false, n = 0) => {
    close();
    const q = box.value.trim();
    if (!q) return;
    if (jump && /^(sh|sz|bj)?\d{6}$/i.test(q)) {
      location.assign("/stock/" + q.slice(-6)); return;
    }
    request = new AbortController();
    const signal = request.signal;
    try {
      const res = await fetch("/symbols?q=" + encodeURIComponent(q), {signal});
      const data = await res.json();
      if (signal.aborted || box.value.trim() !== q) return;
      if (!res.ok) throw Error();
      if (jump && data.rows.length) return location.assign("/stock/" + data.rows[0].symbol);
      display(data.rows, res.status === 202 ? "正在加载本地目录…" : "暂无匹配。ETF 可输入六位代码后回车。");
      if (res.status === 202 && n < 4) timeout = setTimeout(() => find(jump, n+1), 500 * (n+1));
    } catch {
      if (!signal.aborted) display([], "查找暂时不可用，六位代码可直接回车。");
    }
  };
  box.oninput = e => {
    close();
    if (!e.isComposing && box.value.trim()) timeout = setTimeout(() => find(), 30);
  };
  box.oncompositionend = () => { close(); timeout = setTimeout(() => find(), 30); };
  box.onfocus = () => { if (box.value) find(); };
  box.onkeydown = e => {
    if (e.isComposing) return;
    if (e.key === "Escape") { close(); box.blur(); }
    if (e.key === "Enter") {
      e.preventDefault();
      if (active >= 0) menu.querySelectorAll("a")[active].click();
      else find(true);
    }
    if (["ArrowUp","ArrowDown"].includes(e.key) && !menu.hidden) {
      e.preventDefault();
      select(active + (e.key === "ArrowUp" ? -1 : 1));
    }
  };
  document.addEventListener("keydown", e => {
    if (e.key !== "/" || e.ctrlKey || e.altKey || e.metaKey || e.target.matches("input,textarea,select,[contenteditable]")) return;
    e.preventDefault();
    box.focus(); box.select();
  });
  document.addEventListener("pointerdown", e => { if (!e.target.closest("#quick")) close(); });
  document.addEventListener("focusin", e => { if (!e.target.closest("#quick")) close(); });
})();
