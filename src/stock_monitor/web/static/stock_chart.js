// 整条记录按时间升序。均线先用全部已知历史计算，切换可见区间不改指标。
export function renderChart(bars, source) {
  const canvas = document.getElementById("stock-chart"), ctx = canvas.getContext("2d");
  const legend = document.getElementById("chart-legend"), area = document.getElementById("chart-area");
  const colors = {5:"#c17704", 20:"#345ad3", 60:"#9344bb"};
  const periods = [5,20,60], priceDigits = bars.at(-1).close < 10 ? 3 : 2;
  const sma = {};
  for (const n of periods) {
    let sum = 0;
    sma[n] = bars.map((bar,i) => {
      sum += bar.close - (i < n ? 0 : bars[i-n].close);
      return i + 1 < n ? null : sum/n;
    });
  }
  let range = 60, selected = null, frame, chart;
  const btns = document.querySelectorAll(".ranges button");
  const number = price => price == null ? "—" : price.toFixed(priceDigits);
  const volume = hands => hands >= 10000 ? (hands/10000).toFixed(2)+" 万手" : Math.round(hands).toLocaleString()+" 手";
  area.hidden = false;
  function describe(i) {
    const b = bars[i];
    const fragment = document.createDocumentFragment();
    function cell(text, color) {
      const span = document.createElement("span");
      span.textContent = text;
      if (color) span.style.color = color;
      fragment.append(span);
    }
    cell(b.date);
    for (const [title,key] of [["开","open"],["高","high"],["低","low"],["收","close"]]) cell(title+" "+number(b[key]));
    const pct = i ? (b.close/bars[i-1].close - 1)*100 : null;
    if (pct != null) cell((pct>0?"+":"")+pct.toFixed(2)+"%",pct>0?"var(--up)":pct<0?"var(--down)":null);
    fragment.append(document.createElement("br"));
    for (const n of periods) cell("MA"+n+" "+number(sma[n][i]),colors[n]);
    cell("量 "+volume(b.volume));
    legend.replaceChildren(fragment);
  }
  const stroke = (x0,y0,x1,y1,color) => {
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.moveTo(x0,y0);
    ctx.lineTo(x1,y1);
    ctx.stroke();
  };
  function draw() {
    const w=canvas.clientWidth, h=canvas.clientHeight;
    if (!w || !h) return;
    const ratio=window.devicePixelRatio||1;
    canvas.width=Math.round(w*ratio);
    canvas.height=Math.round(h*ratio);
    ctx.scale(ratio,ratio);
    ctx.font='11px -apple-system, "PingFang SC", sans-serif';
    const start=Math.max(0,bars.length-range), visible=bars.slice(start);
    const left=4, right=w-58, top=14, base=Math.round(h*0.68), volTop=base+20, bottom=h-28;
    const step=(right-left)/visible.length, x=i=>left+(i-start+.5)*step;
    const prices=periods.flatMap(n=>sma[n].slice(start).filter(v=>v!=null));
    const high=Math.max(...visible.map(b=>b.high),...prices), low=Math.min(...visible.map(b=>b.low),...prices);
    const pad=Math.max((high-low)*0.045,high*0.001);
    const y=p=>base-(p-low+pad)/(high-low+2*pad)*(base-top);
    const volMax=Math.max(...visible.map(b=>b.volume),1);
    chart={step,start,left,right};
    ctx.fillStyle="#647289"; ctx.textAlign="left";
    for(let i=0;i<=4;i++){
      const tick=top+(base-top)*i/4;
      stroke(left,tick,right,tick,"#e5eaf1");
      ctx.fillText(number(high+pad-i/4*(high-low+pad*2)),right+7,tick+4);
    }
    stroke(left,volTop,right,volTop,"#edf1f6");
    stroke(left,bottom,right,bottom,"#e5eaf1");
    ctx.fillText("成交量",right+7,volTop+10);
    const body=Math.max(1,step*0.65);
    for(let i=start; i<bars.length; i++){
      const b=bars[i], cx=x(i), c=b.close>b.open?"#d53c4c":b.close<b.open?"#0c9566":"#7c8da5";
      stroke(cx,y(b.high),cx,y(b.low),c);
      ctx.fillStyle=c;
      ctx.fillRect(cx-body/2,Math.min(y(b.open),y(b.close)),body,Math.max(1,Math.abs(y(b.open)-y(b.close))));
      ctx.globalAlpha=.74;
      const vh=b.volume/volMax*(bottom-volTop);
      ctx.fillRect(cx-body/2,bottom-vh,body,vh);
      ctx.globalAlpha=1;
    }
    for (const n of periods) {
      ctx.strokeStyle=colors[n]; ctx.lineWidth=1.35;
      ctx.beginPath();
      for(let i=start;i<bars.length;i++) if(sma[n][i]!=null) ctx.lineTo(x(i),y(sma[n][i]));
      ctx.stroke();
    }
    ctx.lineWidth=1;
    const ticks=Math.max(2,Math.min(visible.length,Math.floor((right-left)/78)));
    ctx.fillStyle="#647289";
    for (let j=0;j<ticks;j++) {
      const i=start+Math.round((visible.length-1)*j/(ticks-1));
      ctx.textAlign=j===0?"left":j===ticks-1?"right":"center";
      ctx.fillText(bars[i].date.slice(5),x(i),h-7);
    }
    if (selected != null) {
      ctx.setLineDash([4,3]);
      const cy=y(bars[selected].close);
      stroke(x(selected),top,x(selected),bottom,"#6a7b94");
      stroke(left,cy,right,cy,"#6a7b94");
      ctx.setLineDash([]);
      ctx.fillStyle="#273c60"; ctx.fillRect(right,cy-9,58,18);
      ctx.textAlign="left";ctx.fillStyle="#fff";
      ctx.fillText(number(bars[selected].close),right+6,cy+4);
    }
    describe(selected ?? bars.length-1);
  }
  const queue = () => { cancelAnimationFrame(frame); frame=requestAnimationFrame(draw); };
  function setRange(n) {
    range=n;
    selected=null;
    for(const btn of btns) {
      const size=Number(btn.dataset.days);
      btn.disabled = size>20 && bars.length <= (size===120?60:20);
      btn.setAttribute("aria-pressed",String(size===n));
    }
    document.getElementById("chart-source").textContent=source+" · "+bars.at(0).date+" 至 "+bars.at(-1).date+" · 显示 "+Math.min(n,bars.length)+" 根";
    queue();
  }
  for(const btn of btns) btn.onclick=()=>setRange(Number(btn.dataset.days));
  setRange(bars.length>20?60:20);
  canvas.onpointermove=canvas.onpointerdown=e=>{
    if(!chart) return;
    const pos=e.clientX-canvas.getBoundingClientRect().left;
    const i=Math.min(bars.length-1,Math.max(chart.start,chart.start+Math.floor((pos-chart.left)/chart.step)));
    if(selected!==i){ selected=i; queue(); }
  };
  canvas.onpointerleave=e=>{if(e.pointerType==="mouse"){selected=null;queue();}};
  canvas.onkeydown=e=>{
    if(!chart || !["ArrowLeft","ArrowRight","Escape"].includes(e.key)) return;
    e.preventDefault();
    selected=e.key==="Escape"?null:Math.max(chart.start,Math.min(bars.length-1,(selected ?? bars.length-1)+(e.key==="ArrowLeft"?-1:1)));
    queue();
  };
  new ResizeObserver(queue).observe(canvas);
  const details=document.getElementById("stock-bars");
  details.addEventListener("toggle",()=>{
    const body=details.querySelector("tbody");
    if(!details.open||body.children.length) return;
    for(const b of [...bars].reverse()){
      const row=body.insertRow();
      for(const v of [b.date,number(b.open),number(b.high),number(b.low),number(b.close),Math.round(b.volume).toLocaleString()]) row.insertCell().textContent=v;
    }
  });
}
