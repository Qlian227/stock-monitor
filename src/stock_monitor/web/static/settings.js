let refreshing=false;
async function refreshSources() {
  if(document.hidden||refreshing) return;
  refreshing=true;
  try {
    const r=await fetch("/settings/sources",{signal:AbortSignal.timeout(5000)});
    const next=new DOMParser().parseFromString(await r.text(),"text/html").getElementById("source-status");
    if(next) document.getElementById("source-status").replaceWith(next);
  } finally {refreshing=false;}
}
setTimeout(refreshSources,1200);
setInterval(()=>{if (document.getElementById("source-status").dataset.sync==="yes") refreshSources();},4500);
document.addEventListener("visibilitychange",refreshSources);
