"""Optional, strictly opt-in, stdlib-only local Graph & Memory Explorer UI.

Inspired by Keutonim/Synapse (MIT, ``ui/server.py``), running directly over the
single SQLite database with zero external dependencies, zero CDN requests, and
strictly read-only GET endpoints on loopback (``127.0.0.1``).

Never auto-starts and never launches a browser window. Invoke explicitly via::

    conv-rag ui --port 8321
"""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse

from conv_rag.config import RagConfig
from conv_rag.gbrain import GBrainStore
from conv_rag.store import ConversationRagStore

_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>gbrain + Conversation RAG Explorer</title>
<style>
:root{--bg:#0b1020;--panel:#11192c;--card:#0e1526;--line:#253352;--txt:#e8eef8;--muted:#90a2bd;--accent:#5eead4;--blue:#38bdf8;--amber:#fbbf24;--rose:#fb7185}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--txt);font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;height:100vh;overflow:hidden}
header{display:flex;align-items:center;gap:10px;padding:10px 14px;border-bottom:1px solid var(--line);background:#0d1424}
h1{font-size:13px;letter-spacing:.07em;margin:0;text-transform:uppercase;color:var(--accent);white-space:nowrap}
input{background:var(--card);border:1px solid var(--line);color:var(--txt);padding:7px 11px;border-radius:8px;flex:1;max-width:440px;font-family:inherit;font-size:12px}
button{background:#1c2944;color:var(--txt);border:1px solid var(--line);border-radius:8px;padding:7px 12px;cursor:pointer;font-family:inherit;font-size:12px}
button:hover{border-color:var(--accent)}
.pill{padding:3px 8px;border-radius:999px;background:#162038;border:1px solid var(--line);color:var(--muted);font-size:10px;white-space:nowrap}
main{display:grid;grid-template-columns:minmax(0,1fr) 400px;height:calc(100vh - 51px)}
#stage{position:relative;overflow:hidden}
canvas{width:100%;height:100%;display:block;cursor:grab}
canvas:active{cursor:grabbing}
aside{border-left:1px solid var(--line);background:var(--panel);padding:12px;overflow:auto;display:flex;flex-direction:column;gap:10px}
section{padding:10px 12px;border:1px solid var(--line);border-radius:10px;background:var(--card)}
h2{font-size:11px;text-transform:uppercase;color:var(--muted);margin:0 0 8px;letter-spacing:.07em}
.item{padding:7px 8px;margin:0 0 6px;border-left:2px solid var(--blue);background:#121c33;border-radius:4px;font-size:11px;line-height:1.45}
.item.hist{border-left-color:var(--amber);opacity:.85}
.meta{color:var(--muted);font-size:10px;margin-bottom:3px}
.empty{color:var(--muted);font-size:11px}
#legend{position:absolute;left:12px;bottom:12px;display:flex;gap:6px;flex-wrap:wrap;pointer-events:none}
</style>
</head>
<body>
<header>
  <h1>gbrain + RAG Explorer</h1>
  <input id="q" placeholder="Hybrid search living facts &amp; past sessions..." />
  <button id="btnSearch">Search</button>
  <button id="btnReset">Reset View</button>
  <span class="pill" id="statPill">loading...</span>
  <span class="pill">127.0.0.1 read-only</span>
</header>
<main>
  <div id="stage">
    <canvas id="cv"></canvas>
    <div id="legend"></div>
  </div>
  <aside>
    <section><h2>Selected Entity Card</h2><div id="ent" class="empty">Click any node in the graph to inspect facts, links, and history.</div></section>
    <section><h2>Above-the-Line Facts (Search)</h2><div id="facts" class="empty">Enter a query above.</div></section>
    <section><h2>Below-the-Line RAG Excerpts</h2><div id="rag" class="empty">Enter a query above.</div></section>
  </aside>
</main>
<script>
const COLORS={project:'#38bdf8',service:'#5eead4',hardware:'#fbbf24',architecture:'#a78bfa',repo:'#60a5fa',person:'#f472b6',preference:'#fb7185',topic:'#94a3b8'};
const cv=document.getElementById('cv'),ctx=cv.getContext('2d');
let nodes=[],edges=[],nodeMap=new Map(),selected=null,drag=null,pan={x:0,y:0},zoom=1;
function resize(){cv.width=cv.clientWidth;cv.height=cv.clientHeight}
window.addEventListener('resize',resize);resize();
function el(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e}
async function getJson(u){const r=await fetch(u);if(!r.ok)throw new Error('HTTP '+r.status);return r.json()}

async function loadGraph(){
  const [g,st]=await Promise.all([getJson('/api/graph'),getJson('/api/stats')]);
  const cx=cv.width/2,cy=cv.height/2,rad=Math.min(cx,cy)*0.55;
  nodes=(g.nodes||[]).map((n,i)=>{
    const ang=(2*Math.PI*i)/Math.max(1,(g.nodes||[]).length);
    return {...n,x:cx+Math.cos(ang)*rad,y:cy+Math.sin(ang)*rad,vx:0,vy:0,r:14+Math.min(14,(n.active_facts||0)*1.6)};
  });
  nodeMap=new Map(nodes.map(n=>[n.entity,n]));
  edges=g.edges||[];
  const gs=st.gbrain||{},rs=st.rag||{};
  document.getElementById('statPill').textContent=`${gs.entities||0} entities · ${gs.active_facts||0} facts · ${rs.chunks_total||0} chunks`;
  const leg=document.getElementById('legend');leg.textContent='';
  const types=[...new Set(nodes.map(n=>n.entity_type||'project'))];
  for(const t of types){const p=el('span','pill',t);p.style.borderColor=COLORS[t]||'#38bdf8';leg.appendChild(p)}
}

function tick(){
  const cx=cv.width/2,cy=cv.height/2;
  for(let i=0;i<nodes.length;i++){
    const a=nodes[i];
    if(a===drag)continue;
    a.vx+=(cx-a.x)*0.0005;a.vy+=(cy-a.y)*0.0005;
    for(let j=i+1;j<nodes.length;j++){
      const b=nodes[j],dx=b.x-a.x,dy=b.y-a.y,d2=dx*dx+dy*dy+1,d=Math.sqrt(d2);
      if(d<220){const f=650/d2;const fx=dx/d*f,fy=dy/d*f;a.vx-=fx;a.vy-=fy;if(b!==drag){b.vx+=fx;b.vy+=fy}}
    }
  }
  for(const e of edges){
    const a=nodeMap.get(e.source_entity),b=nodeMap.get(e.target_entity);
    if(!a||!b)continue;
    const dx=b.x-a.x,dy=b.y-a.y,d=Math.sqrt(dx*dx+dy*dy)||1,f=(d-135)*0.0018;
    if(a!==drag){a.vx+=dx/d*f;a.vy+=dy/d*f}
    if(b!==drag){b.vx-=dx/d*f;b.vy-=dy/d*f}
  }
  for(const n of nodes){if(n===drag)continue;n.vx*=0.86;n.vy*=0.86;n.x+=n.vx;n.y+=n.vy}
  draw();requestAnimationFrame(tick);
}

function draw(){
  ctx.clearRect(0,0,cv.width,cv.height);
  ctx.save();ctx.translate(pan.x,pan.y);ctx.scale(zoom,zoom);
  for(const e of edges){
    const a=nodeMap.get(e.source_entity),b=nodeMap.get(e.target_entity);
    if(!a||!b)continue;
    ctx.strokeStyle='#33476b';ctx.lineWidth=1.3;
    ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke();
    ctx.fillStyle='#7c93b8';ctx.font='10px monospace';
    ctx.fillText(e.relationship,(a.x+b.x)/2+4,(a.y+b.y)/2-4);
  }
  for(const n of nodes){
    const col=COLORS[n.entity_type]||'#38bdf8';
    ctx.fillStyle=col;ctx.beginPath();ctx.arc(n.x,n.y,n.r,0,Math.PI*2);ctx.fill();
    if(n===selected){ctx.strokeStyle='#ffffff';ctx.lineWidth=2.5;ctx.stroke()}
    ctx.fillStyle='#e8eef8';ctx.font='11px monospace';
    ctx.fillText(n.display_name||n.entity,n.x+n.r+6,n.y+4);
  }
  ctx.restore();
}

function toWorld(ev){const r=cv.getBoundingClientRect();return{x:(ev.clientX-r.left-pan.x)/zoom,y:(ev.clientY-r.top-pan.y)/zoom}}
function hitNode(w){for(let i=nodes.length-1;i>=0;i--){const n=nodes[i];if(Math.hypot(w.x-n.x,w.y-n.y)<=n.r+4)return n}return null}

async function inspectEntity(slug){
  const box=document.getElementById('ent');box.textContent='Loading...';
  const d=await getJson('/api/entity?name='+encodeURIComponent(slug)+'&history=1');
  box.textContent='';
  box.appendChild(el('div','meta',`${d.display_name} (${d.entity}) · ${d.entity_type} · ${d.status}`));
  if(d.summary)box.appendChild(el('div','item',d.summary));
  for(const f of (d.facts_above_the_line||[])){
    const it=el('div','item');
    it.appendChild(el('div','meta',`[${f.key}] ${f.category} · ${f.trust_tier} · ${f.date||''}`));
    it.appendChild(el('div','',f.content));
    box.appendChild(it);
  }
  for(const h of (d.history_below_the_line||[]).slice(0,5)){
    const it=el('div','item hist');
    it.appendChild(el('div','meta',`HISTORY [${h.key}] ${h.reason} · ${(h.valid_to||'').slice(0,10)}`));
    it.appendChild(el('div','',h.content));
    box.appendChild(it);
  }
}

async function doSearch(){
  const q=document.getElementById('q').value.trim();if(!q)return;
  const fbox=document.getElementById('facts'),rbox=document.getElementById('rag');
  fbox.textContent='Searching...';rbox.textContent='Searching...';
  const d=await getJson('/api/search?q='+encodeURIComponent(q)+'&limit=8');
  fbox.textContent='';rbox.textContent='';
  if(!(d.facts||[]).length)fbox.appendChild(el('div','empty','No living facts matched.'));
  for(const f of (d.facts||[])){
    const it=el('div','item');
    it.appendChild(el('div','meta',`${f.display_name}.${f.key} · ${f.category} · score=${Number(f.score||0).toFixed(4)}`));
    it.appendChild(el('div','',f.content));
    fbox.appendChild(it);
  }
  if(!(d.rag||[]).length)rbox.appendChild(el('div','empty','No conversation excerpts matched.'));
  for(const h of (d.rag||[])){
    const it=el('div','item');
    it.appendChild(el('div','meta',`${h.title||h.conversation_id} · ${h.source_type} · ${(h.created_at||'').slice(0,10)}`));
    it.appendChild(el('div','',(h.body_text||'').slice(0,260)));
    rbox.appendChild(it);
  }
}

cv.addEventListener('mousedown',ev=>{const w=toWorld(ev),n=hitNode(w);if(n){selected=n;drag=n;inspectEntity(n.entity).catch(()=>{})}else drag=null});
cv.addEventListener('mousemove',ev=>{if(drag){const w=toWorld(ev);drag.x=w.x;drag.y=w.y}else if(ev.buttons===1){pan.x+=ev.movementX;pan.y+=ev.movementY}});
cv.addEventListener('mouseup',()=>drag=null);
cv.addEventListener('wheel',ev=>{zoom=Math.max(0.25,Math.min(4,zoom*(ev.deltaY<0?1.1:0.9)));ev.preventDefault()},{passive:false});
document.getElementById('btnSearch').addEventListener('click',()=>doSearch().catch(()=>{}));
document.getElementById('q').addEventListener('keydown',ev=>{if(ev.key==='Enter')doSearch().catch(()=>{})});
document.getElementById('btnReset').addEventListener('click',()=>{pan={x:0,y:0};zoom=1});
loadGraph().then(tick).catch(err=>{document.getElementById('ent').textContent='Failed to load: '+err});
</script>
</body>
</html>
"""


def _serialize_hit(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    if is_dataclass(obj):
        return asdict(obj)
    return {"repr": repr(obj)}


def _send_bytes(
    handler: BaseHTTPRequestHandler,
    status: int,
    body: bytes,
    content_type: str,
) -> None:
    handler.send_response(status)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _send_json(handler: BaseHTTPRequestHandler, status: int, payload: Any) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    _send_bytes(handler, status, raw, "application/json; charset=utf-8")


def _clamp_int(raw: Optional[str], default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(raw if raw is not None else default)))
    except (TypeError, ValueError):
        return default


def create_ui_server(
    cfg: RagConfig,
    host: str = "127.0.0.1",
    port: int = 8321,
    *,
    gbrain: Optional[GBrainStore] = None,
    store: Optional[ConversationRagStore] = None,
) -> ThreadingHTTPServer:
    """Create a read-only loopback ``ThreadingHTTPServer`` (does not open any browser)."""
    rag_store = store or ConversationRagStore(cfg)
    gb_store = gbrain or GBrainStore(cfg, rag_store=rag_store)
    html_bytes = _INDEX_HTML.encode("utf-8")

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _reject_mutation(self) -> None:
            _send_json(self, 405, {"error": "method_not_allowed", "detail": "Explorer API is read-only (GET only)."})

        do_POST = _reject_mutation
        do_PUT = _reject_mutation
        do_PATCH = _reject_mutation
        do_DELETE = _reject_mutation

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            route = parsed.path
            qs = parse_qs(parsed.query)

            try:
                if route in ("/", "/index.html"):
                    _send_bytes(self, 200, html_bytes, "text/html; charset=utf-8")
                    return
                if route == "/api/graph":
                    _send_json(self, 200, gb_store.full_graph())
                    return
                if route == "/api/stats":
                    _send_json(self, 200, {"rag": rag_store.stats(), "gbrain": gb_store.stats()})
                    return
                if route == "/api/entity":
                    name = (qs.get("name") or [""])[0].strip()
                    if not name:
                        _send_json(self, 400, {"error": "missing_name"})
                        return
                    include_history = (qs.get("history") or ["1"])[0].strip().lower() not in {"0", "false", "no"}
                    detail = gb_store.get_entity(name, include_history=include_history)
                    if detail.get("found") is False:
                        _send_json(self, 404, detail)
                        return
                    _send_json(self, 200, detail)
                    return
                if route == "/api/neighbors":
                    name = (qs.get("name") or [""])[0].strip()
                    if not name:
                        _send_json(self, 400, {"error": "missing_name"})
                        return
                    depth = _clamp_int((qs.get("depth") or [None])[0], 1, 1, 3)
                    _send_json(self, 200, gb_store.neighbors(name, depth=depth))
                    return
                if route == "/api/search":
                    q = (qs.get("q") or [""])[0].strip()
                    limit = _clamp_int((qs.get("limit") or [None])[0], 8, 1, 25)
                    if not q:
                        _send_json(self, 200, {"query": "", "facts": [], "rag": []})
                        return
                    facts = [_serialize_hit(f) for f in gb_store.recall_facts(q, limit=limit)]
                    rag_hits = [_serialize_hit(h) for h in rag_store.search(q, top_k=limit, auto_sync=False)]
                    _send_json(self, 200, {"query": q, "facts": facts, "rag": rag_hits})
                    return
                _send_json(self, 404, {"error": "not_found", "path": route})
            except Exception as exc:
                _send_json(self, 500, {"error": type(exc).__name__, "detail": str(exc)})

    return ThreadingHTTPServer((host, int(port)), _Handler)


def serve_ui(cfg: RagConfig, host: str = "127.0.0.1", port: int = 8321) -> int:
    """Run the read-only local Graph & Memory Explorer until Ctrl+C (never opens a browser)."""
    srv = create_ui_server(cfg, host=host, port=port)
    actual_port = srv.server_address[1]
    print(f"gbrain + RAG Explorer listening (read-only) at http://{host}:{actual_port} — Ctrl+C to stop")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0
