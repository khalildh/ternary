"""A static HTML viewer for a reglu_lens run (docs/reglu_lens.md): per microtick the phase, the source ops that
changed, learned / model / compiled activity, and the case study's patching and attribution results.
write_viewer(path, data) embeds the data; tfs/reglu_lens_case.py writes build/reglu_lens/case/viewer.html."""
import json
from pathlib import Path

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ReGLU Lens</title>
<style>
:root{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#6b6a64;--line:#e3e1da;--panel:#ffffff;
--learned:#c2410c;--model:#2563eb;--compiled:#15803d;--hi:#fde68a;--bad:#b91c1c;--good:#15803d}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#151514;--fg:#ecebe6;--muted:#9c9a92;
--line:#2f2e2b;--panel:#1d1d1b;--learned:#fb923c;--model:#60a5fa;--compiled:#4ade80;--hi:#5b4a12;--bad:#f87171;--good:#4ade80}}
:root[data-theme="dark"]{--bg:#151514;--fg:#ecebe6;--muted:#9c9a92;--line:#2f2e2b;--panel:#1d1d1b;
--learned:#fb923c;--model:#60a5fa;--compiled:#4ade80;--hi:#5b4a12;--bad:#f87171;--good:#4ade80}
body{background:var(--bg);color:var(--fg);font:14px/1.45 ui-sans-serif,system-ui,sans-serif;margin:0;padding:16px}
main{max-width:1100px;margin:0 auto}h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:24px 0 8px}
.muted{color:var(--muted)}section{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin:12px 0}
.toks{display:flex;flex-wrap:wrap;gap:3px}.tok{font:12px ui-monospace,monospace;padding:2px 5px;border:1px solid var(--line);
border-radius:4px;cursor:pointer}.tok.on{background:var(--hi)}.o0{border-bottom:3px solid var(--learned)}
.o1{border-bottom:3px solid var(--model)}.o2{border-bottom:3px solid var(--compiled)}
input[type=range]{width:100%}.bar{height:12px;border-radius:2px;display:inline-block;vertical-align:middle}
table{border-collapse:collapse;font:12px ui-monospace,monospace;width:100%}td,th{padding:2px 6px;border-bottom:1px solid var(--line);text-align:left}
th{color:var(--muted);font-weight:500}.scroll{overflow-x:auto}.k-learned{color:var(--learned)}.k-model{color:var(--model)}
.k-compiled{color:var(--compiled)}.good{color:var(--good);font-weight:600}.bad{color:var(--bad)}
svg{display:block;width:100%;height:auto}.legend span{margin-right:12px}
</style></head><body><main>
<h1>ReGLU Lens</h1>
<div class="muted" id="sub"></div>
<section><div class="toks" id="toks"></div>
<div class="legend muted" style="margin-top:6px">underline = owner: <span class="k-learned">root</span><span class="k-model">child</span><span class="k-compiled">grandchild</span></div></section>
<section><div class="legend"><span class="k-learned">&#9632; learned</span><span class="k-model">&#9632; model arithmetic</span><span class="k-compiled">&#9632; compiled</span><span class="muted">changed wires per microtick</span></div>
<svg id="strip" viewBox="0 0 1000 90" preserveAspectRatio="none"></svg>
<input type="range" id="tick" min="1" value="1"><div id="tickinfo"></div><div id="comps"></div></section>
<h2>Where the operand is lost (position 12's forward, ticks 73-78)</h2>
<section class="scroll" id="ops"></section>
<section class="scroll" id="heads"></section>
<section class="scroll" id="cache"></section>
<section class="scroll" id="trans"></section>
<h2>Attention of position 12's query</h2><section class="scroll" id="attn"></section>
<h2>Exact attribution</h2><section class="scroll" id="attr"></section>
<h2>Learned-to-compiled boundary (static)</h2><section class="scroll" id="bnd"></section>
</main>
<script>
const D=__DATA__;const R=D.report;const T=D.timeline;
const PH=['begin','block 1','block 2','block 3','block 4','finish'];
document.getElementById('sub').textContent=`case ${JSON.stringify(D.case)} - ${T.length} microticks, the shipped inline circuit (5,908,241 gates)`;
const toks=document.getElementById('toks');
D.tokens.forEach((t,i)=>{const s=document.createElement('span');s.className='tok o'+D.owners[i];s.textContent=t;s.title='position '+i;
 s.onclick=()=>{setTick(6*i+1)};s.id='t'+i;toks.appendChild(s)});
const max=Math.max(...T.map(r=>r.changed));const svg=document.getElementById('strip');let h='';
const w=1000/T.length;T.forEach((r,i)=>{let y=90;for(const k of ['compiled','model','learned']){const v=(r.kinds[k]||0)/max*88;y-=v;
 h+=`<rect x="${i*w}" y="${y}" width="${Math.max(w-0.3,0.5)}" height="${v}" fill="var(--${k})"/>`}});
h+='<rect id="cur" x="0" y="0" width="2" height="90" fill="var(--fg)" opacity=".6"/>';svg.innerHTML=h;
const kindOf={};(R.boundary||[]).forEach(()=>{});
function setTick(t){t=Math.max(1,Math.min(T.length,t));const sl=document.getElementById('tick');sl.max=T.length;sl.value=t;
 const r=T[t-1];document.getElementById('cur').setAttribute('x',(t-1)*w);
 const pos=Math.floor((t-1)/6),ph=(t-1)%6;document.querySelectorAll('.tok.on').forEach(e=>e.classList.remove('on'));
 const el=document.getElementById('t'+pos);if(el)el.classList.add('on');
 document.getElementById('tickinfo').innerHTML=`<b>tick ${t}</b> - ${PH[ph]} of position ${pos} (${D.tokens[pos]||''}) - ${r.changed.toLocaleString()} wires changed: `+
  ['learned','model','compiled'].map(k=>`<span class="k-${k}">${k} ${(r.kinds[k]||0).toLocaleString()}</span>`).join(' ');
 const cs=Object.entries(r.components).sort((a,b)=>b[1]-a[1]).slice(0,18);const m=cs.length?cs[0][1]:1;
 document.getElementById('comps').innerHTML='<table>'+cs.map(([c,v])=>`<tr><td>${c}</td><td style="width:60%"><span class="bar" style="width:${(v/m*100).toFixed(1)}%;background:var(--${kind(c)})"></span> ${v.toLocaleString()}</td></tr>`).join('')+'</table>'}
function kind(c){if(/^(weights|embed|unembed|attn\.(norm|qkv|o)$|ffn\.(norm|xy|cube)$|final)/.test(c))return 'learned';
 if(/^(attn|kv|ffn)\./.test(c))return 'model';return 'compiled'}
document.getElementById('tick').oninput=e=>setTick(+e.target.value);setTick(R.runs.finish_tick);
function out(o,good){const cls=o.argmax===good?'good':'';return `<span class="${cls}">${o.argmax}</span> <span class="muted">${o.clean_minus_corrupt.toLocaleString()}</span>`}
// op patching heatmap: rows components, columns ticks
const ticks=[...new Set(R.op_patching.map(r=>r.tick))];const comps=[...new Set(R.op_patching.map(r=>r.component))].sort();
const cell={};R.op_patching.forEach(r=>cell[r.component+'@'+r.tick]=r);
document.getElementById('ops').innerHTML=`<p class="muted">Activation patching by source op. <b>denoise</b>: the op's wires at that tick set to the clean run's (0 + 12) values in the corrupted run (0 + 16); <b>noise</b>: the reverse. Shown: the token the root writes at position 13 and logit(12) - logit(4). Green = flips to the other run's token.</p><table><tr><th>op</th>`+
 ticks.map(t=>`<th>${t} ${PH[(t-1)%6]}</th>`).join('')+'</tr>'+comps.map(c=>`<tr><td class="k-${kind(c)}">${c}</td>`+ticks.map(t=>{const r=cell[c+'@'+t];
 return r?`<td>${out(r.denoise,'12')} / ${out(r.noise,'4')}</td>`:'<td></td>'}).join('')+'</tr>').join('')+'</table>';
document.getElementById('heads').innerHTML='<p class="muted">Per-head attention output (attn.mix, 32 values per head), denoise / noise.</p><table><tr><th>block</th><th>head</th><th>denoise</th><th>noise</th></tr>'+
 R.head_patching.map(r=>`<tr><td>${r.block}</td><td>${r.head}</td><td>${out(r.denoise,'12')}</td><td>${out(r.noise,'4')}</td></tr>`).join('')+'</table>';
document.getElementById('cache').innerHTML='<p class="muted">K/V cache entries (layer, position) that differ, patched before position 12\'s forward.</p><table><tr><th>direction</th><th>layer</th><th>position</th><th>writes</th></tr>'+
 R.cache_patching.map(r=>`<tr><td>${r.direction}</td><td>${r.layer}</td><td>${r.position}</td><td>${out(r,r.direction==='denoise'?'12':'4')}</td></tr>`).join('')+'</table>';
document.getElementById('trans').innerHTML='<p class="muted">Block 2\'s K/V entry of the operand position taken from nested(0 + b), written into the corrupted run.</p><table><tr><th>b</th><th>root writes</th><th>logit(16)</th><th>|V| (L1)</th><th>|V - V(16)|</th></tr>'+
 R.transplant.map(r=>`<tr><td>${r.operand}</td><td class="${r.writes==String(r.operand)?'good':'bad'}">${r.writes}</td><td>${r.logit_intended16.toLocaleString()}</td><td>${r.v_l1_norm.toLocaleString()}</td><td>${r.v_l1_to_operand16.toLocaleString()}</td></tr>`).join('')+'</table>';
document.getElementById('attn').innerHTML='<table><tr><th>block</th><th>run</th><th>weight on the operand (position 5), per head, of 32768</th><th>argmax position:weight per head</th></tr>'+
 R.attention.map(r=>`<tr><td>${r.block}</td><td>${r.run}</td><td>${r.to_operand.join(' ')}</td><td>${r.top.map(x=>x.join(':')).join(' ')}</td></tr>`).join('')+'</table>';
let a='';for(const [k,v] of Object.entries(R.attribution)){a+=`<h3 style="font-size:13px">${k} = ${v.value.toLocaleString()} ${v.token?'('+v.token+')':''} <span class="muted">${v.gates} gates crossed${v.sum_exact===undefined?'':', parts sum exactly: '+v.sum_exact}</span></h3>`;
 const top=v.top||v.by_element||[];a+='<table>'+top.map(([e,x])=>`<tr><td>${e}</td><td>${x.toLocaleString()}</td></tr>`).join('')+'</table>';
 if(v.through){const th=Object.entries(v.through).slice(0,10);const m=Math.max(...th.map(x=>Math.abs(x[1])));a+='<p class="muted">flow through each op\'s outputs (linearized, not a partition):</p><table>'+th.map(([c,x])=>`<tr><td class="k-${kind(c)}">${c}</td><td style="width:60%"><span class="bar" style="width:${(Math.abs(x)/m*100).toFixed(1)}%;background:var(--${kind(c)})"></span> ${x.toLocaleString()}</td></tr>`).join('')+'</table>'}}
document.getElementById('attr').innerHTML=a;
document.getElementById('bnd').innerHTML='<p class="muted">Every edge from a learned or model wire into a compiled gate.</p><table><tr><th>learned / model op</th><th>compiled reader</th><th>edges</th><th>distinct wires</th></tr>'+
 R.boundary.map(r=>`<tr><td class="k-${kind(r.source)}">${r.source}</td><td class="k-compiled">${r.reader}</td><td>${r.edges}</td><td>${r.wires}</td></tr>`).join('')+'</table>';
</script></body></html>
"""


def write_viewer(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(PAGE.replace('__DATA__', json.dumps(data, separators=(',', ':'))))
    return path
