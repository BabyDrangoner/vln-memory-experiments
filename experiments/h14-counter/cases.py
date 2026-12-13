"""Build two offline train_dev counterfactuals from the paired traces and frozen switch log."""
import gzip
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "outputs/h14-counter-20261213"
# The same pair of panoramas appears in B, with different success outcomes.
CASES = {"463_0": (0, 1), "5620_0": (1, 0)}


def extract(row, item, threshold, bank):
    iid, t, score, a_hit, b_hit = item
    native = row["native"]
    trial, = (x for x in row["trials"] if x["fork"]["t"] == t)
    fork, alternate = trial["fork"], trial["second"]
    assert (a_hit, b_hit) == CASES[iid] and score >= threshold
    assert len(bank) == fork["clock"] and native["evidence"][:t+1] == alternate["evidence"][:t+1]
    raw = dict(native["evidence"][t]["fused"])
    assert sorted(raw, key=raw.get, reverse=True)[:2] == [fork["a"], fork["b"]]
    used = set()

    def branch(record, first, hit):
        assert record["iid"] == iid and record["score_dev"]["success"] == hit
        query, walk, decisions = [], [], []
        start = record["paths"][0][0]
        actual = [start]
        for e in record["events"]:
            if e["event"] == "memory_forward":
                v = e["virtual_vp"]
                p = bank[v]
                assert e["physical_vp"] == actual[-1]
                assert e["source_stamp"] == p["stamp"] <= fork["clock"]
                assert (e["source_iid"], e["source_step"]) == (p["iid"], p["step"])
                query.append(dict(v=v, physical=actual[-1], view=e["virtual_heading_view"],
                                  step=e["decision"], stamp=p["stamp"]))
            elif e["event"] == "thought_action":
                decisions.append(e)
            elif e["event"] == "actual_graph_action":
                for u, v, _, _, length in e["simulated_edges"]:
                    assert u == actual[-1]
                    walk.append(dict(u=u, v=v, step=e["decision"], meters=length))
                    actual.append(v)
        assert actual == sum(record["paths"], [])
        assert math.isclose(record["score_dev"]["meters"], sum(x["meters"] for x in walk), abs_tol=1e-6)
        assert len(decisions) == len(query) and query[t]["v"] == fork["origin"]
        assert query[t+1]["v"] == first and 1 <= len(query[t+1:]) <= 7
        # These two deliberately selected cases reach H14 STOP inside the frozen bank.
        assert all(q["physical"] == query[t]["physical"] for q in query[t:])
        assert all(m["step"] <= t or m["step"] == len(query)-1 for m in walk)
        assert decisions[-1]["terminal"] and decisions[-1]["virtual_target"] == actual[-1]
        assert decisions[-1]["native_stop"] == query[-1]["v"]
        for j, q in enumerate(query):
            q["path"] = [start] if j == 0 else decisions[j-1]["virtual_segment"]
            assert q["path"][-1] == q["v"]
        used.update(actual)
        used.update(sum(record["virtual"], []))
        return dict(q=query, walk=walk, actual=actual, virtual=record["virtual"],
                    stop=actual[-1], last=query[-1]["v"], gain=decisions[-1]["gain"],
                    metrics=record["score_dev"], logit=raw[first])

    a = branch(native, fork["a"], a_hit)
    b = branch(alternate, fork["b"], b_hit)
    assert a["q"][:t+1] == b["q"][:t+1]
    assert all(bank[v]["iid"] != iid for v in (fork["a"], fork["b"]))
    assert len({v[:4] for v in used}) == len(used)
    nodes = {v: {**bank[v], "links": sorted(set(bank[v]["links"]) & used)} for v in sorted(used)}
    origin = nodes[fork["origin"]]["xyz"]
    ray = lambda v: [end-start for start, end in zip(origin, nodes[v]["xyz"])]
    u, v = ray(fork["first_path"][0]), ray(fork["second_path"][0])
    cosine = sum(i*j for i, j in zip(u, v)) / (math.hypot(*u)*math.hypot(*v))
    assert 0 <= cosine <= 1
    angle = math.degrees(math.acos(cosine))
    return dict(angle=angle, iid=iid, scan=native["scan"], index=row["index"], score=score, threshold=threshold,
                fork=fork, nodes=nodes, A=a, B=b)


def examples():
    frozen = json.loads((ROOT / "train2/routes.json").read_text())
    rule = frozen["confirm"]["ablations"]["factored_forward_complete"]
    changes = {x[0]: x for x in rule["switch_log"] if x[0] in CASES}
    assert changes.keys() == CASES.keys()
    found, tour = {}, None
    with gzip.open(ROOT / "collect1/confirm/timeline.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            n = row["native"]
            reset = n["events"][0]
            if reset["robot_tour"] != tour:
                bank, tour = {}, reset["robot_tour"]
            assert len(bank) == reset["clock"]
            for e in n["events"]:
                if e["event"] == "physical_panorama":
                    v = e["at"]
                    assert v not in bank and e["stamp"] == len(bank)+1
                    step = next(q["decision"] for q in n["events"] if q["event"] == "memory_forward"
                                and q["virtual_vp"] == v)
                    bank[v] = dict(xyz=e["position"], stamp=e["stamp"], iid=n["iid"], step=step,
                                   links=[edge[0] for edge in e["visible"]])
                if e["event"] == "memory_forward" and n["iid"] in changes:
                    item = changes[n["iid"]]
                    if e["decision"] == item[1]:
                        found[n["iid"]] = extract(row, item, rule["threshold"], bank)
            if len(found) == 2:
                break
    pair = [found[k] for k in CASES]
    for c in pair:
        assert [q["v"][:4] for q in c["B"]["q"][-2:]] == ["6ea7", "e140"]
    return pair


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>同一段记忆，两次岔路改选 · H14</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f5f1;color:#152e32;font:15px/1.6 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1180px,96%);margin:auto;padding:23px 0 50px}
header,.row,.toolbar,.tabs,.rail,nav{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,.spread{justify-content:space-between}
h1,h2,h3,p{margin:0}h1{font-size:clamp(22px,3vw,32px);letter-spacing:-.03em}h2{font-size:20px}h3{font-size:15px}
.kicker{font:600 12px/1.6 ui-monospace,monospace;letter-spacing:.09em;color:#35716b}
small,.quiet{font-size:13px;color:#50696a}.note{margin:9px 0 16px}
button,input,summary{cursor:pointer}button{font:inherit;background:#fff;border:1px solid #d3ded9;color:inherit;border-radius:8px;padding:6px 13px}
button:hover{background:#e3efeb}button:disabled{opacity:.42;cursor:default}
button[aria-pressed=true],#play{background:#143e40;color:white;border-color:#143e40}
.tabs button{font-weight:600;padding:10px 15px}.tabs span{font:13px ui-monospace,monospace;font-weight:normal}
.grid{display:grid;grid-template-columns:minmax(0,1.8fr) minmax(350px,1fr);gap:14px}
.canvas,aside,.toolbar,article,details{border:1px solid #dce3dc;border-radius:15px;background:#fff;overflow:hidden}
.canvas{background:#11262d;color:#e7f4ef;display:flex;flex-direction:column;border:0}
#meta{padding:14px 18px 0;font-size:13px;color:#c2d8d8}
#map{display:block;width:100%;flex:1;min-height:240px}
.legend{font-size:13px;padding:6px 18px 12px;color:#c2d8d8;gap:14px}
.a{color:#72bfff}.b{color:#ffbf65}.bot{color:#52e8b6}
aside{padding:18px;display:flex;flex-direction:column;gap:10px}
#narrative{min-height:70px;font-size:14px}
#status{padding:8px 10px;border-radius:8px;color:#075844;background:#e0f5eb;font-size:14px}
#ledger{display:flex;flex-direction:column;gap:4px}
.trace{display:flex;flex-wrap:wrap;gap:5px;align-items:center}
.trace b{width:35px;font-size:13px;color:#58716f}
.trace span{font:12px/1.4 ui-monospace,monospace;padding:4px 5px;background:#eef2f1;border-radius:5px;}
.trace .A{color:#135896;background:#e2f1ff}.trace .B{color:#894400;background:#ffefd5}
.trace .current{outline:2px solid #146758}.trace .future{color:#81918c;background:#f4f5f2}
#source{font-size:13px;color:#385852;min-height:42px}
#decision{border-top:1px solid #dde5e0;padding-top:9px;font-size:13px;margin-top:auto}
.toolbar{margin:12px 0;padding:12px;gap:12px}
#seek{flex:1;min-width:90px;accent-color:#0d765f}
#counter{font:14px ui-monospace,monospace}
nav{gap:4px}nav button{padding:5px 9px;font-size:13px}
article,details{margin-top:14px;padding:16px 20px}
table{width:100%;border-collapse:collapse;font-size:14px;text-align:right;white-space:nowrap}
th,td{padding:7px;border-bottom:1px solid #e1e7e1}th{font-size:13px;color:#58716f;font-weight:500}
td:first-child,th:first-child{text-align:left}
.scroll{overflow-x:auto;margin:8px 0}.ok{color:#08765e}.fail{color:#b34328}
.inlineA,.inlineB{font-weight:650}.inlineA{color:#145e9e}.inlineB{color:#a05300}
details summary{font-weight:600}details p{margin:6px 0;font-size:13px}
pre{overflow:auto;max-height:360px;background:#eef3ef;padding:14px;font-size:12px}
svg text{font-family:ui-monospace,monospace}
button:focus-visible,summary:focus-visible,input:focus-visible{outline:3px solid #279f86}
@media(max-width:920px){.grid{grid-template-columns:1fr}.canvas{min-height:310px}#narrative,#source{min-height:0}nav{width:100%}aside{gap:8px}}
@media(max-width:520px){main{padding-top:12px}.tabs{gap:6px}.tabs button{padding:7px 10px}.toolbar button{font-size:12px;padding:6px}.toolbar{gap:7px}#map{min-height:205px}.legend{font-size:12px;gap:8px}article,aside,details{padding:12px}nav{justify-content:space-between}nav button{padding:5px 4px}}
</style>
<main>
<header>
<div><div class="kicker">SCALEVLN-H14　/　TRAIN_DEV · CONFIRM</div><h1>同一段记忆，为什么一次救回、一次走错？</h1></div>
<div class="tabs"><button id="rescue">救回 <span>463_0</span></button><button id="loss">误改 <span>5620_0</span></button></div>
</header>
<p class="note quiet">固定 V2 历史下的单岔路回放。两条分支从同一份图和记忆出发，各自在模拟器中走完。改选结果来自离线回放，未重算后续指令的记忆，不代表闭环或正式验证成绩。</p>
<div style="margin:0 0 14px;padding:10px 16px;background:#e2efe9;border-left:3px solid #127962;border-radius:5px"><strong>指令大意　</strong><span id="task"></span></div>
<section class="grid">
<div class="canvas">
<div id="meta" class="row spread"></div>
<svg id="map" viewBox="0 0 680 352" role="img" aria-label="记忆中的视点、虚拟行进方向与模拟器实际路线"></svg>
<div class="legend row"><b class="a">A　V2</b><b class="b">B　改选</b><span class="bot">◉ 机器人</span><span>┄┄ 记忆推演</span><span>━━ 实际行走</span><span>◇ 岔路</span></div>
</div>
<aside>
<div><div class="kicker" id="phase"></div><h2 id="title"></h2></div>
<div id="status"></div>
<p id="narrative" aria-live="polite"></p>
<div><div class="row spread"><h3>读取的全景</h3><small>视点前四位 / 照片序号</small></div></div>
<div id="ledger"></div>
<div id="source"></div>
<div id="decision"></div>
</aside>
</section>
<div class="toolbar">
<button id="play">▶ 从头播放</button><button id="prev">上一步</button><button id="next">下一步</button>
<input type="range" value="0" min="0" id="seek" aria-label="逐步回放"><span id="counter"></span>
<nav id="jump" aria-label="跳转阶段"></nav>
</div>
<article>
<div class="row spread"><h2>停下以后，两条路线差在哪？</h2><small>仅事后评分可见　·　成功条件 NE &lt; 3 m</small></div>
<div class="scroll"><table><thead><tr><th>路线</th><th>最后查询</th><th>实际停止</th><th>行走距离</th><th>终点误差 NE</th><th>单条 SPL</th><th>成功</th></tr></thead><tbody id="metrics"></tbody></table></div>
<p id="lesson"></p>
<p class="quiet">两例都查询了 6ea7 → e140。最后查询视点、停止头选定的站位、实际经过的节点可以不同。路长由模拟器逐边累计，目标距离和成功标签从未传给岔路模块。</p>
</article>
<details><summary>逐步核对全景来源、完整路径及原始数值</summary><div id="raw"></div></details>
<p class="quiet note">数据来源为 collect1/confirm 的成对轨迹及 train2/routes.json 中 factored_forward_complete 的改选日志。仅选一例救回、一例误改用于定位差异。投影按照片记录的平面坐标等比例绘制，仅显示两条路径涉及的视点及其已观测连边。编号按同一轮导航内的拍摄顺序排列，步号从 0 开始。</p>
</main>
<script>
const cases=__CASES__;
const $=id=>document.getElementById(id);
const id=v=>v.slice(0,4), m=v=>v.toFixed(2)+' m', color={A:'#73c1ff',B:'#ffc066',P:'#d0e2e4'};
const labels=['主线','预演 A','预演 B','改选','实走 A','实走 B','结果'];
let c,steps,index,which,xy,timer=null;
function prepare(k){
  pause();which=k;c=cases[k];steps=[];
  $('task').textContent=k===0?'沿走廊穿过开着的门，走向理发椅，再转向有躺椅和玻璃架的房间。':'离开洗浴区，向右转，进入另一个浴室区域。';
  $('rescue').setAttribute('aria-pressed',k===0);$('loss').setAttribute('aria-pressed',k===1);
  const t=c.fork.t;
  for(const q of c.A.q.slice(0,t+1)){
    for(const edge of c.A.walk.filter(e=>e.step===q.step))steps.push({s:0,edge});
    steps.push({s:0,q});
  }
  for(const arm of ['A','B'])for(const q of c[arm].q.slice(t+1))steps.push({s:arm==='A'?1:2,q,arm});
  steps.push({s:3});
  for(const arm of ['A','B']){
    const s=arm==='A'?4:5;steps.push({s,arm});
    for(const edge of c[arm].walk.filter(e=>e.step>t))steps.push({s,edge,arm});
  }
  steps.push({s:6});
  index=steps.findIndex(e=>e.s===3);$('seek').max=steps.length-1;
  const all=Object.values(c.nodes),xs=all.map(p=>p.xyz[0]),ys=all.map(p=>p.xyz[1]);
  const lo=Math.min(...xs),hi=Math.max(...xs),bottom=Math.min(...ys),top=Math.max(...ys);
  const scale=Math.min(568/(hi-lo),268/(top-bottom));
  xy=v=>{const [x,y]=c.nodes[v].xyz;return [340+(x-(lo+hi)/2)*scale,176+((top+bottom)/2-y)*scale]};
  $('meta').innerHTML='<span>'+c.scan+'　/　'+c.iid+'　·　t = '+t+'</span><span>岔路时记忆池 '+c.fork.clock+' 张</span>';
  $('jump').innerHTML=labels.map((x,j)=>'<button data-step="'+j+'">'+x+'</button>').join('');
  $('metrics').innerHTML=['A','B'].map(a=>{
    const r=c[a],u=r.metrics;
    return '<tr><td class="inline'+a+'">'+(a==='A'?'A　V2':'B　改选')+'</td><td>'+id(r.last)+'</td><td>'+id(r.stop)+'</td><td>'+m(u.meters)+'</td><td>'+m(u.ne)+'</td><td>'+(u.spl*100).toFixed(2)+'%</td><td class="'+(u.success?'ok':'fail')+'">'+(u.success?'成功':'失败')+'</td></tr>';
  }).join('');
  $('lesson').textContent=k===0?'B 预演到 e140，停止头选了 7dcc。机器人从 82cb 经 f45d、ae2a 抵达 7dcc，没有走到 e140。终点误差从 6.67 m 降到 1.45 m。':'B 预演到 e140，停止头选了 6ea7。两条路线的路程只差约 0.04 m，终点误差却从 2.45 m 升到 5.82 m。改选分数仅略高于阈值。';
  $('raw').innerHTML=['A','B'].map(a=>{
    const r=c[a],path=arr=>arr.map(id).join(' → ');
    return '<h3 class="inline'+a+'">'+a+'　'+(a==='A'?'V2 原分支':'备选分支')+'</h3><p>虚拟图路径　'+path(r.virtual.flat())+'</p><p>模拟器轨迹　'+path(r.actual)+'</p><div class="scroll"><table><thead><tr><th>步号</th><th>查阅视点</th><th>照片</th><th>来源指令</th><th>拍摄步</th><th>朝向索引</th><th>当时机位</th></tr></thead><tbody>'+r.q.map(q=>{const p=c.nodes[q.v];return '<tr><td>'+q.step+'</td><td>'+id(q.v)+'</td><td>#'+p.stamp+'</td><td>'+p.iid+'</td><td>'+p.step+'</td><td>'+q.view+'</td><td>'+id(q.physical)+'</td></tr>'}).join('')+'</tbody></table></div>';
  }).join('')+'<p>虚拟图路径包含跨节点转移及停止头调整。经过某个节点不一定读取了该节点的全景。下面保留用于本页的视点完整 ID、模型分数、逐边距离及原始评分。</p><pre>'+JSON.stringify(c,null,2)+'</pre>';
  draw();
}
function draw(){
  const current=steps[index],{s,q,arm,edge}=current,done=steps.slice(0,index+1),t=c.fork.t;
  const forkRobot=c.A.q[t].physical;
  const actual=a=>[c.A.actual[0],...done.filter(e=>e.edge&&(!e.arm||e.arm===a)).map(e=>e.edge.v)];
  const route=a=>actual(a).at(-1);
  const station=s===5?route('B'):route('A');
  const phases=['依次读取主线全景','沿原选择向前看','从岔路重置虚拟图，再看 B','改选 B，机器人还在原处','单独执行 V2 分支','从相同岔路状态执行 B','比较两次独立执行'];
  $('phase').textContent='0'+(s+1)+' / 07　'+labels[s];
  $('title').textContent=phases[s];
  $('status').textContent=s===6?'两次实走停止　A '+id(c.A.stop)+'　/　B '+id(c.B.stop):
    edge?'机器人已移动　'+id(edge.u)+' → '+id(edge.v)+'　+'+m(edge.meters):
    '机器人停在 '+id(station)+'　·　此步未移动';
  let message='';
  if(q){
    const p=c.nodes[q.v],source=p.iid===c.iid?'当前指令现场拍摄并写入':'从先前指令的记忆中读取';
    message='t = '+q.step+'，'+source+' #'+q.stamp+'。'+(q.step===t?'这里是岔路。H14 原选 '+id(c.fork.a)+'，次选 '+id(c.fork.b)+'。':q.step<t?'主线下一步查询 '+id(c.A.q[q.step+1].v)+'。':q.step===c[arm].q.length-1?'H14 在这里提出停止，结束该路预演。':'继续用已有照片推演下一步。');
  }else if(edge){
    message=s===0?'下一处没有照片。机器人先移动，再拍摄全景。':edge.v===c[arm].stop?'到达 '+id(edge.v)+'，本次执行停止。':'沿已知的可通行边向 '+id(c[arm].stop)+' 行走，逐边累计路程。';
  }else if(s===3)message='两份虚拟图各自读完已有照片。B 的改选分数越过阈值，接下来分别回看 A 和 B 的模拟器轨迹。';
  else if(s===6)message='两条路线各自从同一状态出发。下表给出在两次停止后才读取的评分，无法用于当时决策。';
  else message='最后查询 '+id(c[arm].last)+'，停止头选定 '+id(c[arm].stop)+'。从 '+id(forkRobot)+' 规划实际移动。'+(s===5?'这里恢复到岔路快照，不计 A 的里程。':'');
  $('narrative').textContent=message;
  const groups=[['主线','P',c.A.q.slice(0,t+1)],['A','A',c.A.q.slice(t+1)],['B','B',c.B.q.slice(t+1)]];
  const read=done.filter(e=>e.q).map(e=>e.q);
  $('ledger').innerHTML=groups.map(([label,cls,list])=>'<div class="trace"><b>'+label+'</b>'+list.map(x=>{
      const p=c.nodes[x.v],visible=read.includes(x);
      return '<span class="'+(visible?cls:'future')+(x===q?' current':'')+'" title="'+(visible?'来源 '+p.iid+' 拍摄步 '+p.step:'尚未读取')+'">'+(visible?id(x.v)+' /'+x.stamp:'···')+'</span>'
  }).join('')+'</div>').join('');
  const detail=x=>{const p=c.nodes[x.v];return '#'+p.stamp+' 来自 '+p.iid+' 的 t='+p.step};
  $('source').textContent=q?detail(q)+'，查询朝向 '+q.view+'。':s>=3?'两路最后一张照片　A '+detail(c.A.q.at(-1))+'，B '+detail(c.B.q.at(-1))+'。':'每张照片记录首次拍摄时的指令与步号。';
  $('decision').innerHTML=read.length<=t?'到达岔路后再比较两路分数。':'H14 原始 logit　<b class="inlineA">A '+c.A.logit.toFixed(3)+'</b>　<b class="inlineB">B '+c.B.logit.toFixed(3)+'</b><br>'+(s<3?'等待两路完成预演。':'改选分数 <b>'+c.score.toFixed(4)+'</b> ＞ 阈值 '+c.threshold.toFixed(2)+'　→　<b class="inlineB">B</b>')+'<br><small>两路首段夹角 '+c.angle.toFixed(1)+'° ≤ 90°'+(s>=3?'，B 已在记忆内完成预演。':'，还需 B 在记忆内完成预演。')+'<br>改选分数 = 仅 B 成功的预测值 − 仅 A 成功的预测值 + 0.15 × 预测 SPL 差值</small>';
  $('seek').value=index;$('counter').textContent=(index+1)+' / '+steps.length;
  $('prev').disabled=index===0;$('next').disabled=index===steps.length-1;
  for(const b of $('jump').children)b.setAttribute('aria-pressed',Number(b.dataset.step)===s);
  let svg='<defs><pattern id="dots" width="19" height="19" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r=".8" fill="#365159"/></pattern></defs><rect width="100%" height="100%" fill="url(#dots)"/>';
  const line=(a,b,col,width,dash='',opacity=1)=>{
    const [x,y]=xy(a),[u,v]=xy(b);svg+='<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+col+'" stroke-width="'+width+'" stroke-dasharray="'+dash+'" stroke-linecap="round" opacity="'+opacity+'"/>';
  };
  const nodes=Object.keys(c.nodes),seen=new Set();
  for(const v of nodes) for(const w of c.nodes[v].links){
    const key=[v,w].sort().join('-');if(seen.has(key))continue;seen.add(key);line(v,w,'#38515a',1.5);
  }
  function path(list,col,width,dash='',alpha=1){
    for(let j=1;j<list.length;j++)line(list[j-1],list[j],col,width,dash,alpha);
  }
  const traces={P:[c.A.actual[0]],A:[c.fork.origin],B:[c.fork.origin]};
  for(const e of done)if(e.q&&e.q.step)traces[e.arm||'P'].push(...e.q.path);
  for(const a of ['P','A','B'])path(traces[a],color[a],3.5,'5 7',s>=4?.58:1);
  if(s<4)path(actual('A'),'#52e8b6',5);
  if(s===4)path(actual('A'),color.A,5);
  if(s===5)path(actual('B'),color.B,5);
  if(s===6){path(actual('A'),color.A,9);path(actual('B'),color.B,4)}
  const offsets=which===0?{'ae2a':[0,27],'7dcc':[38,8],'6ea7':[32,18],'e140':[-29,20],'f45d':[-10,26],'82cb':[0,-28],'e6e1':[0,-26],'954f':[0,-26],'458b':[0,-24],'bd62':[0,30],'4ed5':[0,-25]}:
    {'22ed':[-42,-3],'0bee':[39,-8],'2b67':[-26,-19],'e6e1':[38,-5],'f45d':[-38,-3],'ae2a':[38,1],'e140':[-38,7],'6ea7':[38,8]};
  const queried=new Map();
  for(const e of done)if(e.q)queried.set(e.q.v,e.arm||'P');
  for(const v of nodes){
    const [x,y]=xy(v),[dx,dy]=offsets[id(v)]||[0,-26],p=c.nodes[v],col=color[queried.get(v)]||'#6a878f';
    svg+='<g transform="translate('+x+' '+y+')"><title>'+v+' · #'+p.stamp+' · '+p.iid+' 第 '+p.step+' 步</title>';
    if(v===c.fork.origin&&read.length>t)svg+='<path d="M0 -14L14 0L0 14L-14 0Z" fill="#11262d" stroke="#fff" stroke-width="2"/>';
    if(q&&v===q.v)svg+='<circle r="18" fill="'+col+'" opacity=".21"/><circle r="18" fill="none" stroke="'+col+'"/>';
    svg+='<circle r="6.4" fill="'+col+'" stroke="#11262d" stroke-width="2"/>';
    if(s!==6&&v===station)svg+='<circle r="12" fill="none" stroke="#52e8b6" stroke-width="3"/><circle r="5" fill="#52e8b6"/>';
    for(const a of ['A','B'])if(v===c[a].stop&&(s===6||(s>=4&&arm===a))){
      svg+='<rect x="-11" y="-11" width="22" height="22" rx="4" fill="none" stroke="'+color[a]+'" stroke-width="2.5"/>';
      if(s===6)svg+='<circle r="5.5" fill="#52e8b6"/>';
    }
    svg+='<text x="'+dx+'" y="'+(dy+4.5)+'" fill="'+(queried.has(v)?col:'#b5cccf')+'" stroke="#11262d" stroke-width="4" paint-order="stroke" text-anchor="middle" font-size="14" font-weight="600">'+id(v)+'</text></g>';
  }
  if(s>=4)svg+='<text x="18" y="23" fill="#dfebea" font-size="13">□ 停止头选定站位</text>';
  $('map').innerHTML=svg;
}
function pause(){clearInterval(timer);timer=null;$('play').textContent='▶ 从头播放'}
function show(i){pause();index=Math.max(0,Math.min(i,steps.length-1));draw()}
$('rescue').onclick=()=>prepare(0);$('loss').onclick=()=>prepare(1);
$('prev').onclick=()=>show(index-1);$('next').onclick=()=>show(index+1);
$('seek').oninput=e=>show(+e.target.value);
$('jump').onclick=e=>{if(e.target.dataset.step!==undefined)show(steps.findIndex(x=>x.s===+e.target.dataset.step))};
$('play').onclick=()=>{
  if(timer){pause();$('play').textContent='▶ 继续';return}
  if($('play').textContent!=='▶ 继续'||index===steps.length-1)index=0;
  draw();$('play').textContent='Ⅱ 暂停';
  timer=setInterval(()=>{if(index<steps.length-1){index++;draw()}if(index===steps.length-1)pause()},1750);
};
document.addEventListener('keydown',e=>{
  if(e.target.tagName==='INPUT')return;
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();show(index+(e.key==='ArrowRight'?1:-1))}
});
prepare(0);
</script>
</html>"""



def for_display(rows):
    """Keep only the displayed node IDs and normalized 2-D diagram coordinates."""
    import re
    for case in rows:
        points = [v['xyz'] for v in case['nodes'].values()]
        x0 = min(x for x,y,z in points)
        y0 = min(y for x,y,z in points)
        span = max(max(x-x0,y-y0) for x,y,z in points)
        for v in case['nodes'].values():
            x,y,z = v['xyz']
            v['xyz'] = [round((x-x0)/span,6),round((y-y0)/span,6)]
    text = json.dumps(rows,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    return re.sub(r'"([0-9a-f]{4})[0-9a-f]{28}"',r'"\1"',text)


if __name__ == "__main__":
    data = for_display(examples())
    output = ROOT / "check2/cases.html"
    output.write_text(PAGE.replace("__CASES__", data.replace("</", r"<\/")), encoding="utf-8")
    print(output, output.stat().st_size)
