#!/usr/bin/env python3
"""Read-only live PPO dashboard. Standard library only; no GPU imports.

Run from RAL_MuJoCo:
python scripts/ral_live_monitor.py --run outputs/ral_positive_long_m3_seen_011_e2048_u250_v10_mb2048
Open http://127.0.0.1:8765 in a browser on the training machine.
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time

HTML=r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RAL PPO Live Monitor</title>
<style>
:root{color-scheme:light;--ink:#17263a;--muted:#66778c;--line:#dce4ec;--blue:#306cb8;--green:#07846c}
*{box-sizing:border-box}body{font:14px system-ui,sans-serif;color:var(--ink);background:#f3f6fa;margin:0;padding:24px}
main{max-width:1440px;margin:auto}h1{font-size:22px;margin:0 0 8px}h2{font-size:15px;margin:0 0 8px}
small,.muted{color:var(--muted)}.head{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:10px;margin:18px 0}
.tile,.panel{background:white;border:1px solid var(--line);border-radius:10px;padding:14px}
.value{font-size:23px;font-weight:650;margin:8px 0 4px;font-variant-numeric:tabular-nums}
.bar{height:8px;border-radius:5px;background:#e5eaf1;overflow:hidden;margin:8px 0 16px}.bar div{height:100%;background:var(--green)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:12px}
@media(max-width:530px){body{padding:10px}.grid{grid-template-columns:1fr}}
svg{width:100%;height:auto;display:block}.legend{display:flex;gap:16px;flex-wrap:wrap;margin:10px 0}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}
label{color:var(--muted)}select{padding:5px 8px;border:1px solid var(--line);border-radius:5px;background:white}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:7px;border-bottom:1px solid var(--line)}th:first-child,td:first-child{text-align:left}
</style></head><body><main>
<div class="head"><div><h1>RAL · PPO 实时训练监控</h1><div id="run" class="muted"></div></div>
<div><span id="status">连接中</span> · 每 3 秒刷新<br><small id="stamp"></small></div></div>
<div class="metrics" id="metrics"></div><div class="bar"><div id="bar" style="width:0%"></div></div>
<div class="head"><div class="legend"><span><i class="dot" style="background:#306cb8"></i>Random PPO</span><span><i class="dot" style="background:#07846c"></i>Reverse PPO</span></div>
<label>训练比例平滑窗口 <select id="window"><option value="1">原始</option><option value="5">5 updates</option><option value="10" selected>10 updates</option><option value="20">20 updates</option></select></label></div>
<div class="grid" id="charts"></div>
<div class="panel" style="margin-top:12px"><h2>最新确定性评估（不是最终实际抓取）</h2><div id="evaltable"></div></div>
<p class="muted">横轴：单组累计交互步数（百万）。训练比例以窗口内结束回合总数为分母，未结束回合不计入；无回合时不显示比例。检查点曲线使用确定性测试，不做平滑。最终物理抓取成功率需要 direct_first 审计。PyTorch 显存不是 Warp 总显存。</p>
</main><script>
const modes=['random','reverse'], colors=['#306cb8','#07846c'];
let data=null;
const fmt=n=>Number.isFinite(n)?n.toLocaleString('en-US',{maximumFractionDigits:2}):'—';
const pct=n=>Number.isFinite(n)?fmt(n)+'%':'—';
function dur(n){if(!Number.isFinite(n))return '—'; n=Math.max(0,Math.round(n));return [Math.floor(n/3600),Math.floor(n/60)%60,n%60].map(x=>String(x).padStart(2,'0')).join(':')}
function svgEl(name,attrs={},txt){let n=document.createElementNS('http://www.w3.org/2000/svg',name);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));if(txt!==undefined)n.textContent=txt;return n}
function lines(svg,points,style){let path='',open=false;for(const p of points){if(p===null){open=false;continue}path+=(open?' L':' M')+p[0].toFixed(2)+' '+p[1].toFixed(2);open=true}svg.append(svgEl('path',{d:path,fill:'none',stroke:style,'stroke-width':2,'stroke-linejoin':'round'}))}
function plot(title,series,{range=null,point=false,note=''}={}){
 const panel=document.createElement('section');panel.className='panel';let h=document.createElement('h2');h.textContent=title;panel.append(h);
 const s=svgEl('svg',{viewBox:'0 0 620 240',role:'img','aria-label':title});panel.append(s);
 const finite=series.flatMap(r=>r.values.filter(v=>v&&Number.isFinite(v[1])));
 const xMax=Math.max(1,...series.flatMap(r=>r.values.map(v=>v?v[0]:0)));
 if(!finite.length){s.append(svgEl('text',{x:310,y:120,'text-anchor':'middle',fill:'#66778c'},'等待数据'));document.querySelector('#charts').append(panel);return}
 let ys=finite.map(v=>v[1]),lo=range?range[0]:Math.min(...ys),hi=range?range[1]:Math.max(...ys);
 if(hi<=lo){hi=lo+1;lo-=1}if(!range){let p=(hi-lo)*.08;lo-=p;hi+=p}
 const L=57,R=606,T=12,B=207,X=x=>L+x/xMax*(R-L),Y=y=>B-(y-lo)/(hi-lo)*(B-T);
 for(let i=0;i<=4;i++){let y=lo+(hi-lo)*i/4,py=Y(y);s.append(svgEl('line',{x1:L,y1:py,x2:R,y2:py,stroke:'#dce4ec'}),svgEl('text',{x:L-7,y:py+4,'text-anchor':'end',fill:'#66778c','font-size':11},fmt(y)));let x=xMax*i/4,px=X(x);s.append(svgEl('text',{x:px,y:B+18,'text-anchor':'middle',fill:'#66778c','font-size':11},fmt(x/1e6)))}
 series.forEach((r,i)=>{let ps=r.values.map(v=>v&&Number.isFinite(v[1])?[X(v[0]),Y(v[1])]:null);lines(s,ps,colors[i]);if(point)ps.filter(Boolean).forEach(p=>s.append(svgEl('circle',{cx:p[0],cy:p[1],r:3,fill:colors[i]})))});
 if(note){let el=document.createElement('small');el.textContent=note;panel.append(el)}document.querySelector('#charts').append(panel)
}
function ratio(rows,key,win){return rows.map((r,i)=>{let block=rows.slice(Math.max(0,i-win+1),i+1),den=block.reduce((v,x)=>v+x.episodes,0);return [r.transitions,den?100*block.reduce((v,x)=>v+(x[key]||0),0)/den:null]})}
function scalar(rows,key){return rows.map(r=>[r.transitions,r[key]??null])}
function evalRatio(rows,key){return rows.map(r=>[r.transitions,r.episodes?100*(r[key]??0)/r.episodes:null])}
function render(){
 if(!data)return;let hist=data.history,ev=data.evaluations,win=Number(document.querySelector('#window').value);
 const mode=hist.reverse.length?'reverse':hist.random.length?'random':'—',rows=hist[mode]||[],last=rows.at(-1)||{};
 const progress=100*(last.overall_training_progress??0);
 document.querySelector('#run').textContent=data.run;document.querySelector('#bar').style.width=Math.min(100,progress)+'%';
 const dynamic=rows.some(r=>r.bank_size!==undefined);
 const tiles=[['当前组',mode],['两组训练进度',pct(progress)],['当前组交互步数',fmt(last.transitions)],['吞吐量 (steps/s)',fmt(last.rolling_steps_per_second)],['训练剩余 ETA',dur(last.eta_both_training_s)],['课程等级',fmt(last.curriculum_level)],['当前组平均奖励',fmt(last.mean_episode_reward)]];
 if(dynamic){tiles.push(['成功经验库',fmt(last.bank_size)],['实际验证成功',fmt(rows.reduce((s,r)=>s+(r.actual_grasp_success||0),0))],['实际验证次数',fmt(rows.reduce((s,r)=>s+(r.actual_grasp_checks||0),0))]);}
 let metrics=document.querySelector('#metrics');metrics.replaceChildren();tiles.forEach(([k,v])=>{let e=document.createElement('div');e.className='tile';let a=document.createElement('div');a.className='muted';a.textContent=k;let b=document.createElement('div');b.className='value';b.textContent=v;e.append(a,b);metrics.append(e)});
 document.querySelector('#charts').replaceChildren();
 const tr=k=>modes.map(m=>({values:ratio(hist[m],k,win)}));
 const sc=k=>modes.map(m=>({values:scalar(hist[m],k)}));
 const er=k=>modes.map(m=>({values:evalRatio(ev[m],k)}));
 plot('训练 · 接触率 (%)',tr('episodes_touched'),{range:[0,100]});
 plot('训练 · 无效终止率 (%)',tr('invalid'),{range:[0,100]});
 plot('训练 · 集合恢复率 (%)',tr('proxy_recovered'),{range:[0,100]});
 plot('训练 · 平均回合奖励',sc('mean_episode_reward'));
 plot('确定性测试 · 接触率 (%)',er('touched'),{range:[0,100],point:true});
 plot('确定性测试 · 有效物体运动率 (%)',er('effective_motion'),{range:[0,100],point:true});
 plot('确定性测试 · 集合恢复率 (%)',er('proxy_recovered'),{range:[0,100],point:true});
 plot('确定性测试 · 最终集合距离',modes.map(m=>({values:scalar(ev[m],'mean_final_distance')})),{point:true});
 plot('课程等级',sc('curriculum_level'),{range:[0,2]});
 plot('吞吐量 (steps/s)',sc('rolling_steps_per_second'));
 if(dynamic){
   plot('成功经验库数量',sc('bank_size'));
   plot('逆向初始状态池大小',sc('reverse_pool'));
   const cumulative=k=>modes.map(m=>{let n=0;return {values:hist[m].map(r=>{n+=r[k]||0;return [r.transitions,n]})}});
   plot('训练中累计实际抓取验证成功',cumulative('actual_grasp_success'),{note:'仅抽样物理验证，非独立测试抓取成功率'});
   plot('训练中累计实际抓取验证次数',cumulative('actual_grasp_checks'));
 }
 let table=document.createElement('table'),head=document.createElement('tr');['组别','累计交互','回合','接触','有效运动','恢复','无效'].forEach(v=>{let x=document.createElement('th');x.textContent=v;head.append(x)});table.append(head);
 modes.forEach(m=>{let r=ev[m].at(-1)||{},tr=document.createElement('tr');[m,fmt(r.transitions),fmt(r.episodes),fmt(r.touched),fmt(r.effective_motion),fmt(r.proxy_recovered),fmt(r.invalid)].forEach(v=>{let td=document.createElement('td');td.textContent=v;tr.append(td)});table.append(tr)});document.querySelector('#evaltable').replaceChildren(table)
}
let busy=false;async function refresh(){if(busy)return;busy=true;try{let r=await fetch('/api',{cache:'no-store'});if(!r.ok)throw Error('HTTP '+r.status);data=await r.json();render();document.querySelector('#status').textContent='读取正常'+(data.stale.length?'（部分文件暂用上次数据）':'');document.querySelector('#stamp').textContent='刷新 '+new Date().toLocaleTimeString()+' | 最近文件更新 '+(data.updated?new Date(data.updated*1000).toLocaleTimeString():'—')}catch(e){document.querySelector('#status').textContent='读取失败，正在重试'}finally{busy=false}}
document.querySelector('#window').addEventListener('change',render);refresh();setInterval(refresh,3000);
</script></body></html>"""

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--port",type=int,default=8765)
    p.add_argument("--host",default="127.0.0.1",help="Use 0.0.0.0 only on trusted networks; monitor has no authentication")
    a=p.parse_args()
    run=a.run.resolve()
    if not run.is_dir():p.error("run directory does not exist: "+str(run))
    cache={}
    lock=threading.Lock()
    def snapshot():
        stale=[];updated=0.0
        with lock:
            def get(path,default):
                nonlocal updated
                try:
                    if not path.exists():return cache.get(path,default)
                    val=json.loads(path.read_text())
                    updated=max(updated,path.stat().st_mtime)
                    cache[path]=val
                    return val
                except (OSError,ValueError):
                    stale.append(str(path.relative_to(run)))
                    return cache.get(path,default)
            history={m:get(run/m/"training_history.json",[]) for m in ("random","reverse")}
            evaluations={}
            for m in history:
                rows=get(run/m/"checkpoint_evaluations.json",[])
                if not isinstance(rows,list):rows=[]
                rows=list(rows)
                final=get(run/m/"eval_summary.json",None)
                if isinstance(final,dict) and history[m]:
                    step=history[m][-1]["transitions"]
                    if not rows or rows[-1].get("transitions")!=step:
                        rows.append(dict(final,transitions=step))
                evaluations[m]=rows
            return dict(run=str(run),history=history,evaluations=evaluations,updated=updated,stale=stale)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path=self.path.split("?",1)[0]
            if path=="/":
                body=HTML.encode("utf-8");mime="text/html; charset=utf-8"
            elif path=="/api":
                body=json.dumps(snapshot(),ensure_ascii=False,allow_nan=False).encode("utf-8");mime="application/json; charset=utf-8"
            else:
                self.send_error(404);return
            self.send_response(200)
            self.send_header("Content-Type",mime)
            self.send_header("Content-Length",str(len(body)))
            self.send_header("Cache-Control","no-store")
            self.end_headers()
            try:self.wfile.write(body)
            except (BrokenPipeError,ConnectionResetError):pass
        def log_message(self,*args):pass
    with ThreadingHTTPServer((a.host,a.port),Handler) as server:
        print(f"RAL_MONITOR http://{a.host}:{a.port} | {run}",flush=True)
        if a.host=="0.0.0.0":
            print("Listening on all IPv4 interfaces. Open http://SERVER_IP:"+str(a.port)+" from your browser. Trusted LAN only; no authentication.",flush=True)
        print("Read-only, no GPU allocation. Ctrl-C stops the monitor only.",flush=True)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
if __name__=="__main__":main()
